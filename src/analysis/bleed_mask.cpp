#include "aura/analysis/bleed_mask.hpp"

#include "aura/core/sidechain_decimator.hpp"
#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace aura::analysis {

namespace {

using Arena = core::PreallocatedArena;

constexpr std::size_t kFft = BleedBands::kWindow;
constexpr std::size_t kHop = BleedBands::kHop;
constexpr std::size_t kBins = BleedBands::kBins;
constexpr std::size_t kBands = BleedBands::kBands;
constexpr double kBinHz =
    static_cast<double>(core::SidechainDecimator::kOutputRateHz) / static_cast<double>(kFft);

// Glasberg and Moore ERB-number scale.
double erb_number(double hz) noexcept {
    return 21.4 * std::log10(1.0 + 0.00437 * hz);
}
double erb_to_hz(double erb) noexcept {
    return (std::pow(10.0, erb / 21.4) - 1.0) / 0.00437;
}

std::array<double, kBands> band_centres_in_bins() noexcept {
    const double low = erb_number(kBinHz);
    const double high = erb_number(kBinHz * static_cast<double>(kBins - 1));
    std::array<double, kBands> centres{};
    centres[0] = 1.0;
    for (std::size_t b = 1; b < kBands; ++b) {
        const double position = static_cast<double>(b) / static_cast<double>(kBands - 1);
        centres[b] =
            std::max(centres[b - 1] + 1.0, erb_to_hz(low + position * (high - low)) / kBinHz);
    }
    return centres;
}

} // namespace

void BleedBands::fill_window(std::span<float> window) noexcept {
    for (std::size_t n = 0; n < window.size(); ++n) {
        const double phase = 2.0 * std::numbers::pi * static_cast<double>(n);
        window[n] =
            static_cast<float>(0.5 - 0.5 * std::cos(phase / static_cast<double>(window.size())));
    }
}

void BleedBands::fill_weights(std::span<float> weights) noexcept {
    const auto centres = band_centres_in_bins();
    std::ranges::fill(weights, 0.0F);
    for (std::size_t k = 0; k < kBins; ++k) {
        const double bin = static_cast<double>(k);
        if (bin <= centres.front()) {
            weights[k] = 1.0F;
            continue;
        }
        if (bin >= centres.back()) {
            weights[(kBands - 1) * kBins + k] = 1.0F;
            continue;
        }
        std::size_t lower = 0;
        while (centres[lower + 1] < bin) {
            ++lower;
        }
        const double upper_share = (bin - centres[lower]) / (centres[lower + 1] - centres[lower]);
        weights[lower * kBins + k] = static_cast<float>(1.0 - upper_share);
        weights[(lower + 1) * kBins + k] = static_cast<float>(upper_share);
    }
}

std::size_t BleedSpectrum::required_arena_bytes() noexcept {
    return core::RealFft::required_arena_bytes(kFft) + 3 * Arena::span_bytes<float>(kFft) +
           Arena::span_bytes<float>(kBands * kBins);
}

bool BleedSpectrum::prepare(Arena& arena) noexcept {
    const bool has_fft = fft_.prepare(kFft, arena);
    window_ = arena.allocate_span<float>(kFft);
    history_ = arena.allocate_span<float>(kFft);
    work_ = arena.allocate_span<float>(kFft);
    weights_ = arena.allocate_span<float>(kBands * kBins);
    if (!has_fft || arena.exhausted()) {
        return false;
    }
    BleedBands::fill_window(window_);
    core::initialize_simd_dispatch();
    BleedBands::fill_weights(weights_);
    return true;
}

void BleedSpectrum::reset() noexcept AURA_RT_SAFE {
    std::ranges::fill(history_, 0.0F);
}

void BleedSpectrum::process(std::span<const float> hop,
                            std::span<float> features) noexcept AURA_RT_SAFE {
    std::copy(history_.begin() + kHop, history_.end(), history_.begin());
    std::ranges::copy(hop, history_.end() - kHop);
    for (std::size_t n = 0; n < kFft; ++n) {
        work_[n] = window_[n] * history_[n];
    }
    fft_.forward(work_, work_);
    std::array<float, kBins> power{};
    power.front() = work_[0] * work_[0];
    power.back() = work_[1] * work_[1];
    for (std::size_t k = 1; k + 1 < kBins; ++k) {
        power[k] = work_[2 * k] * work_[2 * k] + work_[2 * k + 1] * work_[2 * k + 1];
    }
    for (std::size_t b = 0; b < kBands; ++b) {
        const float energy = core::dot_product(&weights_[b * kBins], power.data(), kBins);
        features[b] = 0.1F * std::log(energy + static_cast<float>(BleedBands::kPowerFloor)) + 1.0F;
    }
}

std::size_t BleedMaskFilter::required_arena_bytes() noexcept {
    return core::RealFft::required_arena_bytes(kFft) + 2 * Arena::span_bytes<float>(kFft) +
           Arena::span_bytes<float>(kBands * kBins) + 2 * Arena::span_bytes<float>(kTaps) +
           Arena::span_bytes<float>(kTaps - 1 + kHop);
}

bool BleedMaskFilter::prepare(Arena& arena) noexcept {
    const bool has_fft = fft_.prepare(kFft, arena);
    spectrum_ = arena.allocate_span<float>(kFft);
    cepstrum_ = arena.allocate_span<float>(kFft);
    weights_ = arena.allocate_span<float>(kBands * kBins);
    taps_ = arena.allocate_span<float>(kTaps);
    previous_taps_ = arena.allocate_span<float>(kTaps);
    history_ = arena.allocate_span<float>(kTaps - 1 + kHop);
    if (!has_fft || arena.exhausted()) {
        return false;
    }
    core::initialize_simd_dispatch();
    BleedBands::fill_weights(weights_);
    reset();
    return true;
}

void BleedMaskFilter::reset() noexcept AURA_RT_SAFE {
    std::ranges::fill(history_, 0.0F);
    std::ranges::fill(taps_, 0.0F);
    taps_.back() = 1.0F; // Identity until the first gains arrive
    std::ranges::copy(taps_, previous_taps_.begin());
}

void BleedMaskFilter::set_log_gains(std::span<const float> log_gains) noexcept AURA_RT_SAFE {
    std::array<float, kBins> bins{};
    for (std::size_t b = 0; b < kBands; ++b) {
        for (std::size_t k = 0; k < kBins; ++k) {
            bins[k] += weights_[b * kBins + k] * log_gains[b];
        }
    }
    // Folding the real cepstrum onto positive time yields the minimum-phase response.
    std::ranges::fill(spectrum_, 0.0F);
    spectrum_[0] = bins.front();
    spectrum_[1] = bins.back();
    for (std::size_t k = 1; k + 1 < kBins; ++k) {
        spectrum_[2 * k] = bins[k];
    }
    fft_.inverse(spectrum_, cepstrum_);
    for (std::size_t n = 1; n < kFft / 2; ++n) {
        cepstrum_[n] *= 2.0F;
        cepstrum_[kFft - n] = 0.0F;
    }
    fft_.forward(cepstrum_, spectrum_);
    spectrum_[0] = std::exp(spectrum_[0]);
    spectrum_[1] = std::exp(spectrum_[1]);
    for (std::size_t k = 1; k + 1 < kBins; ++k) {
        const float magnitude = std::exp(spectrum_[2 * k]);
        const float phase = spectrum_[2 * k + 1];
        spectrum_[2 * k] = magnitude * std::cos(phase);
        spectrum_[2 * k + 1] = magnitude * std::sin(phase);
    }
    fft_.inverse(spectrum_, cepstrum_);
    std::reverse_copy(cepstrum_.begin(), cepstrum_.begin() + kTaps, taps_.begin());
}

void BleedMaskFilter::process(std::span<const float> input,
                              std::span<float> output) noexcept AURA_RT_SAFE {
    std::copy(history_.begin() + kHop, history_.end(), history_.begin());
    std::ranges::copy(input, history_.end() - kHop);
    for (std::size_t n = 0; n < kHop; ++n) {
        float sample = core::dot_product(taps_.data(), &history_[n], kTaps);
        if (n < kFadeSamples) {
            const float old = core::dot_product(previous_taps_.data(), &history_[n], kTaps);
            const float fade = static_cast<float>(n + 1) / static_cast<float>(kFadeSamples + 1);
            sample = old + fade * (sample - old);
        }
        output[n] = sample;
    }
    std::ranges::copy(taps_, previous_taps_.begin());
}

} // namespace aura::analysis
