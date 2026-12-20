#include "aura/analysis/pitch_verifier_spectrum.hpp"

#include "aura/core/sidechain_decimator.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::analysis {

namespace {

using Arena = core::PreallocatedArena;

constexpr std::size_t kBins = PitchVerifierSpectrum::kWindow / 2 + 1;

float to_feature(float power) noexcept {
    return 0.1F * std::log(power + static_cast<float>(PitchVerifierSpectrum::kPowerFloor)) + 1.0F;
}

} // namespace

void PitchVerifierSpectrum::fill_window(std::span<float> window) noexcept {
    for (std::size_t n = 0; n < window.size(); ++n) {
        const double phase = 2.0 * std::numbers::pi * static_cast<double>(n);
        window[n] =
            static_cast<float>(0.5 - 0.5 * std::cos(phase / static_cast<double>(window.size())));
    }
}

void PitchVerifierSpectrum::fill_positions(std::span<float> positions) noexcept {
    constexpr double kBinHz =
        static_cast<double>(core::SidechainDecimator::kOutputRateHz) / static_cast<double>(kWindow);
    for (std::size_t h = 0; h < kHarmonics.size(); ++h) {
        for (std::size_t p = 0; p < kPitchBins; ++p) {
            const double pitch_hz =
                kMinPitchHz * std::exp2(static_cast<double>(p) * kCentsPerBin / 1200.0);
            const double hz = kHarmonics[h] * pitch_hz;
            positions[h * kPitchBins + p] =
                hz <= kMaxFrequencyHz ? static_cast<float>(hz / kBinHz) : -1.0F;
        }
    }
}

std::size_t PitchVerifierSpectrum::required_arena_bytes() noexcept {
    return core::RealFft::required_arena_bytes(kWindow) + 3 * Arena::span_bytes<float>(kWindow) +
           Arena::span_bytes<float>(kFeatures) + Arena::span_bytes<float>(kBins);
}

bool PitchVerifierSpectrum::prepare(Arena& arena) noexcept {
    const bool has_fft = fft_.prepare(kWindow, arena);
    window_ = arena.allocate_span<float>(kWindow);
    history_ = arena.allocate_span<float>(kWindow);
    work_ = arena.allocate_span<float>(kWindow);
    positions_ = arena.allocate_span<float>(kFeatures);
    log_power_ = arena.allocate_span<float>(kBins);
    if (!has_fft || arena.exhausted()) {
        return false;
    }
    fill_window(window_);
    fill_positions(positions_);
    return true;
}

void PitchVerifierSpectrum::reset() noexcept AURA_RT_SAFE {
    std::ranges::fill(history_, 0.0F);
}

void PitchVerifierSpectrum::process(std::span<const float> hop,
                                    std::span<float> features) noexcept AURA_RT_SAFE {
    std::copy(history_.begin() + kHop, history_.end(), history_.begin());
    std::ranges::copy(hop, history_.end() - kHop);
    for (std::size_t n = 0; n < kWindow; ++n) {
        work_[n] = window_[n] * history_[n];
    }
    fft_.forward(work_, work_);
    log_power_.front() = to_feature(work_[0] * work_[0]);
    log_power_.back() = to_feature(work_[1] * work_[1]);
    for (std::size_t k = 1; k + 1 < kBins; ++k) {
        log_power_[k] =
            to_feature(work_[2 * k] * work_[2 * k] + work_[2 * k + 1] * work_[2 * k + 1]);
    }
    const float floor = to_feature(0.0F);
    for (std::size_t i = 0; i < kFeatures; ++i) {
        if (positions_[i] < 0.0F) {
            features[i] = floor;
            continue;
        }
        const auto bin = static_cast<std::size_t>(positions_[i]);
        const float fraction = positions_[i] - static_cast<float>(bin);
        features[i] = log_power_[bin] + fraction * (log_power_[bin + 1] - log_power_[bin]);
    }
}

} // namespace aura::analysis
