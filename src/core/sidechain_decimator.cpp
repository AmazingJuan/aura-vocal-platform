#include "aura/core/sidechain_decimator.hpp"

#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace aura::core {

namespace {

constexpr double kSpanSec = 2.0e-3 * SidechainDecimator::kGroupDelayMs;
// Chosen together by a search over all supported rates: the design attenuation sits 5 dB above the
// guaranteed rejection because branches with few taps fall short of the ideal Kaiser response.
constexpr double kCutoffHz = 7800.0;
constexpr double kDesignAttenuationDb = 65.0;
constexpr std::size_t kStrideMultiple = 16; // One AVX-512 register of floats

struct Geometry {
    uint32_t num_phases;
    uint32_t decimation;
    std::size_t num_taps;
    std::size_t stride;
};

Geometry geometry_for(const StreamSpec& spec) noexcept {
    const auto rate_hz = static_cast<uint32_t>(std::lround(spec.sample_rate_hz));
    const uint32_t divisor = std::gcd(rate_hz, SidechainDecimator::kOutputRateHz);
    const auto num_taps = static_cast<std::size_t>(std::floor(kSpanSec * rate_hz)) + 1;
    return {SidechainDecimator::kOutputRateHz / divisor, rate_hz / divisor, num_taps,
            (num_taps + kStrideMultiple - 1) / kStrideMultiple * kStrideMultiple};
}

// Modified Bessel function of the first kind, order zero, by its power series.
double bessel_i0(double x) noexcept {
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; term > 1.0e-17 * sum; ++k) {
        const double ratio = x / (2.0 * k);
        term *= ratio * ratio;
        sum += term;
    }
    return sum;
}

// Kaiser-windowed sinc centred on the group delay; zero outside [0, kSpanSec].
double impulse_response(double time_sec) noexcept {
    const double beta = 0.1102 * (kDesignAttenuationDb - 8.7);
    const double offset_sec = time_sec - 0.5 * kSpanSec;
    const double position = offset_sec / (0.5 * kSpanSec);
    if (std::abs(position) > 1.0) {
        return 0.0;
    }
    const double window = bessel_i0(beta * std::sqrt(1.0 - position * position)) / bessel_i0(beta);
    const double angle = 2.0 * std::numbers::pi * kCutoffHz * offset_sec;
    return window * (std::abs(angle) < 1.0e-9 ? 1.0 : std::sin(angle) / angle);
}

} // namespace

std::size_t SidechainDecimator::required_arena_bytes(const StreamSpec& spec) const noexcept {
    const Geometry geometry = geometry_for(spec);
    return PreallocatedArena::span_bytes<float>(geometry.num_phases * geometry.stride) +
           PreallocatedArena::span_bytes<float>(2 * geometry.stride);
}

void SidechainDecimator::prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept {
    initialize_simd_dispatch();
    const Geometry geometry = geometry_for(spec);
    num_phases_ = geometry.num_phases;
    decimation_ = geometry.decimation;
    stride_ = geometry.stride;
    coefficients_ = arena.allocate_span<float>(num_phases_ * stride_);
    history_ = arena.allocate_span<float>(2 * stride_);
    if (coefficients_.empty() || history_.empty()) {
        coefficients_ = {};
        history_ = {};
        return;
    }

    // Tap k of phase p weighs the input that is (k + p / L) samples older than the output instant.
    for (uint32_t phase = 0; phase < num_phases_; ++phase) {
        const double fraction = static_cast<double>(phase) / num_phases_;
        const auto tap = [&](std::size_t k) {
            return impulse_response((static_cast<double>(k) + fraction) / spec.sample_rate_hz);
        };
        double dc_gain = 0.0;
        for (std::size_t k = 0; k < geometry.num_taps; ++k) {
            dc_gain += tap(k);
        }
        for (std::size_t k = 0; k < geometry.num_taps; ++k) {
            coefficients_[phase * stride_ + k] = static_cast<float>(tap(k) / dc_gain);
        }
    }
    reset();
}

void SidechainDecimator::reset() noexcept AURA_RT_SAFE {
    std::fill_n(history_.data(), history_.size(), 0.0F);
    write_pos_ = 0;
    phase_ = 0;
    inputs_until_output_ = 1;
}

std::size_t
SidechainDecimator::max_output_frames(std::size_t input_frames) const noexcept AURA_RT_SAFE {
    return (input_frames * num_phases_ + decimation_ - 1) / decimation_;
}

std::size_t SidechainDecimator::process(std::span<const float> input,
                                        std::span<float> output) noexcept AURA_RT_SAFE {
    if (history_.empty()) {
        return 0;
    }
    std::size_t written = 0;
    for (const float sample : input) {
        write_pos_ = (write_pos_ == 0 ? stride_ : write_pos_) - 1;
        history_[write_pos_] = sample;
        history_[write_pos_ + stride_] = sample;
        if (--inputs_until_output_ == 0) {
            output[written++] = dot_product(coefficients_.data() + phase_ * stride_,
                                            history_.data() + write_pos_, stride_);
            phase_ += decimation_;
            inputs_until_output_ = phase_ / num_phases_;
            phase_ %= num_phases_;
        }
    }
    return written;
}

} // namespace aura::core
