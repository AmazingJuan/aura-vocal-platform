#include "aura/synthesis/low_band_filter.hpp"

#include "aura/core/simd_kernels.hpp"
#include "core/detail/kaiser.hpp"

#include <cmath>

namespace aura::synthesis {

namespace {
constexpr double kDesignAttenuationDb = 84.0;
constexpr double kBeta = 0.1102 * (kDesignAttenuationDb - 8.7);
} // namespace

std::size_t LowBandFilter::delay_samples(double sample_rate_hz) noexcept {
    return static_cast<std::size_t>(std::lround(1.0e-3 * kGroupDelayMs * sample_rate_hz));
}

std::size_t LowBandFilter::required_arena_bytes(double sample_rate_hz) noexcept {
    return core::PreallocatedArena::span_bytes<float>(2 * delay_samples(sample_rate_hz) + 1);
}

bool LowBandFilter::prepare(double sample_rate_hz, core::PreallocatedArena& arena) noexcept {
    const std::size_t delay = delay_samples(sample_rate_hz);
    taps_ = arena.allocate_span<float>(2 * delay + 1);
    if (taps_.empty()) {
        return false;
    }
    const auto tap = [&](std::size_t k) {
        const double offset = static_cast<double>(k) - static_cast<double>(delay);
        return core::detail::kaiser(offset / static_cast<double>(delay), kBeta) *
               core::detail::sinc(2.0 * kCrossoverHz / sample_rate_hz * offset);
    };
    double dc_gain = 0.0;
    for (std::size_t k = 0; k < taps_.size(); ++k) {
        dc_gain += tap(k);
    }
    for (std::size_t k = 0; k < taps_.size(); ++k) {
        taps_[k] = static_cast<float>(tap(k) / dc_gain);
    }
    return true;
}

float LowBandFilter::process(const float* newest_first) const noexcept AURA_RT_SAFE {
    return core::dot_product(taps_.data(), newest_first, taps_.size());
}

} // namespace aura::synthesis
