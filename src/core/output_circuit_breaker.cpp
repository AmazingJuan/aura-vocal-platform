#include "aura/core/output_circuit_breaker.hpp"

#include "detail/clamp_kernel.hpp"

#include <algorithm>
#include <cmath>

namespace aura::core {

std::size_t OutputCircuitBreaker::required_arena_bytes(const StreamSpec& /*spec*/) const noexcept {
    return 0; // All state is held inline
}

void OutputCircuitBreaker::prepare(const StreamSpec& spec, PreallocatedArena& /*arena*/) noexcept {
    recovery_length_samples_ =
        static_cast<uint32_t>(std::ceil(spec.sample_rate_hz * kFaultRecoveryMs * 1.0e-3));
    reset();
}

void OutputCircuitBreaker::reset() noexcept AURA_RT_SAFE {
    recovery_remaining_samples_ = 0;
}

BreakerVerdict OutputCircuitBreaker::process(std::span<float* const> channels,
                                             uint32_t num_frames) noexcept AURA_RT_SAFE {
    bool any_non_finite = false;
    bool any_over_ceiling = false;
    for (float* const channel : channels) {
        const detail::ClampScan scan =
            detail::clamp_and_scan(channel, num_frames, kOutputCeilingLinear);
        any_non_finite |= scan.any_non_finite;
        any_over_ceiling |= scan.any_over_ceiling;
    }

    if (any_non_finite) {
        for (float* const channel : channels) {
            std::fill_n(channel, num_frames, 0.0F);
        }
        recovery_remaining_samples_ = recovery_length_samples_;
        faults_.raise(EngineFaultBit::NonFiniteOutput);
        return BreakerVerdict::StateResetRequired;
    }
    if (recovery_remaining_samples_ > 0) {
        apply_recovery_ramp(channels, num_frames);
    }
    if (any_over_ceiling) {
        faults_.raise(EngineFaultBit::OutputClamped);
        return BreakerVerdict::Clamped;
    }
    return BreakerVerdict::Clean;
}

void OutputCircuitBreaker::apply_recovery_ramp(std::span<float* const> channels,
                                               uint32_t num_frames) noexcept AURA_RT_SAFE {
    // Gain depends only on the absolute ramp position, so host block splits cannot change it.
    const uint32_t ramp_frames = std::min(num_frames, recovery_remaining_samples_);
    const uint32_t position = recovery_length_samples_ - recovery_remaining_samples_;
    const float length = static_cast<float>(recovery_length_samples_);
    for (float* const channel : channels) {
        for (uint32_t i = 0; i < ramp_frames; ++i) {
            channel[i] *= static_cast<float>(position + i) / length;
        }
    }
    recovery_remaining_samples_ -= ramp_frames;
}

} // namespace aura::core
