#pragma once
#include "aura/core/types.hpp"

#include <cstddef>
#include <span>

namespace aura::synthesis {

// Linear-phase low half of the 11 kHz crossover (ADR-011). The high half is never computed: it is
// the delayed input minus this output, so the two always add up to the input.
class LowBandFilter {
  public:
    static constexpr double kCrossoverHz = 11000.0;
    static constexpr double kGroupDelayMs = 1.0;
    // Up to here the high half rejects at least 80 dB.
    static constexpr double kCleanEdgeHz = 9600.0;

    [[nodiscard]] static std::size_t delay_samples(double sample_rate_hz) noexcept;
    [[nodiscard]] static std::size_t required_arena_bytes(double sample_rate_hz) noexcept;
    [[nodiscard]] bool prepare(double sample_rate_hz, core::PreallocatedArena& arena) noexcept;

    // `newest_first` holds 2 * delay_samples() + 1 input samples.
    [[nodiscard]] float process(const float* newest_first) const noexcept AURA_RT_SAFE;

  private:
    std::span<float> taps_;
};

} // namespace aura::synthesis
