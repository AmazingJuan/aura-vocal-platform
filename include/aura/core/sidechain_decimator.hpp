#pragma once
#include "aura/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::core {

// Linear-phase polyphase FIR resampler from the host rate to the 16 kHz analysis rate, for the
// analysis sidechain only. The ratio is reduced to L/M exactly (1/3 at 48 kHz, 160/441 at
// 44.1 kHz), so output sample m sits at precisely m / 16000 s plus the group delay.
//
// The group delay budget (< 0.35 ms) caps the impulse response at under 0.7 ms, and that bounds
// selectivity: a Kaiser design with 60 dB rejection needs a 5.3 kHz wide transition, centred here
// on the 8 kHz Nyquist frequency. Content up to kPassbandEdgeHz is flat and alias-free, which
// covers F0 (<= 2.1 kHz) with its leading harmonics; 5.3..8 kHz is attenuated and can hold aliases.
class SidechainDecimator {
  public:
    static constexpr uint32_t kOutputRateHz = 16000;
    static constexpr double kGroupDelayMs = 0.34;
    static constexpr double kStopbandRejectionDb = 60.0;
    static constexpr double kPassbandEdgeHz = 5300.0;
    static constexpr double kStopbandEdgeHz = 10700.0;

    [[nodiscard]] std::size_t required_arena_bytes(const StreamSpec& spec) const noexcept;
    void prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Upper bound on the outputs produced by one process() call with this many inputs.
    [[nodiscard]] std::size_t
    max_output_frames(std::size_t input_frames) const noexcept AURA_RT_SAFE;

    // Returns the number of samples written. `output` must hold max_output_frames(input.size()).
    [[nodiscard]] std::size_t process(std::span<const float> input,
                                      std::span<float> output) noexcept AURA_RT_SAFE;

  private:
    std::span<float> coefficients_; // num_phases_ rows of stride_ taps, newest sample first
    std::span<float> history_;      // Written twice, stride_ apart, so any window is contiguous
    std::size_t stride_ = 0;
    std::size_t write_pos_ = 0;
    uint32_t num_phases_ = 1; // L
    uint32_t decimation_ = 1; // M
    uint32_t phase_ = 0;
    uint32_t inputs_until_output_ = 1;
};

} // namespace aura::core
