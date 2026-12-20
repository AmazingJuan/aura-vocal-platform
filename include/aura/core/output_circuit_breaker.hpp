#pragma once
#include "aura/core/engine_fault.hpp"
#include "aura/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::core {

inline constexpr float kOutputCeilingLinear = 8.0F; // +18.06 dBFS
inline constexpr double kFaultRecoveryMs = 2.0;

enum class BreakerVerdict : uint8_t {
    Clean = 0,             // Samples passed bit-exactly
    Clamped = 1,           // At least one sample was limited to the ceiling
    StateResetRequired = 2 // Block was muted; the caller must reset() its recursive state
};

// Last stage before the host buffer. Finite samples within the ceiling pass bit-exactly. A block
// holding NaN or Inf in any channel is muted on every channel, and the following audio fades in
// linearly over kFaultRecoveryMs so that recovery does not click.
class OutputCircuitBreaker {
  public:
    [[nodiscard]] std::size_t required_arena_bytes(const StreamSpec& spec) const noexcept;
    void prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // In-place. Every channel pointer must address at least num_frames samples.
    [[nodiscard]] BreakerVerdict process(std::span<float* const> channels,
                                         uint32_t num_frames) noexcept AURA_RT_SAFE;

    [[nodiscard]] EngineFaultFlags& faults() noexcept AURA_RT_SAFE { return faults_; }

  private:
    void apply_recovery_ramp(std::span<float* const> channels,
                             uint32_t num_frames) noexcept AURA_RT_SAFE;

    EngineFaultFlags faults_;
    uint32_t recovery_length_samples_ = 0;
    uint32_t recovery_remaining_samples_ = 0;
};

} // namespace aura::core
