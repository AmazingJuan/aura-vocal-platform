#pragma once
#include "aura/core/rt_annotations.hpp"

#include <atomic>
#include <cstdint>

namespace aura::core {

enum class EngineFaultBit : uint32_t {
    NonFiniteOutput = 1U << 0U, // NaN or Inf reached the output stage
    OutputClamped = 1U << 1U    // A sample exceeded the +18 dBFS ceiling
};

// Sticky fault bits raised by the audio thread and collected by a telemetry reader.
class EngineFaultFlags {
  public:
    void raise(EngineFaultBit bit) noexcept AURA_RT_SAFE {
        bits_.fetch_or(static_cast<uint32_t>(bit), std::memory_order_relaxed);
    }
    [[nodiscard]] bool is_raised(EngineFaultBit bit) const noexcept AURA_RT_SAFE {
        return (bits_.load(std::memory_order_relaxed) & static_cast<uint32_t>(bit)) != 0;
    }
    // Returns all raised bits and clears them in one atomic step.
    [[nodiscard]] uint32_t take() noexcept AURA_RT_SAFE {
        return bits_.exchange(0, std::memory_order_relaxed);
    }

  private:
    static_assert(std::atomic<uint32_t>::is_always_lock_free);
    std::atomic<uint32_t> bits_{0};
};

} // namespace aura::core
