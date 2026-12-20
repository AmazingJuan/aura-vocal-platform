#pragma once
#include "aura/core/spsc_ring_buffer.hpp"

#include <array>
#include <cstddef>

namespace aura::core {

// Ownership of one heap object in transit to the reclamation thread.
struct RetiredObject {
    void* object = nullptr;
    void (*destroy)(void*) noexcept = nullptr;
};

// Carries retired objects from exactly one real-time thread to the ReclamationWorker.
class SpscRetireRing {
  public:
    static constexpr std::size_t kCapacity = 1024;

    SpscRetireRing() noexcept { ring_.attach(slots_); }
    // Must run off the real-time thread, after the producer stopped and the worker let go.
    ~SpscRetireRing() { drain(); }
    SpscRetireRing(const SpscRetireRing&) = delete;
    SpscRetireRing& operator=(const SpscRetireRing&) = delete;

    [[nodiscard]] bool can_retire() noexcept AURA_RT_SAFE { return ring_.can_push(); }
    [[nodiscard]] bool try_retire(const RetiredObject& retired) noexcept AURA_RT_SAFE {
        return ring_.try_push(retired);
    }

    // Consumer side, never on a real-time thread: destroys everything queued.
    std::size_t drain() noexcept {
        std::size_t destroyed = 0;
        for (RetiredObject retired; ring_.try_pop(retired); ++destroyed) {
            retired.destroy(retired.object);
        }
        return destroyed;
    }

  private:
    std::array<RetiredObject, kCapacity> slots_{};
    SpscRingBuffer<RetiredObject> ring_;
};

} // namespace aura::core
