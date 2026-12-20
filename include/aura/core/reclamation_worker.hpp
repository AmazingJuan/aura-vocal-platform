#pragma once
#include "aura/core/spsc_retire_ring.hpp"

#include <cstdint>
#include <memory>

namespace aura::core {

// Background thread that frees what real-time threads retire. Real-time threads only ever touch
// their own SpscRetireRing; every method here may block and is for non-real-time threads.
class ReclamationWorker {
  public:
    static constexpr int kWakeupPeriodMs = 15;

    ReclamationWorker();
    ~ReclamationWorker(); // Drains all registered rings, then joins
    ReclamationWorker(const ReclamationWorker&) = delete;
    ReclamationWorker& operator=(const ReclamationWorker&) = delete;

    // Destructors of retired objects must not call back into the worker.
    void register_ring(SpscRetireRing& ring);
    // Drains the ring one last time. Once this returns, the worker no longer references it.
    void unregister_ring(SpscRetireRing& ring);

    [[nodiscard]] uint64_t reclaimed_count() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aura::core
