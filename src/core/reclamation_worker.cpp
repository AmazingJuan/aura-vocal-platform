#include "aura/core/reclamation_worker.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace aura::core {

struct ReclamationWorker::Impl {
    // Holding the mutex makes the holder the single consumer of every registered ring.
    std::mutex mutex;
    std::condition_variable wakeup;
    std::vector<SpscRetireRing*> rings;
    std::atomic<uint64_t> reclaimed{0};
    bool stopping = false;
    std::thread thread;

    void drain_all() noexcept {
        for (SpscRetireRing* const ring : rings) {
            reclaimed.fetch_add(ring->drain(), std::memory_order_relaxed);
        }
    }

    void run() {
        std::unique_lock lock(mutex);
        while (!stopping) {
            wakeup.wait_for(lock, std::chrono::milliseconds(kWakeupPeriodMs),
                            [this] { return stopping; });
            drain_all();
        }
    }
};

ReclamationWorker::ReclamationWorker() : impl_(std::make_unique<Impl>()) {
    impl_->thread = std::thread([impl = impl_.get()] { impl->run(); });
}

ReclamationWorker::~ReclamationWorker() {
    {
        const std::scoped_lock lock(impl_->mutex);
        impl_->stopping = true;
    }
    impl_->wakeup.notify_one();
    impl_->thread.join();
    impl_->drain_all(); // Covers a stop request that arrived before the thread first ran
}

void ReclamationWorker::register_ring(SpscRetireRing& ring) {
    const std::scoped_lock lock(impl_->mutex);
    impl_->rings.push_back(&ring);
}

void ReclamationWorker::unregister_ring(SpscRetireRing& ring) {
    const std::scoped_lock lock(impl_->mutex);
    if (std::erase(impl_->rings, &ring) > 0) {
        impl_->reclaimed.fetch_add(ring.drain(), std::memory_order_relaxed);
    }
}

uint64_t ReclamationWorker::reclaimed_count() const noexcept {
    return impl_->reclaimed.load(std::memory_order_relaxed);
}

} // namespace aura::core
