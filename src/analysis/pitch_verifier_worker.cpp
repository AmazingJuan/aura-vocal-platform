#include "aura/analysis/pitch_verifier_worker.hpp"

#include "aura/core/scoped_flush_denormals.hpp"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace aura::analysis {

struct PitchVerifierWorker::Impl {
    // Holding the mutex makes the holder the single consumer of every registered channel.
    std::mutex mutex;
    std::condition_variable wakeup;
    std::vector<PitchVerifierChannel*> channels;
    bool stopping = false;
    std::thread thread;

    void run() {
        const core::ScopedFlushDenormals no_denormals;
        std::unique_lock lock(mutex);
        while (!stopping) {
            if (channels.empty()) {
                wakeup.wait(lock, [this] { return stopping || !channels.empty(); });
            } else {
                wakeup.wait_for(lock, std::chrono::milliseconds(kPollingPeriodMs),
                                [this] { return stopping; });
            }
            for (PitchVerifierChannel* const channel : channels) {
                channel->run_pending();
            }
        }
    }
};

PitchVerifierWorker::PitchVerifierWorker() : impl_(std::make_unique<Impl>()) {
    impl_->thread = std::thread([impl = impl_.get()] { impl->run(); });
}

PitchVerifierWorker::~PitchVerifierWorker() {
    {
        const std::scoped_lock lock(impl_->mutex);
        impl_->stopping = true;
    }
    impl_->wakeup.notify_one();
    impl_->thread.join();
}

void PitchVerifierWorker::register_channel(PitchVerifierChannel& channel) {
    {
        const std::scoped_lock lock(impl_->mutex);
        impl_->channels.push_back(&channel);
    }
    impl_->wakeup.notify_one();
}

void PitchVerifierWorker::unregister_channel(PitchVerifierChannel& channel) {
    const std::scoped_lock lock(impl_->mutex);
    std::erase(impl_->channels, &channel);
}

} // namespace aura::analysis
