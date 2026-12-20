#include "engine_host.hpp"

#include "aura/analysis/pitch_verifier_channel.hpp"
#include "aura/analysis/pitch_verifier_worker.hpp"
#include "aura/core/arena_storage.hpp"

#include <juce_core/juce_core.h>

namespace aura::host {

class EngineInstance {
  public:
    EngineInstance(const core::StreamSpec& spec, analysis::LatencyProfile profile)
        : storage_(engine.required_arena_bytes(spec, profile)),
          verifier_storage_(analysis::PitchVerifierChannel::required_arena_bytes()) {
        core::PreallocatedArena arena(storage_.bytes());
        is_ready = engine.prepare(spec, profile, arena);
        core::PreallocatedArena verifier_arena(verifier_storage_.bytes());
        if (is_ready && verifier_.prepare(verifier_arena)) {
            engine.connect_verifier(&verifier_);
            worker_->register_channel(verifier_);
            is_registered_ = true;
        }
    }
    ~EngineInstance() {
        if (is_registered_) {
            worker_->unregister_channel(verifier_);
        }
    }
    EngineInstance(const EngineInstance&) = delete;
    EngineInstance& operator=(const EngineInstance&) = delete;

    RealTimeVocalEngine engine;
    bool is_ready = false;

  private:
    core::ArenaStorage storage_;
    core::ArenaStorage verifier_storage_;
    analysis::PitchVerifierChannel verifier_;
    juce::SharedResourcePointer<analysis::PitchVerifierWorker> worker_; // One thread per process
    bool is_registered_ = false;
};

EngineHost::EngineHost() = default;

EngineHost::~EngineHost() {
    const std::unique_ptr<EngineInstance> pending(pending_.exchange(nullptr));
    const std::unique_ptr<EngineInstance> retired(retired_.exchange(nullptr));
}

std::unique_ptr<EngineInstance> EngineHost::build(const EngineConfig& config) const {
    const core::StreamSpec spec{sample_rate_hz_, core::kMaxBlockFrames, channels_, config.quality};
    return std::make_unique<EngineInstance>(spec, config.range);
}

int EngineHost::install(double sample_rate_hz, uint32_t channels, const EngineConfig& config) {
    sample_rate_hz_ = sample_rate_hz;
    channels_ = channels;
    const std::unique_ptr<EngineInstance> pending(pending_.exchange(nullptr));
    collect();
    active_ = build(config);
    return active_->is_ready ? static_cast<int>(active_->engine.latency_samples()) : 0;
}

int EngineHost::replace(const EngineConfig& config) {
    std::unique_ptr<EngineInstance> next = build(config);
    const int latency = next->is_ready ? static_cast<int>(next->engine.latency_samples()) : 0;
    collect();
    const std::unique_ptr<EngineInstance> never_used(
        pending_.exchange(next.release(), std::memory_order_acq_rel));
    return latency;
}

void EngineHost::collect() {
    const std::unique_ptr<EngineInstance> retired(
        retired_.exchange(nullptr, std::memory_order_acquire));
}

RealTimeVocalEngine* EngineHost::acquire() noexcept {
    // The slot for the old engine has to be free first; otherwise the swap waits for collect().
    if (pending_.load(std::memory_order_relaxed) != nullptr &&
        retired_.load(std::memory_order_relaxed) == nullptr) {
        EngineInstance* const next = pending_.exchange(nullptr, std::memory_order_acquire);
        if (next != nullptr) {
            retired_.store(active_.release(), std::memory_order_release);
            active_.reset(next); // Holds nothing, so nothing is freed here
        }
    }
    return active_ == nullptr ? nullptr : &active_->engine;
}

} // namespace aura::host
