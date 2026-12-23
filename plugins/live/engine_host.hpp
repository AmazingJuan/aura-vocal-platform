#pragma once
#include "aura/synthesis/vocal_engine.hpp"
#include "live_parameters.hpp"

#include <atomic>
#include <memory>

namespace aura::host {

// An engine with its memory and its place at the shared neural pitch verifier.
class EngineInstance;

// Lets a non-real-time thread replace the engine while the audio thread uses it. The audio thread
// only exchanges pointers; engines are built and destroyed by the calling side.
class EngineHost {
  public:
    EngineHost();
    ~EngineHost();
    EngineHost(const EngineHost&) = delete;
    EngineHost& operator=(const EngineHost&) = delete;

    // Not while audio runs. Returns the new latency in samples.
    int install(double sample_rate_hz, uint32_t channels, const EngineConfig& config);
    // May run beside the audio thread, but not beside install(). Returns the new latency.
    int replace(const EngineConfig& config);
    // Frees an engine that the audio thread is done with. Same thread rules as replace().
    void collect();
    [[nodiscard]] bool is_installed() const noexcept { return channels_ != 0; }

    // Audio thread. The engine to use for this block; nullptr before install().
    [[nodiscard]] RealTimeVocalEngine* acquire() noexcept;

  private:
    [[nodiscard]] std::unique_ptr<EngineInstance> build(const EngineConfig& config) const;

    double sample_rate_hz_ = 0.0;
    uint32_t channels_ = 0;
    std::unique_ptr<EngineInstance> active_; // Audio thread, or install() while it is stopped
    std::atomic<EngineInstance*> pending_{nullptr}; // Owns what it points to, as does retired_
    std::atomic<EngineInstance*> retired_{nullptr};
};

} // namespace aura::host
