#pragma once
#include "aura/analysis/pitch_verifier_channel.hpp"

#include <memory>

namespace aura::analysis {

// Background thread that answers for any number of channels. Audio threads only ever touch their
// own PitchVerifierChannel; every method here may block and is for non-real-time threads.
class PitchVerifierWorker {
  public:
    // Waking the thread from the audio thread would take a system call, so it polls instead.
    static constexpr int kPollingPeriodMs = 2;

    PitchVerifierWorker();
    ~PitchVerifierWorker();
    PitchVerifierWorker(const PitchVerifierWorker&) = delete;
    PitchVerifierWorker& operator=(const PitchVerifierWorker&) = delete;

    void register_channel(PitchVerifierChannel& channel);
    // Once this returns, the worker no longer references the channel.
    void unregister_channel(PitchVerifierChannel& channel);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aura::analysis
