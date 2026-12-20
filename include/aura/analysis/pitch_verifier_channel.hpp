#pragma once
#include "aura/analysis/neural_pitch_prior.hpp"
#include "aura/analysis/pitch_verifier_network.hpp"
#include "aura/analysis/pitch_verifier_spectrum.hpp"
#include "aura/core/seq_lock.hpp"
#include "aura/core/spsc_ring_buffer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::analysis {

// The pitch verifier of one voice. The audio thread pushes sidechain samples and reads the latest
// answer, both wait-free; a PitchVerifierWorker computes the answers in between.
class PitchVerifierChannel {
  public:
    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    // Call while the channel is not registered with a worker.
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;

    // Audio thread. If the worker falls behind, whole hops are dropped.
    void push(float sample) noexcept AURA_RT_SAFE;
    // Audio thread. Positions start at 0 again, and earlier answers are no longer returned.
    void restart() noexcept AURA_RT_SAFE;
    // Audio thread. The latest answer since restart(); without one, its pitch is 0.
    [[nodiscard]] const NeuralPitchPrior& latest() noexcept AURA_RT_SAFE;

    // Worker thread. Hears everything queued and answers for the newest hop only, so a worker
    // that was starved catches up at once.
    void run_pending() noexcept;

  private:
    static constexpr std::size_t kHop = PitchVerifierSpectrum::kHop;
    static constexpr std::size_t kQueuedHops = 32; // 256 ms, more than the largest host block

    struct Hop {
        int64_t first_sample_pos = 0;
        uint64_t stream = 0; // Counts restarts
        std::array<float, kHop> samples{};
    };
    struct Answer {
        NeuralPitchPrior prior;
        uint64_t stream; // SeqLock value-initialises it
    };

    core::SpscRingBuffer<Hop> queue_;
    core::SeqLock<Answer> answer_;

    // Audio thread
    Hop filling_;
    std::size_t filled_ = 0;
    Answer cached_{};
    NeuralPitchPrior none_;

    // Worker thread
    PitchVerifierSpectrum spectrum_;
    PitchVerifierNetwork network_;
    std::span<float> features_;
    Hop hearing_;
    int64_t expected_sample_pos_ = 0;
    uint64_t heard_stream_ = 0;
};

} // namespace aura::analysis
