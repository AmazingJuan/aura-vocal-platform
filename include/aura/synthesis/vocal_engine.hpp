#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/core/newest_first_history.hpp"
#include "aura/core/output_circuit_breaker.hpp"
#include "aura/core/types.hpp"
#include "aura/synthesis/glottal_psola.hpp"
#include "aura/synthesis/retune_law.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::synthesis {

// Latest hop, for meters.
struct EngineTelemetry {
    double sung_cents = 0.0;   // Relative to A4 = 440 Hz
    double target_cents = 0.0; // The note it is pulled towards
    double shift_cents = 0.0;
    bool is_voiced = false;
};

// Engine A: one voice, live (docs/03 section 2.3). Joins the pitch tracker, the retune law and the
// synthesizer. Up to two channels share one analysis of their mean. Bit-exact for any host block
// size, and bit-transparent while nothing is corrected.
class RealTimeVocalEngine {
  public:
    static constexpr uint32_t kMaxChannels = 2;

    [[nodiscard]] std::size_t required_arena_bytes(const core::StreamSpec& spec,
                                                   analysis::LatencyProfile profile) const noexcept;
    // Returns false, and outputs silence, if the arena is too small or the stream unsupported.
    [[nodiscard]] bool prepare(const core::StreamSpec& spec, analysis::LatencyProfile profile,
                               core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // See PitchEpochTracker::connect_verifier().
    void connect_verifier(analysis::PitchVerifierChannel* verifier) noexcept {
        tracker_.connect_verifier(verifier);
    }

    // Constant after prepare(), whatever the parameters are.
    [[nodiscard]] uint32_t latency_samples() const noexcept AURA_RT_SAFE {
        return voices_[0].latency_samples();
    }
    [[nodiscard]] const EngineTelemetry& telemetry() const noexcept AURA_RT_SAFE {
        return telemetry_;
    }

    // Inputs and outputs may alias. Blocks may have any length.
    void process(const core::AudioBlockView& block,
                 const RetuneParameters& parameters) noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kChunkFrames = 256;

    void set_parameters(const RetuneParameters& parameters) noexcept AURA_RT_SAFE;
    void process_chunk(const core::AudioBlockView& block, std::size_t first, std::size_t count,
                       const RetuneParameters& parameters) noexcept AURA_RT_SAFE;
    void analyze(std::size_t count, const RetuneParameters& parameters) noexcept AURA_RT_SAFE;

    analysis::PitchEpochTracker tracker_;
    RetuneLaw retune_;
    std::array<GlottalPsola, kMaxChannels> voices_;
    std::array<core::NewestFirstHistory<float>, kMaxChannels> dry_;
    core::OutputCircuitBreaker breaker_;
    std::array<std::span<float>, kMaxChannels> input_;
    std::span<float> mono_;
    EngineTelemetry telemetry_;
    uint32_t channels_ = 0;
    float mix_ = 1.0F;
    float mix_goal_ = 1.0F;
    float mix_step_ = 0.0F;
    bool is_fresh_ = true; // No audio since reset(): parameters apply without a ramp
    bool is_ready_ = false;
};

} // namespace aura::synthesis

namespace aura {
using synthesis::RealTimeVocalEngine;
} // namespace aura
