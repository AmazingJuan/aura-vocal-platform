#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/core/newest_first_history.hpp"
#include "aura/core/types.hpp"
#include "aura/synthesis/fractional_reader.hpp"
#include "aura/synthesis/grain_scheduler.hpp"
#include "aura/synthesis/low_band_filter.hpp"
#include "aura/synthesis/pitch_mark_tracker.hpp"
#include "aura/synthesis/vocal_tract_model.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace aura::synthesis {

enum class CharacterMode : uint8_t {
    OrganicSourceFilter = 0, // Formants stay in place
    ClassicGlottalSnap = 1,  // Resampled glottal cycles: formants follow the pitch
    HybridModernPop = 2      // Differs in the retune law only; synthesised like Organic
};

struct SynthesisParameters {
    CharacterMode character = CharacterMode::OrganicSourceFilter;
    double formant_shift_st = 0.0;    // [-12, +12]
    double throat_length_pct = 100.0; // [70, 140]; a longer throat lowers the formants
};

// What the analysis found in one 0.5 ms hop, and the pitch shift to apply from there on.
struct SynthesisFrame {
    double time_sec = 0.0; // Host time of the newest sample the frame has seen
    double f0_hz = 0.0;    // 0 when unvoiced
    double confidence = 0.0;
    core::PhonationState phonation = core::PhonationState::Silence;
    std::optional<double> epoch_time_sec;
    double pitch_ratio = 1.0; // [0.5, 2]
};

// Real-time pitch and formant shifter of Engine A (docs/03 section 1.2.D, ADR-011, ADR-012). Below
// the 11 kHz crossover it overlap-adds glottal cycles of the linear prediction residual and filters
// them with the vocal tract again. Everything else, and every unvoiced or unshifted passage, is the
// input delayed by latency_samples(), bit for bit.
class GlottalPsola {
  public:
    [[nodiscard]] std::size_t required_arena_bytes(const core::StreamSpec& spec,
                                                   analysis::LatencyProfile profile) const noexcept;
    // Returns false, and outputs silence, if the arena is too small.
    [[nodiscard]] bool prepare(const core::StreamSpec& spec, analysis::LatencyProfile profile,
                               core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    [[nodiscard]] static std::size_t latency_samples_for(const core::StreamSpec& spec,
                                                         analysis::LatencyProfile profile) noexcept;
    // The profile's latency, or 7.5 ms with EngineQualityProfile::RealTimeStudioHQ.
    [[nodiscard]] uint32_t latency_samples() const noexcept AURA_RT_SAFE {
        return static_cast<uint32_t>(latency_);
    }

    void set_parameters(const SynthesisParameters& parameters) noexcept AURA_RT_SAFE;

    // Push the frames of a host block before processing that block. They take effect at their own
    // time, so the output does not depend on the block size.
    void push_frame(const SynthesisFrame& frame) noexcept AURA_RT_SAFE;
    // `input` and `output` have the same length, at most kMaxBlockFrames, and may alias.
    void process(std::span<const float> input, std::span<float> output) noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kFrameQueue = 256; // More hops than the longest host block has

    [[nodiscard]] float process_sample(float input) noexcept AURA_RT_SAFE;
    void apply_due_frames() noexcept AURA_RT_SAFE;
    [[nodiscard]] bool is_shift_wanted() const noexcept AURA_RT_SAFE;
    void start_grains() noexcept AURA_RT_SAFE;
    [[nodiscard]] double synthesize() noexcept AURA_RT_SAFE;

    LowBandFilter low_band_filter_;
    FractionalReader reader_;
    VocalTractModel tract_;
    PitchMarkTracker marks_;
    GrainScheduler grains_;
    core::NewestFirstHistory<float> input_;
    core::NewestFirstHistory<float> low_band_;
    core::NewestFirstHistory<float> excitation_;
    core::NewestFirstHistory<double> analysis_state_;  // Low band in double precision
    core::NewestFirstHistory<double> synthesis_state_; // Output of the tract filter
    std::span<SynthesisFrame> queue_;
    SynthesisFrame frame_;
    SynthesisParameters parameters_;
    std::size_t queue_head_ = 0;
    std::size_t queue_count_ = 0;
    std::size_t history_size_ = 0;
    std::size_t latency_ = 0;
    std::size_t low_delay_ = 0; // Of the crossover
    std::size_t lookahead_ = 0; // latency_ - low_delay_
    int64_t time_ = 0;          // Index of the newest input sample
    double sample_rate_hz_ = 0.0;
    double formant_ratio_ = 1.0;
    double wet_ = 0.0;
    double direct_ = 0.0; // Share of the grains that bypass the vocal tract filters
    double tilt_gain_ = 1.0;
    double tilt_goal_ = 1.0;
    double tilt_state_ = 0.0;
    double tilt_pole_ = 0.0;
    double parameter_smoothing_ = 0.0;
    double fade_step_ = 0.0;
    double burst_fade_step_ = 0.0;
    bool is_running_ = false; // Grains sound, at least within a crossfade
    bool is_reliable_ = false;
    bool is_ready_ = false;
};

} // namespace aura::synthesis
