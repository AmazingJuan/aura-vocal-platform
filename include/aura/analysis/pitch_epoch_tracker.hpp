#pragma once
#include "aura/analysis/bleed_suppressor.hpp"
#include "aura/analysis/latency_profile.hpp"
#include "aura/analysis/nsdf_pitch_detector.hpp"
#include "aura/analysis/phonation_classifier.hpp"
#include "aura/analysis/pitch_verifier_channel.hpp"
#include "aura/analysis/vibrato_ekf.hpp"
#include "aura/analysis/zff_epoch_detector.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "aura/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace aura::analysis {

struct PitchEpochFrame {
    double time_sec = 0.0; // Host time of the newest sample the frame has seen
    PitchEstimate pitch;   // Modal pitch, also in vocal fry
    Phonation phonation;
    VibratoState vibrato; // In cents relative to A4 = 440 Hz; held through unvoiced hops
    std::optional<double> epoch_time_sec; // Latest closure confirmed during this hop, host time
    double epoch_amplitude = 0.0;
};

// Host-rate audio in, one pitch, phonation and glottal epoch frame per 0.5 ms out, for any host
// block size.
class PitchEpochTracker {
  public:
    static constexpr std::size_t kHopSamples = core::SidechainDecimator::kOutputRateHz / 2000;

    [[nodiscard]] std::size_t required_arena_bytes(const core::StreamSpec& spec,
                                                   LatencyProfile profile) const noexcept;
    // Returns false, and stays silent, if the arena is too small.
    [[nodiscard]] bool prepare(const core::StreamSpec& spec, LatencyProfile profile,
                               core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Cleans the analysis signal of stage bleed. Off after prepare().
    void set_bleed_filter_enabled(bool is_enabled) noexcept AURA_RT_SAFE {
        suppressor_.set_enabled(is_enabled);
    }
    // Vibrato and carrier describe the moment `seconds` before the newest sample, as a consumer
    // with that much audio delay needs them. 0 after construction.
    void set_vibrato_delay_sec(double seconds) noexcept AURA_RT_SAFE {
        vibrato_delay_sec_ = seconds;
    }
    // Lets the neural verifier settle octave doubts. Its answers arrive asynchronously, so they
    // are the one input that host timing can influence. Call while no audio runs, after both were
    // prepared; nullptr disconnects. The channel must outlive the connection.
    void connect_verifier(PitchVerifierChannel* verifier) noexcept;

    // Calls on_frame(const PitchEpochFrame&) for every completed hop.
    template <typename OnFrame>
    void process(std::span<const float> input, OnFrame&& on_frame) noexcept AURA_RT_SAFE {
        while (!input.empty() && is_ready_) {
            const std::size_t count = std::min(input.size(), kChunkFrames);
            const std::size_t produced = decimate(input.first(count));
            input = input.subspan(count);
            for (std::size_t i = 0; i < produced; ++i) {
                if (advance(sidechain_[i])) {
                    on_frame(static_cast<const PitchEpochFrame&>(frame_));
                    frame_.epoch_time_sec.reset();
                }
            }
        }
    }

  private:
    static constexpr std::size_t kChunkFrames = 256;

    [[nodiscard]] std::size_t decimate(std::span<const float> input) noexcept AURA_RT_SAFE;
    // Consumes one 16 kHz sample; returns true when it completes a hop.
    [[nodiscard]] bool advance(float sample) noexcept AURA_RT_SAFE;
    void complete_hop() noexcept AURA_RT_SAFE;
    void clear_state() noexcept AURA_RT_SAFE;

    core::SidechainDecimator decimator_;
    BleedSuppressor suppressor_;
    PitchVerifierChannel* verifier_ = nullptr;
    NsdfPitchDetector pitch_detector_;
    ZffEpochDetector epoch_detector_;
    PhonationClassifier classifier_;
    VibratoEkf vibrato_filter_;
    std::span<float> sanitized_;
    std::span<float> sidechain_;
    PitchEpochFrame frame_;
    int64_t samples_seen_ = 0;
    double hop_energy_ = 0.0;
    double vibrato_delay_sec_ = 0.0;
    int unvoiced_hops_ = 0;
    bool is_ready_ = false;
};

} // namespace aura::analysis
