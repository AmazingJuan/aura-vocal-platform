#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/core/types.hpp"
#include "aura/synthesis/retune_law.hpp"

#include <atomic>
#include <juce_audio_processors/juce_audio_processors.h>

namespace aura::host {

// Parameter identifiers are part of every saved session: never rename one.
namespace id {
inline constexpr auto kKey = "key";
inline constexpr auto kScale = "scale";
inline constexpr auto kCharacter = "character";
inline constexpr auto kRetuneMs = "retune_ms";
inline constexpr auto kScoop = "scoop";
inline constexpr auto kHumanize = "humanize";
inline constexpr auto kVibrato = "vibrato";
inline constexpr auto kFormant = "formant";
inline constexpr auto kThroat = "throat";
inline constexpr auto kPreserveFormants = "preserve_formants";
inline constexpr auto kProtectFry = "protect_fry";
inline constexpr auto kBleedFilter = "bleed_filter";
inline constexpr auto kMidiTarget = "midi_target";
inline constexpr auto kConcertA4 = "concert_a4";
inline constexpr auto kMix = "mix";
inline constexpr auto kRange = "range";
inline constexpr auto kQuality = "quality";
inline constexpr auto kBypass = "bypass";
} // namespace id

[[nodiscard]] juce::AudioProcessorValueTreeState::ParameterLayout create_parameter_layout();

// Settings that decide the latency and the memory of an engine.
struct EngineConfig {
    analysis::LatencyProfile range = analysis::LatencyProfile::LiveUniversal;
    core::EngineQualityProfile quality = core::EngineQualityProfile::RealTimeLiveStage;

    friend bool operator==(const EngineConfig&, const EngineConfig&) = default;
};

// Wait-free view of the parameter tree for the audio thread.
class LiveParameters {
  public:
    explicit LiveParameters(const juce::AudioProcessorValueTreeState& state);

    [[nodiscard]] RetuneParameters retune() const noexcept;
    [[nodiscard]] EngineConfig engine_config() const noexcept;
    [[nodiscard]] bool follows_midi() const noexcept { return is_on(midi_target_); }

  private:
    using Value = const std::atomic<float>*;
    [[nodiscard]] static bool is_on(Value value) noexcept { return value->load() >= 0.5F; }

    Value key_, scale_, character_, retune_ms_, scoop_, humanize_, vibrato_, formant_, throat_;
    Value preserve_formants_, protect_fry_, bleed_filter_, midi_target_, concert_a4_, mix_;
    Value range_, quality_, bypass_;
};

} // namespace aura::host
