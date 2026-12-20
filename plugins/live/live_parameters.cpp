#include "live_parameters.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace aura::host {

namespace {

constexpr int kParameterVersion = 1;

juce::String to_juce(std::string_view text) {
    return {text.data(), text.size()};
}

juce::ParameterID versioned(const char* id) {
    return {id, kParameterVersion};
}

auto number(const char* id, const char* name, juce::NormalisableRange<float> range, float initial,
            const char* unit) {
    return std::make_unique<juce::AudioParameterFloat>(
        versioned(id), name, range, initial, juce::AudioParameterFloatAttributes().withLabel(unit));
}

auto toggle(const char* id, const char* name, bool initial) {
    return std::make_unique<juce::AudioParameterBool>(versioned(id), name, initial);
}

auto choice(const char* id, const char* name, const juce::StringArray& names, int initial,
            bool is_automatable = true) {
    return std::make_unique<juce::AudioParameterChoice>(
        versioned(id), name, names, initial,
        juce::AudioParameterChoiceAttributes().withAutomatable(is_automatable));
}

std::size_t index_of(const std::atomic<float>* value, std::size_t count) noexcept {
    const long index = std::lround(value->load());
    return std::min(static_cast<std::size_t>(std::max(index, 0L)), count - 1);
}

} // namespace

juce::AudioProcessorValueTreeState::ParameterLayout create_parameter_layout() {
    juce::StringArray keys;
    for (const std::string_view name : synthesis::kKeyNames) {
        keys.add(to_juce(name));
    }
    juce::StringArray scales;
    for (const synthesis::ScalePreset& preset : synthesis::kScalePresets) {
        scales.add(to_juce(preset.name));
    }
    juce::NormalisableRange<float> retune_range(0.0F, 400.0F, 0.1F);
    retune_range.setSkewForCentre(40.0F);
    const juce::NormalisableRange<float> percent(0.0F, 100.0F, 0.1F);

    const RetuneParameters initial;
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    layout.add(
        choice(id::kKey, "Key", keys, 0), choice(id::kScale, "Scale", scales, 0),
        choice(id::kCharacter, "Character", {"Organic", "Classic Snap", "Modern Pop"}, 0),
        number(id::kRetuneMs, "Retune Time", retune_range, initial.retune_speed_ms, "ms"),
        number(id::kScoop, "Transition Scoop", percent, initial.transition_scoop_pct, "%"),
        number(id::kHumanize, "Expression Relax", percent, initial.humanize_pct, "%"),
        number(id::kVibrato, "Vibrato Depth", {0.0F, 200.0F, 0.1F}, initial.vibrato_depth_pct, "%"),
        number(id::kFormant, "Formant Shift", {-12.0F, 12.0F, 0.01F}, initial.formant_shift_st,
               "st"),
        number(id::kThroat, "Throat Length", {70.0F, 140.0F, 0.1F}, initial.throat_length_pct, "%"),
        toggle(id::kPreserveFormants, "Preserve Formants", initial.preserve_formants),
        toggle(id::kProtectFry, "Protect Vocal Fry", initial.protect_vocal_fry),
        toggle(id::kBleedFilter, "Stage Bleed Filter", initial.sidechain_bleed_filter),
        toggle(id::kMidiTarget, "MIDI Target Notes", false),
        number(id::kConcertA4, "Concert A4", {400.0F, 480.0F, 0.1F}, 440.0F, "Hz"),
        number(id::kMix, "Mix", percent, 100.0F, "%"));
    // These two rebuild the engine and change the latency, so they cannot be automated.
    layout.add(
        choice(id::kRange, "Voice Range", {"High / Mid", "Universal", "Deep Bass"}, 1, false),
        choice(id::kQuality, "Latency Mode", {"Live", "Studio"}, 0, false),
        toggle(id::kBypass, "Bypass", false));
    return layout;
}

LiveParameters::LiveParameters(const juce::AudioProcessorValueTreeState& state)
    : key_(state.getRawParameterValue(id::kKey)), scale_(state.getRawParameterValue(id::kScale)),
      character_(state.getRawParameterValue(id::kCharacter)),
      retune_ms_(state.getRawParameterValue(id::kRetuneMs)),
      scoop_(state.getRawParameterValue(id::kScoop)),
      humanize_(state.getRawParameterValue(id::kHumanize)),
      vibrato_(state.getRawParameterValue(id::kVibrato)),
      formant_(state.getRawParameterValue(id::kFormant)),
      throat_(state.getRawParameterValue(id::kThroat)),
      preserve_formants_(state.getRawParameterValue(id::kPreserveFormants)),
      protect_fry_(state.getRawParameterValue(id::kProtectFry)),
      bleed_filter_(state.getRawParameterValue(id::kBleedFilter)),
      midi_target_(state.getRawParameterValue(id::kMidiTarget)),
      concert_a4_(state.getRawParameterValue(id::kConcertA4)),
      mix_(state.getRawParameterValue(id::kMix)), range_(state.getRawParameterValue(id::kRange)),
      quality_(state.getRawParameterValue(id::kQuality)),
      bypass_(state.getRawParameterValue(id::kBypass)) {}

RetuneParameters LiveParameters::retune() const noexcept {
    RetuneParameters result;
    result.scale.root_key = static_cast<uint8_t>(index_of(key_, synthesis::kKeyNames.size()));
    result.scale.active_degrees_mask =
        synthesis::kScalePresets[index_of(scale_, synthesis::kScalePresets.size())]
            .active_degrees_mask;
    result.scale.concert_a4_hz = concert_a4_->load();
    result.character = static_cast<CharacterMode>(index_of(character_, 3));
    result.retune_speed_ms = retune_ms_->load();
    result.transition_scoop_pct = scoop_->load();
    result.humanize_pct = humanize_->load();
    result.vibrato_depth_pct = vibrato_->load();
    result.formant_shift_st = formant_->load();
    result.throat_length_pct = throat_->load();
    result.preserve_formants = is_on(preserve_formants_);
    result.protect_vocal_fry = is_on(protect_fry_);
    result.sidechain_bleed_filter = is_on(bleed_filter_);
    // Bypass keeps the latency: the host has already compensated for it.
    result.dry_wet_mix = is_on(bypass_) ? 0.0F : 0.01F * mix_->load();
    return result;
}

EngineConfig LiveParameters::engine_config() const noexcept {
    return {static_cast<analysis::LatencyProfile>(index_of(range_, 3)),
            index_of(quality_, 2) == 0 ? core::EngineQualityProfile::RealTimeLiveStage
                                       : core::EngineQualityProfile::RealTimeStudioHQ};
}

} // namespace aura::host
