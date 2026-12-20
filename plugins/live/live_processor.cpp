#include "live_processor.hpp"

#include "live_editor.hpp"

#include <algorithm>
#include <array>

namespace aura::host {

LiveProcessor::LiveProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      state_(*this, nullptr, "AuraLive", create_parameter_layout()), parameters_(state_) {
    startTimerHz(kConfigPollHz);
}

LiveProcessor::~LiveProcessor() {
    stopTimer();
}

void LiveProcessor::prepareToPlay(double sample_rate_hz, int /*max_block_frames*/) {
    const std::scoped_lock lock(setup_mutex_);
    config_ = parameters_.engine_config();
    const auto channels = static_cast<uint32_t>(std::max(1, getMainBusNumInputChannels()));
    setLatencySamples(engine_.install(sample_rate_hz, channels, config_));
    midi_target_.reset();
}

void LiveProcessor::apply_engine_config() {
    int latency = 0;
    {
        const std::scoped_lock lock(setup_mutex_);
        engine_.collect();
        const EngineConfig wanted = parameters_.engine_config();
        if (!engine_.is_installed() || wanted == config_) {
            return;
        }
        config_ = wanted;
        latency = engine_.replace(wanted);
    }
    setLatencySamples(latency); // May call back into prepareToPlay()
}

bool LiveProcessor::isBusesLayoutSupported(const BusesLayout& layout) const {
    const juce::AudioChannelSet output = layout.getMainOutputChannelSet();
    return output == layout.getMainInputChannelSet() &&
           (output == juce::AudioChannelSet::mono() || output == juce::AudioChannelSet::stereo());
}

void LiveProcessor::process_segment(RealTimeVocalEngine& engine, juce::AudioBuffer<float>& buffer,
                                    int first, int count, RetuneParameters& parameters) noexcept {
    const auto target = midi_target_.cents();
    parameters.midi_target_override = parameters_.follows_midi() && target.has_value();
    parameters.midi_target_cents = static_cast<float>(
        target.value_or(0.0) + synthesis::concert_offset_cents(parameters.scale.concert_a4_hz));
    std::array<float*, RealTimeVocalEngine::kMaxChannels> channels{};
    const int num_channels =
        std::min(getMainBusNumInputChannels(), static_cast<int>(channels.size()));
    for (int c = 0; c < num_channels; ++c) {
        channels[static_cast<std::size_t>(c)] = buffer.getWritePointer(c, first);
    }
    engine.process({channels.data(), channels.data(), static_cast<uint32_t>(num_channels),
                    static_cast<uint32_t>(count), 0},
                   parameters);
}

void LiveProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) {
    RealTimeVocalEngine* const engine = engine_.acquire();
    if (engine == nullptr || buffer.getNumChannels() < getMainBusNumInputChannels()) {
        buffer.clear();
        return;
    }
    if (needs_reset_.exchange(false)) {
        engine->reset();
        midi_target_.reset();
    }
    RetuneParameters parameters = parameters_.retune();
    int first = 0;
    // Each key takes effect at its own sample.
    for (const juce::MidiMessageMetadata event : midi) {
        const int position = std::clamp(event.samplePosition, first, buffer.getNumSamples());
        if (position > first) {
            process_segment(*engine, buffer, first, position - first, parameters);
            first = position;
        }
        midi_target_.handle({event.data, static_cast<std::size_t>(std::max(0, event.numBytes))});
    }
    if (first < buffer.getNumSamples()) {
        process_segment(*engine, buffer, first, buffer.getNumSamples() - first, parameters);
    }
    midi.clear();
    meter_.store(engine->telemetry());
}

juce::AudioProcessorParameter* LiveProcessor::getBypassParameter() const {
    return state_.getParameter(id::kBypass);
}

juce::AudioProcessorEditor* LiveProcessor::createEditor() {
    return new LiveEditor(*this);
}

void LiveProcessor::getStateInformation(juce::MemoryBlock& destination) {
    if (const auto xml = state_.copyState().createXml()) {
        copyXmlToBinary(*xml, destination);
    }
}

void LiveProcessor::setStateInformation(const void* data, int size_bytes) {
    const auto xml = getXmlFromBinary(data, size_bytes);
    if (xml != nullptr && xml->hasTagName(state_.state.getType())) {
        state_.replaceState(juce::ValueTree::fromXml(*xml));
    }
}

} // namespace aura::host

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new aura::host::LiveProcessor(); // The plugin wrapper takes ownership
}
