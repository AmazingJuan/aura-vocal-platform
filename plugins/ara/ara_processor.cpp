#include <juce_audio_processors/juce_audio_processors.h>

namespace aura::host {

namespace {

// Plays what the host assigned through ARA; without ARA it passes its input through.
class AraProcessor final : public juce::AudioProcessor, public juce::AudioProcessorARAExtension {
  public:
    AraProcessor()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

    void prepareToPlay(double sample_rate_hz, int max_block_frames) override {
        prepareToPlayForARA(sample_rate_hz, max_block_frames, getMainBusNumOutputChannels(),
                            getProcessingPrecision());
    }
    void releaseResources() override { releaseResourcesForARA(); }
    bool isBusesLayoutSupported(const BusesLayout& layout) const override {
        const juce::AudioChannelSet output = layout.getMainOutputChannelSet();
        return output == layout.getMainInputChannelSet() &&
               (output == juce::AudioChannelSet::mono() ||
                output == juce::AudioChannelSet::stereo());
    }
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& /*midi*/) override {
        (void)processBlockForARA(buffer, isRealtime(), getPlayHead());
    }
    using AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override { return nullptr; }
    bool hasEditor() const override { return false; }
    const juce::String getName() const override { return "AURA ARA Skeleton"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override {
        double seconds = 0.0;
        return getTailLengthSecondsForARA(seconds) ? seconds : 0.0;
    }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {} // The document holds the state
    void setStateInformation(const void*, int) override {}

  private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AraProcessor)
};

} // namespace

} // namespace aura::host

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new aura::host::AraProcessor(); // The plugin wrapper takes ownership
}
