#pragma once
#include "aura/core/seq_lock.hpp"
#include "engine_host.hpp"
#include "live_parameters.hpp"
#include "midi_target.hpp"

#include <atomic>
#include <juce_audio_processors/juce_audio_processors.h>
#include <mutex>

namespace aura::host {

// Thin JUCE adapter around RealTimeVocalEngine for one vocal track, mono or stereo.
class LiveProcessor final : public juce::AudioProcessor, private juce::Timer {
  public:
    LiveProcessor();
    ~LiveProcessor() override;

    void prepareToPlay(double sample_rate_hz, int max_block_frames) override;
    void releaseResources() override {}
    void reset() override { needs_reset_.store(true); }
    bool isBusesLayoutSupported(const BusesLayout& layout) const override;
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override;
    using AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "AURA Live"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    juce::AudioProcessorParameter* getBypassParameter() const override;

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destination) override;
    void setStateInformation(const void* data, int size_bytes) override;

    // Builds a new engine if the voice range or latency mode changed. Message thread; the timer
    // calls it, because a parameter may change on the audio thread.
    void apply_engine_config();

    [[nodiscard]] juce::AudioProcessorValueTreeState& state() noexcept { return state_; }
    // For one reader; leaves `reading` as it is if the audio thread is just writing.
    void read_meter(synthesis::EngineTelemetry& reading) const noexcept {
        (void)meter_.try_load(reading);
    }

  private:
    static constexpr int kConfigPollHz = 10;

    void timerCallback() override { apply_engine_config(); }
    void process_segment(RealTimeVocalEngine& engine, juce::AudioBuffer<float>& buffer, int first,
                         int count, RetuneParameters& parameters) noexcept;

    juce::AudioProcessorValueTreeState state_;
    LiveParameters parameters_;
    std::mutex setup_mutex_; // Between host and message thread; the audio thread never takes it
    EngineConfig config_;
    EngineHost engine_;
    MidiTarget midi_target_;
    std::atomic<bool> needs_reset_{false};
    core::SeqLock<synthesis::EngineTelemetry> meter_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LiveProcessor)
};

} // namespace aura::host
