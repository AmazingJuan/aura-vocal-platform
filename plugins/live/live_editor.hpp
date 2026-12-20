#pragma once
#include "aura/synthesis/vocal_engine.hpp"

#include <juce_audio_processors/juce_audio_processors.h>

namespace aura::host {

class LiveProcessor;

// Sung note, target note and how far apart they are.
class PitchMeter final : public juce::Component, private juce::Timer {
  public:
    explicit PitchMeter(const LiveProcessor& processor);
    void paint(juce::Graphics& graphics) override;

  private:
    void timerCallback() override;

    const LiveProcessor& processor_;
    synthesis::EngineTelemetry reading_;
};

// Test harness editor: a meter above JUCE's generic controls. The real interface is Phase 7.
class LiveEditor final : public juce::AudioProcessorEditor {
  public:
    explicit LiveEditor(LiveProcessor& processor);
    void paint(juce::Graphics& graphics) override;
    void resized() override;

  private:
    PitchMeter meter_;
    juce::GenericAudioProcessorEditor controls_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LiveEditor)
};

} // namespace aura::host
