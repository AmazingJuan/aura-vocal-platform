#include "live_processor.hpp"
#include "support/harmonic_vowel.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {

using aura::host::LiveProcessor;
namespace id = aura::host::id;

class LiveProcessorTest : public testing::Test {
  protected:
    void prepare(double rate_hz, int channels, int block = 512) {
        const auto set =
            channels == 1 ? juce::AudioChannelSet::mono() : juce::AudioChannelSet::stereo();
        ASSERT_TRUE(processor_.setBusesLayout({{set}, {set}}));
        processor_.setRateAndBufferSizeDetails(rate_hz, block);
        processor_.prepareToPlay(rate_hz, block);
    }
    void set(const char* name, float value) {
        auto* const parameter = processor_.state().getParameter(name);
        ASSERT_NE(parameter, nullptr) << name;
        parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
    }
    // Every channel hears the same; returns the last one.
    std::vector<float> render(const std::vector<float>& input, juce::MidiBuffer midi = {}) {
        const int channels = processor_.getMainBusNumInputChannels();
        std::vector<float> output(input.size());
        constexpr int kBlock = 480;
        juce::AudioBuffer<float> buffer(channels, kBlock);
        for (std::size_t n = 0; n < input.size(); n += kBlock) {
            const int count = static_cast<int>(std::min<std::size_t>(kBlock, input.size() - n));
            buffer.setSize(channels, count, false, false, true);
            for (int c = 0; c < channels; ++c) {
                buffer.copyFrom(c, 0, input.data() + n, count);
            }
            {
                const aura::test::ScopedRtAllocationTrap trap;
                processor_.processBlock(buffer, midi);
            }
            std::copy_n(buffer.getReadPointer(channels - 1), count,
                        output.begin() + static_cast<std::ptrdiff_t>(n));
        }
        return output;
    }
    void expect_impulse_at_reported_latency() {
        std::vector<float> input(6000);
        input[1000] = 0.5F;
        std::vector<float> expected(input.size());
        expected[static_cast<std::size_t>(1000 + processor_.getLatencySamples())] = 0.5F;
        EXPECT_EQ(render(input), expected);
    }

    juce::ScopedJuceInitialiser_GUI juce_;
    LiveProcessor processor_;
};

TEST_F(LiveProcessorTest, ReportedLatencyIsThePhysicalImpulseDelay) {
    for (const double rate_hz : {44100.0, 48000.0, 96000.0, 192000.0}) {
        for (const int channels : {1, 2}) {
            for (int range = 0; range < 3; ++range) {
                for (int quality = 0; quality < 2; ++quality) {
                    set(id::kRange, static_cast<float>(range));
                    set(id::kQuality, static_cast<float>(quality));
                    prepare(rate_hz, channels);
                    EXPECT_GT(processor_.getLatencySamples(), 0);
                    expect_impulse_at_reported_latency();
                }
            }
        }
    }
}

TEST_F(LiveProcessorTest, VoiceRangeChangesWhilePlaying) {
    prepare(48000.0, 2);
    EXPECT_EQ(processor_.getLatencySamples(), 134);
    set(id::kRange, 2.0F);
    set(id::kRange, 0.0F);
    processor_.apply_engine_config();
    EXPECT_EQ(processor_.getLatencySamples(), 105);
    expect_impulse_at_reported_latency();
    set(id::kRange, 2.0F);
    processor_.apply_engine_config();
    EXPECT_EQ(processor_.getLatencySamples(), 211);
    expect_impulse_at_reported_latency();
}

TEST_F(LiveProcessorTest, BypassIsTheDelayedInput) {
    const auto voice = aura::test::harmonic_vowel(48000.0, 215.0, aura::test::kTestVowels[0], 0.3);
    set(id::kBypass, 1.0F);
    prepare(48000.0, 2);
    const auto output = render(voice);
    EXPECT_TRUE(
        std::equal(output.begin() + processor_.getLatencySamples(), output.end(), voice.begin()));
}

TEST_F(LiveProcessorTest, HeldKeySetsTheNoteFromItsOwnSample) {
    const auto voice = aura::test::harmonic_vowel(48000.0, 220.0, aura::test::kTestVowels[2], 1.0);
    set(id::kMidiTarget, 1.0F);
    set(id::kRetuneMs, 0.0F);
    prepare(48000.0, 2);
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(1, 60, 1.0F), 100);
    const auto output = render(voice, midi);
    const double c4_hz = 440.0 * std::exp2(-9.0 / 12.0);
    EXPECT_NEAR(aura::test::strongest_hz(output, 48000.0, 200.0, 300.0), c4_hz, 2.0);
}

TEST_F(LiveProcessorTest, StateSurvivesTheRoundTrip) {
    set(id::kRetuneMs, 123.0F);
    set(id::kScale, 4.0F);
    set(id::kRange, 2.0F);
    juce::MemoryBlock saved;
    processor_.getStateInformation(saved);
    LiveProcessor other;
    other.setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
    EXPECT_NEAR(other.state().getRawParameterValue(id::kRetuneMs)->load(), 123.0F, 0.1F);
    EXPECT_EQ(other.state().getRawParameterValue(id::kScale)->load(), 4.0F);
    EXPECT_EQ(other.state().getRawParameterValue(id::kRange)->load(), 2.0F);
    other.setStateInformation("garbage", 7);
    EXPECT_EQ(other.state().getRawParameterValue(id::kScale)->load(), 4.0F);
}

TEST_F(LiveProcessorTest, SilentBeforeItIsPrepared) {
    juce::AudioBuffer<float> buffer(2, 64);
    buffer.setSample(0, 3, 1.0F);
    juce::MidiBuffer midi;
    processor_.processBlock(buffer, midi);
    EXPECT_EQ(buffer.getMagnitude(0, 64), 0.0F);
}

} // namespace
