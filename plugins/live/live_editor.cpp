#include "live_editor.hpp"

#include "live_processor.hpp"

#include <algorithm>
#include <cmath>

namespace aura::host {

namespace {

constexpr int kMeterHeight = 96;
constexpr int kMeterHz = 30;
const juce::Colour kBackground{0xff15181d};
const juce::Colour kText{0xffe6e9ee};
const juce::Colour kDim{0xff8a93a0};
const juce::Colour kAccent{0xff4fd1c5};

juce::String note_name(double cents) {
    const int note = 69 + static_cast<int>(std::lround(cents / 100.0));
    return juce::MidiMessage::getMidiNoteName(note, true, true, 4);
}

} // namespace

PitchMeter::PitchMeter(const LiveProcessor& processor) : processor_(processor) {
    startTimerHz(kMeterHz);
}

void PitchMeter::timerCallback() {
    processor_.read_meter(reading_);
    repaint();
}

void PitchMeter::paint(juce::Graphics& graphics) {
    auto area = getLocalBounds().reduced(16, 10);
    auto scale = area.removeFromBottom(18).toFloat();
    graphics.setColour(reading_.is_voiced ? kText : kDim);
    graphics.setFont(juce::FontOptions(34.0F));
    graphics.drawText(reading_.is_voiced ? note_name(reading_.target_cents) : "-", area,
                      juce::Justification::centredLeft);
    graphics.setFont(juce::FontOptions(15.0F));
    graphics.setColour(kDim);
    const double off = reading_.sung_cents - reading_.target_cents;
    graphics.drawText(reading_.is_voiced
                          ? "sung " + juce::String(juce::roundToInt(off)) + " ct,  shift " +
                                juce::String(juce::roundToInt(reading_.shift_cents)) + " ct"
                          : juce::String("no voice"),
                      area, juce::Justification::centredRight);
    graphics.setColour(kDim.withAlpha(0.4F));
    graphics.fillRect(scale.withSizeKeepingCentre(scale.getWidth(), 2.0F));
    graphics.fillRect(scale.withSizeKeepingCentre(2.0F, scale.getHeight()));
    if (reading_.is_voiced) {
        const auto position = static_cast<float>(std::clamp(off / 100.0, -1.0, 1.0));
        graphics.setColour(kAccent);
        graphics.fillEllipse(
            juce::Rectangle<float>(12.0F, 12.0F)
                .withCentre({scale.getCentreX() + position * 0.5F * (scale.getWidth() - 12.0F),
                             scale.getCentreY()}));
    }
}

LiveEditor::LiveEditor(LiveProcessor& processor)
    : AudioProcessorEditor(processor), meter_(processor), controls_(processor) {
    addAndMakeVisible(meter_);
    addAndMakeVisible(controls_);
    setResizable(true, true);
    setResizeLimits(420, 300, 1200, 1400);
    setSize(520, 640);
}

void LiveEditor::paint(juce::Graphics& graphics) {
    graphics.fillAll(kBackground);
}

void LiveEditor::resized() {
    auto area = getLocalBounds();
    meter_.setBounds(area.removeFromTop(kMeterHeight));
    controls_.setBounds(area);
}

} // namespace aura::host
