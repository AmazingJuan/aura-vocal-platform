#include "midi_target.hpp"

#include <array>
#include <gtest/gtest.h>

namespace {

using aura::host::MidiTarget;

void send(MidiTarget& target, uint8_t status, uint8_t first, uint8_t second) {
    target.handle(std::array{status, first, second});
}

TEST(MidiTarget, LatestHeldKeyWins) {
    MidiTarget target;
    EXPECT_FALSE(target.cents().has_value());
    send(target, 0x90, 69, 100);
    send(target, 0x93, 72, 100);
    EXPECT_EQ(target.cents(), 300.0);
    send(target, 0x80, 72, 0);
    EXPECT_EQ(target.cents(), 0.0);
    send(target, 0x90, 69, 0); // Velocity 0 is a release
    EXPECT_FALSE(target.cents().has_value());
}

TEST(MidiTarget, BendsByTwoSemitones) {
    MidiTarget target;
    send(target, 0x90, 69, 100);
    send(target, 0xE0, 0, 0);
    EXPECT_EQ(target.cents(), -200.0);
    send(target, 0xE0, 0, 64);
    EXPECT_EQ(target.cents(), 0.0);
}

TEST(MidiTarget, SurvivesFloodsAndFragments) {
    MidiTarget target;
    for (int note = 0; note < 128; ++note) {
        send(target, 0x90, static_cast<uint8_t>(note), 1);
    }
    EXPECT_EQ(target.cents(), 5800.0);
    target.handle({});
    target.handle(std::array<uint8_t, 1>{0x90});
    EXPECT_EQ(target.cents(), 5800.0);
    send(target, 0xB0, 123, 0);
    EXPECT_FALSE(target.cents().has_value());
}

} // namespace
