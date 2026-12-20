#include "aura/core/arena_storage.hpp"
#include "aura/core/newest_first_history.hpp"
#include "aura/synthesis/pitch_mark_tracker.hpp"
#include "support/harmonic_vowel.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {

using aura::synthesis::FractionalReader;
using aura::synthesis::PitchMarkTracker;

constexpr double kRateHz = 48000.0;
constexpr std::size_t kHistory = 4000;

struct Rig {
    Rig() {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(reader.prepare(arena));
        EXPECT_TRUE(history.prepare(kHistory, arena));
        marks.prepare(kRateHz, kRateHz / 63.0);
    }
    void feed(std::span<const float> audio) {
        for (const float sample : audio) {
            history.push(sample);
            marks.advance(time, history.data(), kHistory, reader);
            time += 1.0;
        }
    }
    aura::core::ArenaStorage storage{
        FractionalReader::required_arena_bytes() +
        aura::core::NewestFirstHistory<float>::required_arena_bytes(kHistory)};
    FractionalReader reader;
    aura::core::NewestFirstHistory<float> history;
    PitchMarkTracker marks;
    double time = 0.0;
};

TEST(PitchMarkTracker, MeasuresThePeriodFarBelowOneSample) {
    for (const double f0_hz : {82.1, 220.7, 883.1}) {
        for (const auto& vowel : aura::test::kTestVowels) {
            Rig rig;
            rig.feed(std::vector<float>(1000, 0.0F));
            rig.marks.set_period(1.005 * kRateHz / f0_hz, true); // 9 cents off
            rig.feed(aura::test::harmonic_vowel(kRateHz, f0_hz, vowel, 0.3));
            EXPECT_NEAR(rig.marks.period(), kRateHz / f0_hz, 2.0e-3) << vowel.name << f0_hz;
        }
    }
}

TEST(PitchMarkTracker, HoldsThePeriodWithoutTrust) {
    Rig rig;
    rig.marks.set_period(200.0, true);
    rig.marks.set_period(240.0, false);
    rig.feed(aura::test::harmonic_vowel(kRateHz, kRateHz / 240.0, aura::test::kTestVowels[0], 0.2));
    EXPECT_EQ(rig.marks.period(), 200.0);
}

TEST(PitchMarkTracker, FollowsTheDetectorAfterALeap) {
    Rig rig;
    rig.marks.set_period(400.0, true);
    rig.feed(aura::test::harmonic_vowel(kRateHz, 120.0, aura::test::kTestVowels[0], 0.1));
    rig.marks.set_period(200.0, true);
    rig.feed(aura::test::harmonic_vowel(kRateHz, 240.0, aura::test::kTestVowels[0], 0.1));
    EXPECT_NEAR(rig.marks.period(), 200.0, 0.01);
}

TEST(PitchMarkTracker, MovesOntoTheClosuresAndIgnoresTheirJitter) {
    PitchMarkTracker marks;
    marks.prepare(kRateHz, kRateHz / 63.0);
    marks.set_period(400.0, true);
    EXPECT_EQ(marks.observe_epoch(1000.0), 0.0);
    for (int k = 1; k < 40; ++k) {
        ASSERT_EQ(marks.observe_epoch(1000.0 + 400.0 * k + (k % 2 == 0 ? 20.0 : -20.0)), 0.0);
    }
    double moved = 0.0;
    for (int k = 40; k < 80; ++k) {
        moved += marks.observe_epoch(1120.0 + 400.0 * k);
    }
    EXPECT_NEAR(moved, 120.0, 0.15 * 400.0);
    marks.set_period(0.0, true);
    EXPECT_FALSE(marks.is_active());
}

} // namespace
