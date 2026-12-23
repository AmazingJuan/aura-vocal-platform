#include "aura/core/arena_storage.hpp"
#include "aura/core/newest_first_history.hpp"
#include "aura/synthesis/grain_scheduler.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

namespace {

using aura::synthesis::FractionalReader;
using aura::synthesis::GrainScheduler;
using aura::synthesis::GrainSettings;
using aura::synthesis::PitchMarkTracker;

constexpr double kPeriod = 200.0;
constexpr double kLookahead = 58.0;
constexpr std::size_t kHistory = 2000;

// Feeds a sine with the period of the marks; returns the direct output from `start` on.
struct Rig {
    Rig() {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(reader.prepare(arena));
        EXPECT_TRUE(grains.prepare(kLookahead, arena));
        EXPECT_TRUE(history.prepare(kHistory, arena));
        marks.prepare(48000.0, 800.0);
        marks.set_period(kPeriod, false);
    }
    static double sine(double time) { return std::sin(2.0 * std::numbers::pi * time / kPeriod); }
    double next(const GrainSettings& settings) {
        history.push(static_cast<float>(sine(time)));
        marks.advance(time, history.data(), kHistory, reader);
        if (time == kHistory) {
            grains.start(time - kLookahead, marks);
        }
        double output = 0.0;
        if (time >= kHistory) {
            output = grains
                         .process(time - kLookahead, time, marks, settings, reader,
                                  {history.data(), kHistory}, history.data())
                         .direct;
        }
        time += 1.0;
        return output;
    }
    aura::core::ArenaStorage storage{
        FractionalReader::required_arena_bytes() + GrainScheduler::required_arena_bytes() +
        aura::core::NewestFirstHistory<float>::required_arena_bytes(kHistory)};
    FractionalReader reader;
    GrainScheduler grains;
    aura::core::NewestFirstHistory<float> history;
    PitchMarkTracker marks;
    double time = 0.0;
};

TEST(GrainScheduler, ReproducesTheInputAtNeutralRatio) {
    Rig rig;
    for (int n = 0; n < 8000; ++n) {
        const double output = rig.next({});
        if (rig.time > kHistory) {
            ASSERT_NEAR(output, Rig::sine(rig.time - 1.0 - kLookahead), 1.0e-4);
            ASSERT_TRUE(rig.grains.is_aligned());
        }
    }
}

TEST(GrainScheduler, SlidesBackOntoTheInputAfterAShift) {
    Rig rig;
    for (int n = 0; n < 5050; ++n) {
        (void)rig.next({1.1});
    }
    EXPECT_FALSE(rig.grains.is_aligned());
    for (int n = 0; n < 60 * 200; ++n) { // At most 50 periods at 1 % each
        (void)rig.next({1.0});
    }
    EXPECT_TRUE(rig.grains.is_aligned());
}

// Counts rising zero crossings: a resampled sine has the shifted pitch.
TEST(GrainScheduler, ResampledGrainsShiftThePitchWithoutAudibleGaps) {
    for (const double ratio : {0.5, 0.8, 1.25, 2.0}) {
        Rig rig;
        int crossings = 0;
        double previous = 0.0;
        double peak = 0.0;
        constexpr int kSamples = 40000;
        for (int n = 0; n < static_cast<int>(kHistory) + 1000 + kSamples; ++n) {
            const double output = rig.next({ratio, true});
            if (n >= static_cast<int>(kHistory) + 1000) {
                crossings += previous < 0.0 && output >= 0.0 ? 1 : 0;
                peak = std::max(peak, std::abs(output));
            }
            previous = output;
        }
        EXPECT_NEAR(crossings, kSamples / kPeriod * ratio, 1.0) << ratio;
        EXPECT_NEAR(peak, 1.0, 0.01) << ratio;
    }
}

} // namespace
