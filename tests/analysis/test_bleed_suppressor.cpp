#include "aura/analysis/bleed_suppressor.hpp"
#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/core/arena_storage.hpp"
#include "lf_vocal_synth.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace {

using aura::analysis::BleedSuppressor;
using aura::analysis::LatencyProfile;
using aura::analysis::PitchEpochFrame;
using aura::analysis::PitchEpochTracker;
using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;

struct Rig {
    Rig() : storage(BleedSuppressor::required_arena_bytes()) {
        PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(suppressor.prepare(arena));
        EXPECT_LT(arena.capacity_bytes() - arena.bytes_used(), aura::core::kCacheLineBytes);
    }
    std::vector<float> run(std::span<const float> input) {
        std::vector<float> output(input.size());
        std::ranges::transform(input, output.begin(),
                               [this](float x) { return suppressor.process(x); });
        return output;
    }
    ArenaStorage storage;
    BleedSuppressor suppressor;
};

std::vector<float> voice(double sample_rate_hz, double f0_hz, double duration_sec) {
    aura::research::LfVocalSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    spec.duration_sec = duration_sec;
    spec.f0_hz = f0_hz;
    spec.vibrato_depth_cents = 30.0;
    auto vocal = aura::research::synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.has_value() ? vocal->audio : std::vector<float>{};
}

// Snare-like hits, four per second: a 190 Hz drum shell under a burst of noise.
std::vector<float> drums(double sample_rate_hz, std::size_t count) {
    auto hits = aura::test::white_noise(count, 11);
    for (std::size_t n = 0; n < count; ++n) {
        const double t = std::fmod(static_cast<double>(n) / sample_rate_hz, 0.25);
        const double shell = std::sin(2.0 * std::numbers::pi * 190.0 * t);
        hits[n] = static_cast<float>(std::exp(-t / 0.05) *
                                     (0.7 * static_cast<double>(hits[n]) + 0.5 * shell));
    }
    return hits;
}

double power(std::span<const float> samples) {
    double sum = 0.0;
    for (const float x : samples) {
        sum += static_cast<double>(x) * static_cast<double>(x);
    }
    return sum / static_cast<double>(samples.size());
}

std::vector<float> mix(std::vector<float> clean, std::span<const float> bleed, double snr_db) {
    const auto gain =
        static_cast<float>(std::sqrt(power(clean) / power(bleed) * std::pow(10.0, -snr_db / 10.0)));
    for (std::size_t n = 0; n < clean.size(); ++n) {
        clean[n] += gain * bleed[n];
    }
    return clean;
}

TEST(BleedSuppressorTest, DisabledItPassesEverySampleUnchanged) {
    Rig rig;
    const auto input = aura::test::white_noise(5000, 1);
    EXPECT_EQ(rig.run(input), input);
}

TEST(BleedSuppressorTest, SwitchingOffRestoresTransparencyAfterOneCrossfade) {
    Rig rig;
    const auto input = drums(16000.0, 3200);
    rig.suppressor.set_enabled(true);
    EXPECT_NE(rig.run(input), input);
    rig.suppressor.set_enabled(false);
    static_cast<void>(rig.run(std::span{input}.first(64)));
    EXPECT_EQ(rig.run(input), input);
}

TEST(BleedSuppressorTest, DrumsAreCutFarMoreThanTheVoice) {
    const auto level_db = [](const std::vector<float>& input) {
        Rig rig;
        rig.suppressor.set_enabled(true);
        const auto output = rig.run(input);
        constexpr std::size_t kSettled = 8000;
        return 10.0 * std::log10(power(std::span{output}.subspan(kSettled)) /
                                 power(std::span{input}.subspan(kSettled)));
    };
    const double voice_db = level_db(voice(16000.0, 220.0, 2.0));
    const double drums_db = level_db(drums(16000.0, 32000));
    EXPECT_GT(voice_db, -3.0);
    EXPECT_LT(drums_db, voice_db - 6.0);
}

TEST(BleedSuppressorTest, ResetRepeatsTheSameOutput) {
    Rig rig;
    rig.suppressor.set_enabled(true);
    const auto input = drums(16000.0, 4001); // Ends inside a hop
    const auto first = rig.run(input);
    rig.suppressor.reset();
    EXPECT_EQ(rig.run(input), first);
}

TEST(BleedSuppressorTest, NothingAllocatesAndSilenceStaysSilent) {
    Rig rig;
    rig.suppressor.set_enabled(true);
    float loudest = 0.0F;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        for (int n = 0; n < 4000; ++n) {
            loudest = std::max(loudest, std::abs(rig.suppressor.process(0.0F)));
        }
        rig.suppressor.reset();
    }
    EXPECT_EQ(loudest, 0.0F);
}

// The complete tracker with the filter switched on.
struct TrackerRig {
    explicit TrackerRig(double sample_rate_hz) {
        spec.sample_rate_hz = sample_rate_hz;
        storage = ArenaStorage(tracker.required_arena_bytes(spec, LatencyProfile::LiveUniversal));
        PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(tracker.prepare(spec, LatencyProfile::LiveUniversal, arena));
    }
    aura::core::StreamSpec spec;
    PitchEpochTracker tracker;
    ArenaStorage storage{0};
};

double gross_error_pct(TrackerRig& rig, std::span<const float> audio, double f0_hz) {
    std::size_t wrong = 0;
    std::size_t count = 0;
    rig.tracker.reset();
    rig.tracker.process(audio, [&](const PitchEpochFrame& frame) {
        if (frame.time_sec > 0.5) {
            const double cents = frame.pitch.f0_hz > 0.0
                                     ? std::abs(1200.0 * std::log2(frame.pitch.f0_hz / f0_hz))
                                     : 1200.0;
            wrong += cents > 100.0 ? 1U : 0U; // The voice itself moves by 30 cents
            ++count;
        }
    });
    return 100.0 * static_cast<double>(wrong) / static_cast<double>(count);
}

TEST(BleedSuppressorTest, TrackerMakesFarFewerErrorsUnderDrums) {
    constexpr double kRateHz = 48000.0;
    TrackerRig rig(kRateHz);
    double without = 0.0;
    double with = 0.0;
    for (const double f0_hz : {147.0, 220.0, 330.0, 494.0}) {
        const auto clean = voice(kRateHz, f0_hz, 2.5);
        const auto mixture = mix(clean, drums(kRateHz, clean.size()), 5.0);
        rig.tracker.set_bleed_filter_enabled(false);
        without += gross_error_pct(rig, mixture, f0_hz);
        rig.tracker.set_bleed_filter_enabled(true);
        with += gross_error_pct(rig, mixture, f0_hz);
    }
    RecordProperty("gross_errors_without_pct", std::to_string(without / 4.0));
    RecordProperty("gross_errors_with_pct", std::to_string(with / 4.0));
    EXPECT_GT(without, 4.0); // The test is hard enough to mean something
    // Synthetic drums are unlike the recorded ones of the training set, where the gain is larger.
    EXPECT_LT(with, 0.65 * without);
}

TEST(BleedSuppressorTest, TrackerOutputDoesNotDependOnTheHostBlockSize) {
    for (const double rate_hz : {44100.0, 192000.0}) {
        TrackerRig rig(rate_hz);
        rig.tracker.set_bleed_filter_enabled(true);
        const auto clean = voice(rate_hz, 220.0, 0.6);
        const auto mixture = mix(clean, drums(rate_hz, clean.size()), 5.0);
        std::vector<double> whole;
        std::vector<double> parts;
        whole.reserve(1300);
        parts.reserve(1300);
        rig.tracker.reset();
        rig.tracker.process(mixture,
                            [&](const PitchEpochFrame& f) { whole.push_back(f.pitch.f0_hz); });
        rig.tracker.reset();
        aura::test::feed_in_random_blocks(mixture, 5, [&](std::span<const float> block) {
            rig.tracker.process(block,
                                [&](const PitchEpochFrame& f) { parts.push_back(f.pitch.f0_hz); });
        });
        EXPECT_FALSE(whole.empty());
        EXPECT_EQ(whole, parts) << rate_hz;
    }
}

TEST(BleedSuppressorTest, TrackerRecoversFromInvalidInput) {
    constexpr double kRateHz = 48000.0;
    TrackerRig rig(kRateHz);
    rig.tracker.set_bleed_filter_enabled(true);
    auto audio = voice(kRateHz, 220.0, 1.5);
    audio[100] = std::numeric_limits<float>::quiet_NaN();
    audio[2000] = std::numeric_limits<float>::infinity();
    EXPECT_LT(gross_error_pct(rig, audio, 220.0), 1.0);
}

} // namespace
