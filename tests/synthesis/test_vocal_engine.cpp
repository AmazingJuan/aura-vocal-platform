#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/vocal_engine.hpp"
#include "lf_vocal_synth.hpp"
#include "support/harmonic_vowel.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <vector>

namespace {

using aura::CharacterMode;
using aura::RealTimeVocalEngine;
using aura::RetuneParameters;
using aura::analysis::LatencyProfile;
using aura::core::EngineQualityProfile;
using aura::test::harmonic_vowel;
using aura::test::kTestVowels;

struct Rig {
    explicit Rig(double sample_rate_hz, uint32_t channels = 1,
                 LatencyProfile profile = LatencyProfile::LiveUniversal,
                 EngineQualityProfile quality = EngineQualityProfile::RealTimeLiveStage) {
        const aura::core::StreamSpec spec{sample_rate_hz, 512, channels, quality};
        storage = aura::core::ArenaStorage(engine.required_arena_bytes(spec, profile));
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(engine.prepare(spec, profile, arena));
        EXPECT_EQ(arena.bytes_used(), arena.capacity_bytes());
    }

    void process(std::span<const float> input, std::span<float> output,
                 const RetuneParameters& parameters) {
        const float* const in = input.data();
        float* const out = output.data();
        const aura::test::ScopedRtAllocationTrap trap;
        engine.process({&in, &out, 1, static_cast<uint32_t>(input.size()), 0}, parameters);
    }
    std::vector<float> render(std::span<const float> input, const RetuneParameters& parameters) {
        std::vector<float> output(input.size());
        for (std::size_t n = 0; n < input.size(); n += 64) {
            const std::size_t count = std::min<std::size_t>(64, input.size() - n);
            process(input.subspan(n, count), std::span(output).subspan(n, count), parameters);
        }
        return output;
    }

    RealTimeVocalEngine engine;
    aura::core::ArenaStorage storage{0};
};

RetuneParameters snap() {
    RetuneParameters parameters;
    parameters.retune_speed_ms = 0.0F;
    parameters.transition_scoop_pct = 0.0F;
    parameters.humanize_pct = 0.0F;
    return parameters;
}

// Pitch of `audio` in cents relative to A4, one value per 0.5 ms, after `skip_sec`.
std::vector<double> pitch_track(std::span<const float> audio, double rate_hz, double skip_sec) {
    aura::analysis::PitchEpochTracker tracker;
    const aura::core::StreamSpec spec{rate_hz};
    const auto profile = LatencyProfile::LiveUniversal;
    aura::core::ArenaStorage storage(tracker.required_arena_bytes(spec, profile));
    aura::core::PreallocatedArena arena(storage.bytes());
    EXPECT_TRUE(tracker.prepare(spec, profile, arena));
    std::vector<double> cents;
    cents.reserve(audio.size()); // The callback runs in a real-time context
    tracker.process(audio, [&](const aura::analysis::PitchEpochFrame& frame) {
        if (frame.time_sec > skip_sec && frame.pitch.f0_hz > 0.0) {
            cents.push_back(1200.0 * std::log2(frame.pitch.f0_hz / 440.0));
        }
    });
    EXPECT_FALSE(cents.empty());
    return cents;
}

struct Spread {
    double middle;
    double half_range;
};
Spread spread(const std::vector<double>& values) {
    const auto [low, high] = std::ranges::minmax(values);
    return {0.5 * (low + high), 0.5 * (high - low)};
}

class VocalEngineAtRate : public testing::TestWithParam<double> {};

TEST_P(VocalEngineAtRate, ImpulseArrivesAfterExactlyTheReportedLatency) {
    for (const auto profile : {LatencyProfile::LiveHighMid, LatencyProfile::LiveUniversal,
                               LatencyProfile::LiveDeepBass}) {
        for (const auto quality :
             {EngineQualityProfile::RealTimeLiveStage, EngineQualityProfile::RealTimeStudioHQ}) {
            Rig rig(GetParam(), 1, profile, quality);
            std::vector<float> input(4000);
            input[1000] = 1.0F;
            std::vector<float> expected(input.size());
            expected[1000 + rig.engine.latency_samples()] = 1.0F;
            EXPECT_EQ(rig.render(input, snap()), expected);
        }
    }
}

// ADR-006. With no note to correct to, nothing may change, vibrato and slides included.
TEST_P(VocalEngineAtRate, UncorrectedVoicePassesBitForBit) {
    const auto input = harmonic_vowel(GetParam(), 207.0, kTestVowels[0], 0.4);
    RetuneParameters parameters;
    parameters.scale.active_degrees_mask = 0;
    Rig rig(GetParam());
    const auto output = rig.render(input, parameters);
    const std::size_t latency = rig.engine.latency_samples();
    EXPECT_TRUE(std::equal(output.begin() + static_cast<std::ptrdiff_t>(latency), output.end(),
                           input.begin()));
}

TEST_P(VocalEngineAtRate, SnapsAFlatVoiceToTheNote) {
    const auto input = harmonic_vowel(GetParam(), 215.0, kTestVowels[0], 0.8); // 40 cents below A3
    for (const auto character :
         {CharacterMode::OrganicSourceFilter, CharacterMode::ClassicGlottalSnap,
          CharacterMode::HybridModernPop}) {
        RetuneParameters parameters = snap();
        parameters.character = character;
        const auto output = Rig(GetParam()).render(input, parameters);
        const Spread heard = spread(pitch_track(output, GetParam(), 0.4));
        EXPECT_NEAR(heard.middle, -1200.0, 1.0);
        EXPECT_LT(heard.half_range, 2.0);
    }
}

INSTANTIATE_TEST_SUITE_P(AllRates, VocalEngineAtRate,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

TEST(VocalEngine, KeepsOrRemovesVibratoWhileTheCentreIsCorrected) {
    aura::research::LfVocalSpec spec;
    spec.sample_rate_hz = 48000.0;
    spec.duration_sec = 2.5;
    spec.f0_hz = 216.0; // 32 cents below A3
    spec.vibrato_depth_cents = 50.0;
    const auto voice = aura::research::synthesize_lf_vocal(spec);
    ASSERT_TRUE(voice.has_value());
    const auto heard = [&](float depth_pct, EngineQualityProfile quality) {
        RetuneParameters parameters = snap();
        parameters.retune_speed_ms = 2.0F;
        parameters.vibrato_depth_pct = depth_pct;
        Rig rig(48000.0, 1, LatencyProfile::LiveUniversal, quality);
        return spread(pitch_track(rig.render(voice->audio, parameters), 48000.0, 1.2));
    };
    for (const auto quality :
         {EngineQualityProfile::RealTimeLiveStage, EngineQualityProfile::RealTimeStudioHQ}) {
        const Spread natural = heard(100.0F, quality);
        EXPECT_NEAR(natural.middle, -1200.0, 8.0);
        EXPECT_NEAR(natural.half_range, 50.0, 12.0);
        const Spread flat = heard(0.0F, quality);
        EXPECT_NEAR(flat.middle, -1200.0, 8.0);
        EXPECT_LT(flat.half_range, 12.0);
    }
}

TEST(VocalEngine, FollowsTheMidiTarget) {
    const auto input = harmonic_vowel(48000.0, 220.0, kTestVowels[2], 0.8);
    RetuneParameters parameters = snap();
    parameters.midi_target_override = true;
    parameters.midi_target_cents = -900.0F;
    const auto output = Rig(48000.0).render(input, parameters);
    EXPECT_NEAR(spread(pitch_track(output, 48000.0, 0.4)).middle, -900.0, 2.0);
}

TEST(VocalEngine, OutputDoesNotDependOnTheBlockSize) {
    auto input = harmonic_vowel(44100.0, 150.0, kTestVowels[1], 0.6);
    const auto noise = aura::test::white_noise(3000, 5);
    std::ranges::transform(noise, input.begin() + 12000, [](float x) { return 0.2F * x; });
    RetuneParameters parameters;
    parameters.dry_wet_mix = 0.7F;
    parameters.formant_shift_st = 2.0F;
    const auto expected = Rig(44100.0).render(input, parameters);
    Rig rig(44100.0);
    std::vector<float> output(input.size());
    std::size_t position = 0;
    aura::test::feed_in_random_blocks(input, 17, [&](std::span<const float> block) {
        rig.process(block, std::span(output).subspan(position, block.size()), parameters);
        position += block.size();
    });
    EXPECT_EQ(output, expected);
}

TEST(VocalEngine, StereoIsProcessedInPlaceAndStaysStereo) {
    const auto voice = harmonic_vowel(48000.0, 215.0, kTestVowels[0], 0.5);
    std::vector<float> left = voice;
    std::vector<float> right(voice.size());
    std::ranges::transform(voice, right.begin(), [](float x) { return 0.5F * x; });
    Rig rig(48000.0, 2);
    const std::array<float*, 2> channels{left.data(), right.data()};
    rig.engine.process({channels.data(), channels.data(), 2, static_cast<uint32_t>(left.size()), 0},
                       snap());
    double worst = 0.0;
    for (std::size_t n = 0; n < left.size(); ++n) {
        worst = std::max(worst, std::abs(static_cast<double>(right[n] - 0.5F * left[n])));
    }
    EXPECT_LT(worst, 1.0e-4);
    EXPECT_NEAR(spread(pitch_track(left, 48000.0, 0.3)).middle, -1200.0, 1.0);
}

TEST(VocalEngine, DryMixIsTheDelayedInput) {
    const auto input = harmonic_vowel(48000.0, 215.0, kTestVowels[0], 0.3);
    RetuneParameters parameters = snap();
    parameters.dry_wet_mix = 0.0F;
    Rig rig(48000.0);
    const auto output = rig.render(input, parameters);
    EXPECT_TRUE(
        std::equal(output.begin() + rig.engine.latency_samples(), output.end(), input.begin()));
}

TEST(VocalEngine, SurvivesHostileInputAndSettings) {
    auto input = harmonic_vowel(48000.0, 130.0, kTestVowels[0], 0.5);
    for (std::size_t n = 100; n < input.size(); n += 997) {
        constexpr std::array kBad{std::numeric_limits<float>::quiet_NaN(),
                                  -std::numeric_limits<float>::infinity(), 1.0e30F, 1.0e-42F};
        input[n] = kBad[n % kBad.size()];
    }
    RetuneParameters parameters;
    parameters.formant_shift_st = std::numeric_limits<float>::quiet_NaN();
    parameters.throat_length_pct = -5.0F;
    parameters.vibrato_depth_pct = 1.0e9F;
    parameters.dry_wet_mix = std::numeric_limits<float>::quiet_NaN();
    const auto output = Rig(48000.0).render(input, parameters);
    EXPECT_TRUE(std::ranges::all_of(
        output, [](float x) { return std::abs(x) <= aura::core::kOutputCeilingLinear; }));
    Rig(48000.0).render({}, parameters);
}

TEST(VocalEngine, RejectsWhatItCannotDo) {
    RealTimeVocalEngine engine;
    const auto profile = LatencyProfile::LiveUniversal;
    aura::core::ArenaStorage storage(1U << 22U);
    for (const aura::core::StreamSpec& spec :
         {aura::core::StreamSpec{8000.0}, aura::core::StreamSpec{48000.0, 512, 3},
          aura::core::StreamSpec{48000.0, 512, 0}}) {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_FALSE(engine.prepare(spec, profile, arena));
    }
    const aura::core::StreamSpec spec;
    aura::core::PreallocatedArena arena(
        storage.bytes().first(engine.required_arena_bytes(spec, profile) - 64));
    EXPECT_FALSE(engine.prepare(spec, profile, arena));
    std::vector<float> audio(100, 1.0F);
    float* const channel = audio.data();
    engine.process({&channel, &channel, 1, 100, 0}, {});
    EXPECT_EQ(audio, std::vector<float>(100, 0.0F));
}

} // namespace
