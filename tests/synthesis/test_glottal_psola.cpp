#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/glottal_psola.hpp"
#include "support/harmonic_vowel.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

using aura::analysis::LatencyProfile;
using aura::analysis::PitchEpochFrame;
using aura::analysis::PitchEpochTracker;
using aura::core::EngineQualityProfile;
using aura::core::PhonationState;
using aura::synthesis::CharacterMode;
using aura::synthesis::GlottalPsola;
using aura::synthesis::LowBandFilter;
using aura::synthesis::SynthesisFrame;
using aura::synthesis::SynthesisParameters;
using aura::test::harmonic_vowel;
using aura::test::kTestVowels;

constexpr double kTwoSemitonesUp = 1.122462048309373;

// The real tracker drives the synthesizer, so its errors are part of every figure.
struct Rig {
    using Control = std::function<void(SynthesisFrame&)>;

    explicit Rig(double sample_rate_hz,
                 EngineQualityProfile quality = EngineQualityProfile::RealTimeLiveStage,
                 LatencyProfile profile = LatencyProfile::LiveUniversal) {
        spec.sample_rate_hz = sample_rate_hz;
        spec.profile = quality;
        tracker_storage = aura::core::ArenaStorage(tracker.required_arena_bytes(spec, profile));
        aura::core::PreallocatedArena tracker_arena(tracker_storage.bytes());
        EXPECT_TRUE(tracker.prepare(spec, profile, tracker_arena));
        storage = aura::core::ArenaStorage(synthesizer.required_arena_bytes(spec, profile));
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(synthesizer.prepare(spec, profile, arena));
        EXPECT_GT(arena.bytes_used() + aura::core::kCacheLineBytes, arena.capacity_bytes());
    }

    void process(std::span<const float> input, std::span<float> output, const Control& control) {
        const aura::test::ScopedRtAllocationTrap trap;
        tracker.process(input, [&](const PitchEpochFrame& frame) {
            SynthesisFrame hop{frame.time_sec,        frame.pitch.f0_hz,    frame.pitch.confidence,
                               frame.phonation.state, frame.epoch_time_sec, 1.0};
            control(hop);
            synthesizer.push_frame(hop);
        });
        synthesizer.process(input, output);
    }

    std::vector<float> render(std::span<const float> input, const Control& control) {
        std::vector<float> output(input.size());
        for (std::size_t n = 0; n < input.size(); n += 64) {
            const std::size_t count = std::min<std::size_t>(64, input.size() - n);
            process(input.subspan(n, count), std::span(output).subspan(n, count), control);
        }
        return output;
    }
    std::vector<float> render(std::span<const float> input, double ratio) {
        return render(input, [ratio](SynthesisFrame& frame) { frame.pitch_ratio = ratio; });
    }

    aura::core::StreamSpec spec;
    PitchEpochTracker tracker;
    GlottalPsola synthesizer;
    aura::core::ArenaStorage tracker_storage{0};
    aura::core::ArenaStorage storage{0};
};

// Number of samples from `first` on that are not the input `latency` samples earlier.
std::size_t altered_samples(std::span<const float> input, std::span<const float> output,
                            std::size_t latency, std::size_t first = 0) {
    std::size_t altered = 0;
    for (std::size_t n = first; n < output.size(); ++n) {
        altered += output[n] != (n < latency ? 0.0F : input[n - latency]) ? 1U : 0U;
    }
    return altered;
}

class ThdN : public testing::TestWithParam<std::tuple<double, EngineQualityProfile>> {};

TEST_P(ThdN, TwoSemitoneShiftsStayBelowTheLimit) {
    const auto [f0_hz, quality] = GetParam();
    const double limit_db = quality == EngineQualityProfile::RealTimeStudioHQ ? -80.0 : -72.0;
    for (const auto& vowel : kTestVowels) {
        const auto input = harmonic_vowel(48000.0, f0_hz, vowel, 0.9);
        for (const double ratio : {1.0 / kTwoSemitonesUp, kTwoSemitonesUp}) {
            Rig rig(48000.0, quality);
            const auto output = rig.render(input, ratio);
            EXPECT_LT(
                aura::test::thd_n_db(output, 48000.0, f0_hz * ratio, LowBandFilter::kCleanEdgeHz),
                limit_db)
                << vowel.name << " x" << ratio;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Vowels, ThdN,
    testing::Combine(testing::Values(82.1, 110.3, 220.7, 330.9, 441.9, 660.7, 883.1),
                     testing::Values(EngineQualityProfile::RealTimeLiveStage,
                                     EngineQualityProfile::RealTimeStudioHQ)),
    [](const auto& test) {
        return std::to_string(std::lround(std::get<0>(test.param))) +
               (std::get<1>(test.param) == EngineQualityProfile::RealTimeStudioHQ ? "HzStudio"
                                                                                  : "HzLive");
    });

class GlottalPsolaAtRate : public testing::TestWithParam<double> {};

TEST_P(GlottalPsolaAtRate, UnshiftedOutputIsTheDelayedInputBitForBit) {
    const auto input = harmonic_vowel(GetParam(), 196.0, kTestVowels[0], 0.3);
    for (const auto quality :
         {EngineQualityProfile::RealTimeLiveStage, EngineQualityProfile::RealTimeStudioHQ}) {
        Rig rig(GetParam(), quality);
        const auto output = rig.render(input, 1.0);
        EXPECT_EQ(altered_samples(input, output, rig.synthesizer.latency_samples()), 0U);
    }
}

TEST_P(GlottalPsolaAtRate, ReturnsToTheDelayLineAfterAShift) {
    const double rate_hz = GetParam();
    const auto input = harmonic_vowel(rate_hz, 196.0, kTestVowels[0], 0.8);
    Rig rig(rate_hz);
    const auto output = rig.render(input, [](SynthesisFrame& frame) {
        frame.pitch_ratio = frame.time_sec < 0.3 ? kTwoSemitonesUp : 1.0;
    });
    const std::size_t latency = rig.synthesizer.latency_samples();
    EXPECT_GT(altered_samples(input, std::span(output).first(input.size() / 4), latency), 1000U);
    // 0.3 s of shift, at most 50 periods to slide back, and the crossfade
    EXPECT_EQ(altered_samples(input, output, latency, static_cast<std::size_t>(0.62 * rate_hz)),
              0U);
}

INSTANTIATE_TEST_SUITE_P(AllRates, GlottalPsolaAtRate,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

TEST(GlottalPsola, LatencyMatchesTheProfiles) {
    EXPECT_LE(Rig(48000.0).synthesizer.latency_samples(), 134U);
    const auto live = EngineQualityProfile::RealTimeLiveStage;
    EXPECT_LE(Rig(48000.0, live, LatencyProfile::LiveHighMid).synthesizer.latency_samples(), 106U);
    EXPECT_LE(Rig(48000.0, live, LatencyProfile::LiveDeepBass).synthesizer.latency_samples(), 211U);
    EXPECT_LE(Rig(48000.0, EngineQualityProfile::RealTimeStudioHQ).synthesizer.latency_samples(),
              360U);
}

// Shift on and off, all modes and formants, in random host blocks.
TEST(GlottalPsola, OutputDoesNotDependOnTheBlockSize) {
    auto input = harmonic_vowel(44100.0, 147.0, kTestVowels[1], 0.5);
    const auto noise = aura::test::white_noise(4000, 3);
    std::ranges::transform(noise, input.begin() + 9000, [](float x) { return 0.2F * x; });
    const Rig::Control control = [](SynthesisFrame& frame) {
        frame.pitch_ratio = std::fmod(frame.time_sec, 0.2) < 0.12 ? 0.9 : 1.0;
    };
    for (const auto character :
         {CharacterMode::OrganicSourceFilter, CharacterMode::ClassicGlottalSnap}) {
        Rig reference(44100.0);
        reference.synthesizer.set_parameters({character, 3.0, 100.0});
        const auto expected = reference.render(input, control);
        Rig rig(44100.0);
        rig.synthesizer.set_parameters({character, 3.0, 100.0});
        std::vector<float> output(input.size());
        std::size_t position = 0;
        aura::test::feed_in_random_blocks(input, 11, [&](std::span<const float> block) {
            rig.process(block, std::span(output).subspan(position, block.size()), control);
            position += block.size();
        });
        EXPECT_EQ(output, expected);
    }
}

TEST(GlottalPsola, ClassicSnapMovesTheFormantsAndOrganicKeepsThem) {
    constexpr double kF0Hz = 100.0;
    constexpr double kRatio = 1.5;
    const auto input = harmonic_vowel(48000.0, kF0Hz, kTestVowels[0], 0.9);
    const auto first_formant = [&](const SynthesisParameters& parameters, double ratio) {
        Rig rig(48000.0);
        rig.synthesizer.set_parameters(parameters);
        return aura::test::strongest_hz(rig.render(input, ratio), 48000.0, 300.0, 1600.0);
    };
    const auto classic = CharacterMode::ClassicGlottalSnap;
    // The strongest harmonic can be at most half the harmonic spacing away from the formant.
    EXPECT_NEAR(first_formant({}, kRatio), 700.0, 80.0);
    EXPECT_NEAR(first_formant({classic}, kRatio), 1050.0, 80.0);
    EXPECT_NEAR(first_formant({CharacterMode::OrganicSourceFilter, 5.0}, 1.0), 934.0, 70.0);
    EXPECT_NEAR(first_formant({CharacterMode::OrganicSourceFilter, 0.0, 140.0}, 1.0), 500.0, 70.0);
}

TEST(GlottalPsola, AirAboveTheCrossoverPassesUntouched) {
    auto input = harmonic_vowel(96000.0, 220.0, kTestVowels[0], 0.9);
    for (std::size_t n = 0; n < input.size(); ++n) {
        input[n] += 0.01F * static_cast<float>(std::sin(2.0 * std::numbers::pi * 0.1875 *
                                                        static_cast<double>(n))); // 18 kHz
    }
    Rig rig(96000.0);
    const auto output = rig.render(input, kTwoSemitonesUp);
    const auto before = aura::test::power_spectrum(input, 96000.0);
    const auto after = aura::test::power_spectrum(output, 96000.0);
    EXPECT_NEAR(after[9000] / before[9000], 1.0, 1.0e-3);
}

// Unvoiced and plosive hops bypass the shifter although the pitch ratio stays up.
TEST(GlottalPsola, UnvoicedSoundPassesUntouched) {
    for (const auto state : {PhonationState::Unvoiced, PhonationState::Plosive}) {
        const auto input = harmonic_vowel(48000.0, 196.0, kTestVowels[0], 0.5);
        Rig rig(48000.0);
        const auto output = rig.render(input, [state](SynthesisFrame& frame) {
            frame.pitch_ratio = kTwoSemitonesUp;
            if (frame.time_sec > 0.3) {
                frame.f0_hz = 0.0;
                frame.phonation = state;
            }
        });
        const double fade_sec = state == PhonationState::Plosive ? 0.0015 : 0.0055;
        EXPECT_EQ(altered_samples(input, output, rig.synthesizer.latency_samples(),
                                  static_cast<std::size_t>((0.3 + fade_sec) * 48000.0)),
                  0U);
    }
}

// Risk R-02: with low confidence, wrong closures must not reach the sound.
TEST(GlottalPsola, LowConfidenceFallsBackWithoutBuzz) {
    constexpr double kF0Hz = 196.0;
    const auto input = harmonic_vowel(48000.0, kF0Hz, kTestVowels[0], 1.2);
    Rig rig(48000.0);
    uint32_t seed = 1;
    const auto output = rig.render(input, [&seed](SynthesisFrame& frame) {
        frame.pitch_ratio = kTwoSemitonesUp;
        if (frame.time_sec > 0.4) {
            frame.confidence = 0.5;
            seed = seed * 1664525U + 1013904223U;
            const double jitter = static_cast<double>(seed >> 16U) / 65536.0 - 0.5;
            frame.f0_hz *= 1.0 + 0.1 * jitter;
            frame.epoch_time_sec = frame.time_sec - 0.002 * jitter;
        }
    });
    EXPECT_LT(
        aura::test::thd_n_db(output, 48000.0, kF0Hz * kTwoSemitonesUp, LowBandFilter::kCleanEdgeHz),
        -60.0);
}

TEST(GlottalPsola, TransitionsDoNotClick) {
    const auto input = harmonic_vowel(48000.0, 130.8, kTestVowels[2], 0.8);
    const auto roughness = [](std::span<const float> audio) {
        double worst = 0.0;
        for (std::size_t n = 2; n < audio.size(); ++n) {
            const double bend = static_cast<double>(audio[n]) -
                                2.0 * static_cast<double>(audio[n - 1]) +
                                static_cast<double>(audio[n - 2]);
            worst = std::max(worst, std::abs(bend));
        }
        return worst;
    };
    Rig rig(48000.0);
    const auto output = rig.render(input, [](SynthesisFrame& frame) {
        frame.pitch_ratio = std::fmod(frame.time_sec, 0.25) < 0.1 ? 1.2 : 1.0;
        if (std::fmod(frame.time_sec, 0.2) > 0.17) {
            frame.f0_hz = 0.0;
        }
    });
    // The first samples are the onset of the input itself.
    EXPECT_LT(roughness(std::span(output).subspan(1000)),
              2.0 * roughness(std::span(std::as_const(input)).subspan(1000)));
}

TEST(GlottalPsola, SurvivesHostileInput) {
    auto input = aura::test::white_noise(48000, 9);
    const auto vowel = harmonic_vowel(48000.0, 110.0, kTestVowels[0], 0.6);
    std::ranges::copy(vowel, input.begin() + 9000);
    for (std::size_t n = 100; n < input.size(); n += 997) {
        constexpr std::array kBad{std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(), -1.0e30F, 1.0e-42F};
        input[n] = kBad[n % kBad.size()];
    }
    for (const double ratio : {0.0, 0.5, 2.0, 1.0e9}) {
        for (const double formants_st : {-12.0, 12.0}) {
            Rig rig(48000.0);
            rig.synthesizer.set_parameters({CharacterMode::OrganicSourceFilter, formants_st,
                                            formants_st < 0.0 ? 140.0 : 70.0});
            const auto output = rig.render(input, ratio);
            EXPECT_TRUE(std::ranges::all_of(
                output, [](float x) { return std::isfinite(x) && std::abs(x) < 80.0F; }));
        }
    }
}

TEST(GlottalPsola, InvalidSettingsCountAsNeutral) {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    const auto input = harmonic_vowel(48000.0, 196.0, kTestVowels[0], 0.3);
    Rig rig(48000.0);
    rig.synthesizer.set_parameters({CharacterMode::OrganicSourceFilter, kNan, kNan});
    const auto output = rig.render(input, kNan);
    EXPECT_EQ(altered_samples(input, output, rig.synthesizer.latency_samples()), 0U);
}

TEST(GlottalPsola, SmallArenaIsReportedAndSilent) {
    GlottalPsola synthesizer;
    const aura::core::StreamSpec spec;
    const auto profile = LatencyProfile::LiveUniversal;
    aura::core::ArenaStorage storage(synthesizer.required_arena_bytes(spec, profile) - 64);
    aura::core::PreallocatedArena arena(storage.bytes());
    EXPECT_FALSE(synthesizer.prepare(spec, profile, arena));
    std::vector<float> audio(100, 1.0F);
    synthesizer.process(audio, audio);
    EXPECT_EQ(audio, std::vector<float>(100, 0.0F));
}

} // namespace
