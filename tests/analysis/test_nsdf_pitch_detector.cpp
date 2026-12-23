#include "aura/analysis/nsdf_pitch_detector.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "support/harmonic_vowel.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <span>
#include <vector>

namespace {

using aura::analysis::LatencyProfile;
using aura::analysis::NsdfPitchDetector;
using aura::analysis::PitchEstimate;
using aura::analysis::PitchHint;

constexpr double kRateHz = aura::core::SidechainDecimator::kOutputRateHz;
constexpr std::size_t kHop = 8; // 0.5 ms, as in the tracker

struct Detector {
    explicit Detector(LatencyProfile profile)
        : storage(NsdfPitchDetector::required_arena_bytes(profile)) {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(detector.prepare(profile, arena));
    }

    // Pushes `audio` and returns the last estimate.
    PitchEstimate run(std::span<const float> audio, const PitchHint& hint = {}) {
        PitchEstimate last;
        for (std::size_t n = 0; n < audio.size(); ++n) {
            detector.push(audio[n]);
            if ((n + 1) % kHop == 0) {
                last = detector.estimate(hint);
            }
        }
        return last;
    }

    aura::core::ArenaStorage storage;
    NsdfPitchDetector detector;
};

double cents(double hz, double reference_hz) {
    return 1200.0 * std::log2(hz / reference_hz);
}

TEST(NsdfPitchDetector, FindsThePitchOfSteadyVowels) {
    for (const auto& vowel : aura::test::kTestVowels) {
        for (const double f0_hz : {82.0, 147.0, 262.0, 523.0, 1047.0}) {
            Detector detector(LatencyProfile::LiveUniversal);
            const PitchEstimate estimate =
                detector.run(aura::test::harmonic_vowel(kRateHz, f0_hz, vowel, 0.3));
            ASSERT_GT(estimate.f0_hz, 0.0) << vowel.name << ' ' << f0_hz;
            EXPECT_NEAR(cents(estimate.f0_hz, f0_hz), 0.0, 2.0) << vowel.name << ' ' << f0_hz;
            EXPECT_GT(estimate.confidence, 0.9) << vowel.name << ' ' << f0_hz;
            EXPECT_NEAR(estimate.period_samples * estimate.f0_hz, kRateHz, 1.0e-6 * kRateHz);
        }
    }
}

TEST(NsdfPitchDetector, ReachesEachProfilesPitchFloor) {
    for (const LatencyProfile profile : {LatencyProfile::LiveHighMid, LatencyProfile::LiveUniversal,
                                         LatencyProfile::LiveDeepBass}) {
        const double floor_hz = aura::analysis::min_f0_hz(profile);
        Detector detector(profile);
        const PitchEstimate estimate = detector.run(
            aura::test::harmonic_vowel(kRateHz, floor_hz, aura::test::kTestVowels[0], 0.4));
        ASSERT_GT(estimate.f0_hz, 0.0) << floor_hz;
        EXPECT_NEAR(cents(estimate.f0_hz, floor_hz), 0.0, 5.0) << floor_hz;
    }
}

TEST(NsdfPitchDetector, SilenceAndNoiseAreUnvoiced) {
    Detector detector(LatencyProfile::LiveUniversal);
    EXPECT_EQ(detector.run(std::vector<float>(4000, 0.0F)).f0_hz, 0.0);

    uint32_t state = 12345U;
    std::vector<float> noise(8000);
    for (float& sample : noise) {
        state = state * 1664525U + 1013904223U;
        sample = 0.5F * (static_cast<float>(state >> 8) / 8388608.0F - 1.0F);
    }
    std::size_t voiced = 0;
    std::size_t hops = 0;
    for (std::size_t first = 0; first + kHop <= noise.size(); first += kHop) {
        hops += 1;
        voiced += detector.run(std::span(noise).subspan(first, kHop)).f0_hz > 0.0 ? 1U : 0U;
    }
    EXPECT_LT(static_cast<double>(voiced), 0.02 * static_cast<double>(hops));
}

TEST(NsdfPitchDetector, AHintChoosesBetweenMeasuredPeaksOnly) {
    const auto voice = aura::test::harmonic_vowel(kRateHz, 220.0, aura::test::kTestVowels[0], 0.3);
    const double period = kRateHz / 220.0;
    {
        // An octave below is a peak the detector measured as well; a trusted hint may select it.
        Detector detector(LatencyProfile::LiveUniversal);
        const PitchEstimate estimate = detector.run(voice, {2.0 * period, 1.0});
        EXPECT_NEAR(cents(estimate.f0_hz, 110.0), 0.0, 2.0);
    }
    {
        // An untrusted hint is ignored.
        Detector detector(LatencyProfile::LiveUniversal);
        const PitchEstimate estimate = detector.run(voice, {2.0 * period, 0.2});
        EXPECT_NEAR(cents(estimate.f0_hz, 220.0), 0.0, 2.0);
    }
    {
        // A period with no peak of its own is never invented.
        Detector detector(LatencyProfile::LiveUniversal);
        const PitchEstimate estimate = detector.run(voice, {1.5 * period, 1.0});
        EXPECT_NEAR(cents(estimate.f0_hz, 220.0), 0.0, 2.0);
    }
}

TEST(NsdfPitchDetector, ResetForgetsThePreviousVoice) {
    Detector detector(LatencyProfile::LiveUniversal);
    static_cast<void>(
        detector.run(aura::test::harmonic_vowel(kRateHz, 300.0, aura::test::kTestVowels[1], 0.2)));
    detector.detector.reset();
    EXPECT_EQ(detector.run(std::vector<float>(kHop, 0.0F)).f0_hz, 0.0);
}

} // namespace
