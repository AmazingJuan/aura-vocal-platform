#include "aura/analysis/zff_epoch_detector.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "lf_vocal_synth.hpp"
#include "support/harmonic_vowel.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <span>
#include <vector>

namespace {

using aura::analysis::GlottalEpoch;
using aura::analysis::LatencyProfile;
using aura::analysis::ZffEpochDetector;

constexpr double kRateHz = aura::core::SidechainDecimator::kOutputRateHz;

struct Detector {
    explicit Detector(LatencyProfile profile)
        : storage(ZffEpochDetector::required_arena_bytes(profile)) {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(detector.prepare(profile, arena));
    }

    std::vector<GlottalEpoch> run(std::span<const float> audio, double period_samples) {
        std::vector<GlottalEpoch> epochs;
        for (const float sample : audio) {
            if (const std::optional<GlottalEpoch> epoch =
                    detector.process(sample, period_samples)) {
                epochs.push_back(*epoch);
            }
        }
        return epochs;
    }

    aura::core::ArenaStorage storage;
    ZffEpochDetector detector;
};

// Glottal pulses, unlike a sum of harmonics, have closures to find.
std::vector<float> lf_vowel(double f0_hz, const aura::test::VowelFormants& vowel) {
    aura::research::LfVocalSpec spec;
    spec.sample_rate_hz = kRateHz;
    spec.duration_sec = 0.5;
    spec.f0_hz = f0_hz;
    spec.formant_start_hz = vowel.formants_hz;
    spec.formant_end_hz = vowel.formants_hz;
    auto vocal = aura::research::synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.has_value() ? vocal->audio : std::vector<float>{};
}

TEST(ZffEpochDetector, FindsOneEpochPerPeriod) {
    for (const auto& vowel : aura::test::kTestVowels) {
        for (const double f0_hz : {98.0, 147.0, 220.0, ZffEpochDetector::kMaxAccurateF0Hz}) {
            const double period = kRateHz / f0_hz;
            Detector detector(LatencyProfile::LiveUniversal);
            const std::vector<GlottalEpoch> epochs = detector.run(lf_vowel(f0_hz, vowel), period);
            // The first 0.1 s let the filters settle.
            std::size_t checked = 0;
            for (std::size_t k = 1; k < epochs.size(); ++k) {
                if (epochs[k - 1].time_samples < 0.1 * kRateHz) {
                    continue;
                }
                EXPECT_NEAR(epochs[k].time_samples - epochs[k - 1].time_samples, period, 1.5)
                    << vowel.name << ' ' << f0_hz << " epoch " << k;
                EXPECT_GT(epochs[k].amplitude, 0.0);
                ++checked;
            }
            EXPECT_GT(static_cast<double>(checked), 0.35 * f0_hz) << vowel.name << ' ' << f0_hz;
        }
    }
}

TEST(ZffEpochDetector, UnvoicedHopsYieldNoEpochs) {
    const auto voice = aura::test::harmonic_vowel(kRateHz, 150.0, aura::test::kTestVowels[2], 0.3);
    Detector detector(LatencyProfile::LiveUniversal);
    EXPECT_TRUE(detector.run(voice, 0.0).empty());
}

TEST(ZffEpochDetector, ResidualHistoryIsReadable) {
    const auto voice = aura::test::harmonic_vowel(kRateHz, 120.0, aura::test::kTestVowels[0], 0.2);
    Detector detector(LatencyProfile::LiveDeepBass);
    static_cast<void>(detector.run(voice, kRateHz / 120.0));
    ASSERT_NE(detector.detector.residual(), nullptr);
    detector.detector.reset();
    EXPECT_TRUE(detector.run(std::vector<float>(64, 0.0F), 0.0).empty());
}

} // namespace
