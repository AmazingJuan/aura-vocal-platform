#include "lf_vocal_synth.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

namespace {

using aura::research::kNumFormants;
using aura::research::LfVocal;
using aura::research::LfVocalSpec;
using aura::research::synthesize_lf_vocal;

constexpr double kTwoPi = 2.0 * std::numbers::pi;

LfVocal render(const LfVocalSpec& spec) {
    auto vocal = synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.value_or(LfVocal{});
}

TEST(LfVocalSynth, ConstantPitchEpochsAreExactlyPeriodic) {
    LfVocalSpec spec;
    spec.f0_hz = 217.3; // Incommensurate with the sample rate
    const LfVocal vocal = render(spec);
    ASSERT_EQ(vocal.gci_time_sec.size(), 217U);
    for (std::size_t i = 1; i < vocal.gci_time_sec.size(); ++i) {
        ASSERT_NEAR(vocal.gci_time_sec[i] - vocal.gci_time_sec[i - 1], 1.0 / 217.3, 1.0e-12);
    }
}

TEST(LfVocalSynth, ExactlyOneCycleElapsesBetweenEpochsUnderModulation) {
    LfVocalSpec spec;
    spec.f0_hz = 180.0;
    spec.glide_st_per_sec = 10.0;
    spec.vibrato_depth_cents = 120.0;
    const LfVocal vocal = render(spec);
    ASSERT_GT(vocal.gci_time_sec.size(), 180U);
    const auto f0 = [&](double t) {
        const double cents = 1000.0 * t + 120.0 * std::sin(kTwoPi * 5.5 * t);
        return 180.0 * std::exp2(cents / 1200.0);
    };
    for (std::size_t i = 1; i < vocal.gci_time_sec.size(); ++i) {
        // Independent check: midpoint rule with Richardson extrapolation.
        const double from = vocal.gci_time_sec[i - 1];
        const double length = vocal.gci_time_sec[i] - from;
        const auto midpoint = [&](int steps) {
            double sum = 0.0;
            for (int k = 0; k < steps; ++k) {
                sum += f0(from + length * (k + 0.5) / steps);
            }
            return sum * length / steps;
        };
        ASSERT_NEAR((4.0 * midpoint(64) - midpoint(32)) / 3.0, 1.0, 1.0e-10);
    }
    for (std::size_t n = 0; n < vocal.f0_hz.size(); n += 997) {
        ASSERT_NEAR(vocal.f0_hz[n], f0(static_cast<double>(n) / 96000.0), 1.0e-9);
    }
}

TEST(LfVocalSynth, ExcitationPeaksAtTheReportedEpochs) {
    for (const double f0_hz : {55.0, 220.0, 1000.0}) {
        LfVocalSpec spec;
        spec.f0_hz = f0_hz;
        spec.vibrato_depth_cents = 50.0;
        const LfVocal vocal = render(spec);
        const auto half_period = static_cast<std::ptrdiff_t>(0.3 * 96000.0 / f0_hz);
        for (std::size_t i = 1; i + 1 < vocal.gci_time_sec.size(); ++i) {
            const double gci_samples = vocal.gci_time_sec[i] * 96000.0;
            const auto centre = vocal.excitation.begin() + std::lround(gci_samples);
            const auto lowest = std::min_element(centre - half_period, centre + half_period);
            ASSERT_NEAR(static_cast<double>(lowest - vocal.excitation.begin()), gci_samples, 1.0);
        }
    }
}

TEST(LfVocalSynth, PeriodDoublingAlternatesSpacingAndStrength) {
    LfVocalSpec spec;
    spec.f0_hz = 80.0;
    spec.period_doubling = 0.15;
    spec.amplitude_alternation = 0.4;
    const LfVocal vocal = render(spec);
    ASSERT_GE(vocal.gci_time_sec.size(), 78U);
    for (std::size_t i = 2; i < vocal.gci_time_sec.size(); ++i) {
        const double pair = vocal.gci_time_sec[i] - vocal.gci_time_sec[i - 2];
        ASSERT_NEAR(pair, 2.0 / 80.0, 1.0e-12) << "the modal F0 stays 80 Hz";
        const double latest = vocal.gci_time_sec[i] - vocal.gci_time_sec[i - 1];
        ASSERT_GT(std::abs(2.0 * latest - pair) / pair, 0.02);
        ASSERT_NEAR(vocal.gci_amplitude[i] + vocal.gci_amplitude[i - 1], 1.6, 1.0e-12);
    }
}

TEST(LfVocalSynth, TractMatchesTheAnalyticAllPoleResponse) {
    LfVocalSpec spec;
    spec.f0_hz = 200.0; // 480 samples per period, so harmonics fall on exact DFT bins
    const LfVocal vocal = render(spec);
    constexpr std::size_t kPeriod = 480;
    const std::size_t start = vocal.excitation.size() - kPeriod;
    const auto harmonic = [&](const auto& signal, int h) {
        std::complex<double> sum = 0.0;
        for (std::size_t n = 0; n < kPeriod; ++n) {
            sum += static_cast<double>(signal[start + n]) *
                   std::polar(1.0, -kTwoPi * h * static_cast<double>(n) / kPeriod);
        }
        return sum;
    };
    const auto tract = [&](double frequency_hz) {
        std::complex<double> response = 1.0;
        const std::complex<double> z1 = std::polar(1.0, -kTwoPi * frequency_hz / 96000.0);
        for (std::size_t i = 0; i < kNumFormants; ++i) {
            const double r = std::exp(-std::numbers::pi * spec.bandwidth_hz[i] / 96000.0);
            const double b1 = 2.0 * r * std::cos(kTwoPi * spec.formant_start_hz[i] / 96000.0);
            response *= (1.0 - b1 + r * r) / (1.0 - b1 * z1 + r * r * z1 * z1);
        }
        return response;
    };
    // The output is peak-normalised, so compare relative to the first harmonic.
    const std::complex<double> gain =
        harmonic(vocal.audio, 1) / harmonic(vocal.excitation, 1) / tract(200.0);
    for (int h = 2; h <= 20; ++h) {
        const std::complex<double> measured =
            harmonic(vocal.audio, h) / harmonic(vocal.excitation, h) / gain;
        EXPECT_NEAR(std::abs(measured / tract(200.0 * h)), 1.0, 1.0e-3) << "harmonic " << h;
    }
}

TEST(LfVocalSynth, FormantTracksFollowTheSpecAndAudioIsBounded) {
    LfVocalSpec spec;
    spec.formant_end_hz = {300.0, 2200.0, 2900.0, 3600.0};
    spec.aspiration_level = 0.05;
    const LfVocal vocal = render(spec);
    ASSERT_EQ(vocal.formants_hz.size(), vocal.audio.size() * kNumFormants);
    EXPECT_EQ(vocal.formants_hz[0], 700.0);
    EXPECT_NEAR(vocal.formants_hz[48000 * kNumFormants + 1], 0.5 * (1220.0 + 2200.0), 1.0e-9);
    const float peak = std::ranges::max(vocal.audio, {}, [](float v) { return std::abs(v); });
    EXPECT_FLOAT_EQ(std::abs(peak), 0.5F);
    EXPECT_EQ(render(spec).audio, vocal.audio) << "same seed, same audio";
}

TEST(LfVocalSynth, RejectsOutOfRangeParameters) {
    const auto rejected = [](auto&& mutate) {
        LfVocalSpec spec;
        mutate(spec);
        return !synthesize_lf_vocal(spec).has_value();
    };
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.f0_hz = 0.0; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.f0_hz = kNaN; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.rd = 5.0; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.period_doubling = 0.6; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.duration_sec = -1.0; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.bandwidth_hz[2] = 0.0; }));
    EXPECT_TRUE(rejected([](LfVocalSpec& s) { s.sample_rate_hz = 1.0e9; }));
}

} // namespace
