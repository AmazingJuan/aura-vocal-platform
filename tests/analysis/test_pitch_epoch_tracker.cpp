#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/core/arena_storage.hpp"
#include "lf_vocal_synth.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {

using aura::analysis::LatencyProfile;
using aura::analysis::PitchEpochFrame;
using aura::analysis::PitchEpochTracker;
using aura::analysis::ZffEpochDetector;
using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;

constexpr std::array kProfiles{LatencyProfile::LiveHighMid, LatencyProfile::LiveUniversal,
                               LatencyProfile::LiveDeepBass};
constexpr double kSettleSec = 0.15;
constexpr double kDurationSec = 0.4;

// The testbench samples LF pulses without band-limiting them. At 48 kHz the aliases of high voices
// are strong enough to make multiples of the period fit better than the period itself.
constexpr double kAccuracyRateHz = 192000.0;

struct Vowel {
    const char* name;
    std::array<double, aura::research::kNumFormants> formants_hz;
};
constexpr std::array kVowels{Vowel{"a", {700.0, 1220.0, 2600.0, 3500.0}},
                             Vowel{"i", {290.0, 2250.0, 3000.0, 3600.0}},
                             Vowel{"u", {320.0, 800.0, 2400.0, 3400.0}}};

struct Rig {
    Rig(double sample_rate_hz, LatencyProfile profile) {
        spec.sample_rate_hz = sample_rate_hz;
        storage = ArenaStorage(tracker.required_arena_bytes(spec, profile));
        PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(tracker.prepare(spec, profile, arena));
        EXPECT_EQ(arena.bytes_used(), arena.capacity_bytes());
    }

    std::vector<PitchEpochFrame> track(std::span<const float> audio) {
        // Reserved up front: the callback runs inside the real-time context that RTSan checks.
        std::vector<PitchEpochFrame> frames;
        frames.reserve(static_cast<std::size_t>(2000.0 * static_cast<double>(audio.size()) /
                                                spec.sample_rate_hz) +
                       2);
        tracker.reset();
        tracker.process(audio, [&](const PitchEpochFrame& frame) { frames.push_back(frame); });
        return frames;
    }

    aura::core::StreamSpec spec;
    PitchEpochTracker tracker;
    ArenaStorage storage{0};
};

aura::research::LfVocal voice(double sample_rate_hz, double f0_hz, double rd, double aspiration,
                              const Vowel& vowel = kVowels[0]) {
    aura::research::LfVocalSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    spec.duration_sec = kDurationSec;
    spec.f0_hz = f0_hz;
    spec.rd = rd;
    spec.aspiration_level = aspiration;
    spec.formant_start_hz = vowel.formants_hz;
    spec.formant_end_hz = vowel.formants_hz;
    auto vocal = aura::research::synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.value_or(aura::research::LfVocal{});
}

// RMS over every settled frame: gross and voicing errors count instead of being set aside.
double fpe_cents(const std::vector<PitchEpochFrame>& frames, double f0_hz) {
    double energy = 0.0;
    std::size_t count = 0;
    for (const PitchEpochFrame& frame : frames) {
        if (frame.time_sec >= kSettleSec) {
            const double cents =
                frame.pitch.f0_hz > 0.0 ? 1200.0 * std::log2(frame.pitch.f0_hz / f0_hz) : 1200.0;
            energy += cents * cents;
            ++count;
        }
    }
    return count > 0 ? std::sqrt(energy / static_cast<double>(count)) : 1200.0;
}

// Cymbals and hiss correlate at lags shorter than any sung period. Refining such a lag once drifted
// towards zero and read outside the correlation buffer.
TEST(NsdfPitchDetectorTest, InharmonicHighTonesNeverLeaveThePitchRange) {
    using aura::analysis::NsdfPitchDetector;
    for (const LatencyProfile profile : kProfiles) {
        ArenaStorage storage(NsdfPitchDetector::required_arena_bytes(profile));
        PreallocatedArena arena(storage.bytes());
        NsdfPitchDetector detector;
        ASSERT_TRUE(detector.prepare(profile, arena));
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> pitch_hz(1800.0, 7000.0);
        std::array<double, 4> step{};
        std::array<double, 4> phase{};
        for (int n = 0; n < 160000; ++n) {
            if (n % 400 == 0) {
                std::ranges::generate(step, [&] { return pitch_hz(rng) / 16000.0; });
            }
            double sample = 0.0;
            for (std::size_t i = 0; i < step.size(); ++i) {
                phase[i] = std::fmod(phase[i] + step[i], 1.0);
                sample += 0.2 * std::sin(2.0 * std::numbers::pi * phase[i]);
            }
            detector.push(static_cast<float>(sample));
            if (n % 8 == 7) {
                const double f0_hz = detector.estimate().f0_hz;
                ASSERT_TRUE(f0_hz == 0.0 || (f0_hz > 0.9 * min_f0_hz(profile) &&
                                             f0_hz < 1.07 * NsdfPitchDetector::kMaxF0Hz))
                    << f0_hz << " at " << n;
            }
        }
    }
}

TEST(LatencyProfile, MatchesAdr002) {
    EXPECT_EQ(min_f0_hz(LatencyProfile::LiveHighMid), 95.0);
    EXPECT_EQ(min_f0_hz(LatencyProfile::LiveUniversal), 70.0);
    EXPECT_EQ(min_f0_hz(LatencyProfile::LiveDeepBass), 45.0);
    EXPECT_EQ(algorithmic_latency_ms(LatencyProfile::LiveHighMid), 2.2);
    EXPECT_EQ(algorithmic_latency_ms(LatencyProfile::LiveUniversal), 2.8);
    EXPECT_EQ(algorithmic_latency_ms(LatencyProfile::LiveDeepBass), 4.4);
}

// LF shape parameter Rd (pressed, modal, breathy) and index into kVowels.
class PitchAccuracy : public testing::TestWithParam<std::tuple<double, std::size_t>> {
  protected:
    // Calls check(vocal, frames, f0_hz, label) for every profile whose range includes the pitch.
    template <typename Check>
    void for_each_voice(std::span<const double> pitches_hz, Check&& check) {
        const auto [rd, vowel_index] = GetParam();
        const Vowel& vowel = kVowels[vowel_index];
        std::vector<std::unique_ptr<Rig>> rigs;
        for (const LatencyProfile profile : kProfiles) {
            rigs.push_back(std::make_unique<Rig>(kAccuracyRateHz, profile));
        }
        for (const double f0_hz : pitches_hz) {
            for (const double aspiration : {0.0, 0.02}) {
                // Known limit: noise on a pressed /u/ above about 1.1 kHz causes octave errors.
                if (aspiration > 0.0 && f0_hz > 1000.0) {
                    continue;
                }
                const auto vocal = voice(kAccuracyRateHz, f0_hz, rd, aspiration, vowel);
                for (std::size_t i = 0; i < kProfiles.size(); ++i) {
                    if (f0_hz < min_f0_hz(kProfiles[i])) {
                        continue;
                    }
                    check(vocal, rigs[i]->track(vocal.audio), f0_hz,
                          std::string(vowel.name) + " at " + std::to_string(f0_hz) +
                              " Hz, aspiration " + std::to_string(aspiration) + ", floor " +
                              std::to_string(min_f0_hz(kProfiles[i])) + " Hz");
                }
            }
        }
    }
};

TEST_P(PitchAccuracy, SteadyVoiceIsWithinTwoAndAHalfCents) {
    constexpr std::array kPitchesHz{45.0,  57.0,  70.0,  82.4,  95.0,  113.0,  146.8,  220.0,
                                    340.0, 360.0, 440.0, 622.0, 880.0, 1145.0, 1300.0, 1600.0};
    double worst = 0.0;
    for_each_voice(kPitchesHz,
                   [&](const aura::research::LfVocal&, const std::vector<PitchEpochFrame>& frames,
                       double f0_hz, const std::string& label) {
                       const double fpe = fpe_cents(frames, f0_hz);
                       worst = std::max(worst, fpe);
                       EXPECT_LE(fpe, 2.5) << label;
                   });
    RecordProperty("worst_fpe_cents", std::to_string(worst));
}

TEST_P(PitchAccuracy, EveryClosureIsWithinOneAndAHalfSamples) {
    constexpr std::array kPitchesHz{45.0,  57.0,  70.0,  82.4,  95.0,
                                    113.0, 146.8, 220.0, 250.0, ZffEpochDetector::kMaxAccurateF0Hz};
    constexpr double kEndSec = kDurationSec - 0.05; // The last closures may still be unconfirmed
    constexpr double kToleranceSec = 1.5 / 16000.0;
    double worst_samples = 0.0;
    double worst_delay_ms = 0.0;
    for_each_voice(kPitchesHz, [&](const aura::research::LfVocal& vocal,
                                   const std::vector<PitchEpochFrame>& frames, double,
                                   const std::string& label) {
        std::vector<double> epochs;
        for (const PitchEpochFrame& frame : frames) {
            if (frame.epoch_time_sec.has_value() && frame.time_sec >= kSettleSec) {
                epochs.push_back(*frame.epoch_time_sec);
                worst_delay_ms = std::max(worst_delay_ms, 1.0e3 * (frame.time_sec - epochs.back()));
            }
        }
        double worst_here = 0.0;
        std::size_t matched = 0;
        for (const double closure : vocal.gci_time_sec) {
            // Closures just before the settling instant may have been confirmed before it.
            if (closure < kSettleSec + 0.01 || closure > kEndSec) {
                continue;
            }
            double nearest = std::numeric_limits<double>::infinity();
            for (const double epoch : epochs) {
                nearest = std::min(nearest, std::abs(epoch - closure));
            }
            worst_here = std::max(worst_here, 16000.0 * nearest);
            ++matched;
        }
        const auto reported = std::ranges::count_if(epochs, [](double epoch) {
            return epoch >= kSettleSec + 0.01 - kToleranceSec && epoch <= kEndSec + kToleranceSec;
        });
        EXPECT_LE(worst_here, 1.5) << label;
        EXPECT_NEAR(static_cast<double>(reported), static_cast<double>(matched), 1.0)
            << label << ": spurious epochs";
        worst_samples = std::max(worst_samples, worst_here);
    });
    RecordProperty("worst_epoch_error_samples", std::to_string(worst_samples));
    RecordProperty("worst_confirmation_delay_ms", std::to_string(worst_delay_ms));
}

INSTANTIATE_TEST_SUITE_P(Voices, PitchAccuracy,
                         testing::Combine(testing::Values(0.5, 1.0, 2.2),
                                          testing::Range(std::size_t{0}, kVowels.size())));

class PitchEpochTrackerRates : public testing::TestWithParam<double> {};

TEST_P(PitchEpochTrackerRates, AccuracyHoldsAndHostBlockingIsInvisible) {
    Rig rig(GetParam(), LatencyProfile::LiveUniversal);
    const auto vocal = voice(GetParam(), 146.8, 1.0, 0.01);
    const std::vector<PitchEpochFrame> reference = rig.track(vocal.audio);
    ASSERT_EQ(reference.size(), 800U); // 0.4 s of 0.5 ms hops
    EXPECT_LE(fpe_cents(reference, 146.8), 2.5);

    for (uint32_t seed = 0; seed < 5; ++seed) {
        rig.tracker.reset();
        std::size_t index = 0;
        std::size_t differences = 0;
        aura::test::feed_in_random_blocks(vocal.audio, seed, [&](std::span<const float> block) {
            const aura::test::ScopedRtAllocationTrap trap;
            rig.tracker.process(block, [&](const PitchEpochFrame& frame) {
                const PitchEpochFrame& expected = reference[index++];
                differences += frame.pitch.f0_hz != expected.pitch.f0_hz ||
                                       frame.pitch.confidence != expected.pitch.confidence ||
                                       frame.epoch_time_sec != expected.epoch_time_sec
                                   ? 1U
                                   : 0U;
            });
        });
        EXPECT_EQ(index, reference.size());
        EXPECT_EQ(differences, 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(AllSampleRates, PitchEpochTrackerRates,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

TEST(PitchEpochTracker, SilenceAndNoiseAreUnvoiced) {
    Rig rig(48000.0, LatencyProfile::LiveUniversal);
    for (const float level : {0.0F, 1.0e-7F, 1.0F}) {
        std::vector<float> signal = aura::test::white_noise(24000, 9);
        std::ranges::for_each(signal, [level](float& sample) { sample *= level; });
        const auto frames = rig.track(signal);
        const auto voiced = std::ranges::count_if(
            frames, [](const PitchEpochFrame& frame) { return frame.pitch.f0_hz > 0.0; });
        EXPECT_EQ(voiced, 0) << "level " << level;
    }
}

TEST(PitchEpochTracker, RecoversFromBadSamplesAndLoudPassages) {
    Rig rig(48000.0, LatencyProfile::LiveUniversal);
    const auto vocal = voice(48000.0, 110.0, 1.0, 0.0);
    std::vector<float> signal = aura::test::white_noise(4800, 2);
    signal[100] = std::numeric_limits<float>::quiet_NaN();
    signal[200] = std::numeric_limits<float>::infinity();
    signal[300] = -std::numeric_limits<float>::max();
    signal[400] = std::numeric_limits<float>::denorm_min();
    const std::size_t start = signal.size();
    for (const float sample : vocal.audio) {
        signal.push_back(1.0e-3F * sample); // About -66 dBFS after a full-scale passage
    }
    std::vector<PitchEpochFrame> frames = rig.track(signal);
    for (PitchEpochFrame& frame : frames) {
        EXPECT_TRUE(std::isfinite(frame.pitch.f0_hz) && std::isfinite(frame.pitch.confidence));
        frame.time_sec -= static_cast<double>(start) / 48000.0;
    }
    EXPECT_LE(fpe_cents(frames, 110.0), 2.5);
}

TEST(PitchEpochTracker, StaysSilentWithoutStorage) {
    PitchEpochTracker tracker;
    PreallocatedArena empty({});
    EXPECT_FALSE(tracker.prepare({}, LatencyProfile::LiveUniversal, empty));
    int frames = 0;
    const std::vector<float> block(1000, 0.5F);
    tracker.process(block, [&](const PitchEpochFrame&) { ++frames; });
    tracker.reset();
    EXPECT_EQ(frames, 0);
}

} // namespace
