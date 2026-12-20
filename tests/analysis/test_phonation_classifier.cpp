#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/core/arena_storage.hpp"
#include "lf_vocal_synth.hpp"
#include "support/host_blocks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using aura::analysis::LatencyProfile;
using aura::analysis::PitchEpochFrame;
using aura::analysis::PitchEpochTracker;
using aura::core::PhonationState;
using aura::research::LfVocalSpec;

constexpr double kRateHz = 96000.0;
constexpr std::array kProfiles{LatencyProfile::LiveHighMid, LatencyProfile::LiveUniversal,
                               LatencyProfile::LiveDeepBass};
constexpr std::array<std::array<double, 4>, 3> kVowelsHz{{{700.0, 1220.0, 2600.0, 3500.0},
                                                          {290.0, 2250.0, 3000.0, 3600.0},
                                                          {320.0, 800.0, 2400.0, 3400.0}}};

std::vector<PitchEpochFrame> track(std::span<const float> audio, LatencyProfile profile) {
    aura::core::StreamSpec spec;
    spec.sample_rate_hz = kRateHz;
    PitchEpochTracker tracker;
    aura::core::ArenaStorage storage(tracker.required_arena_bytes(spec, profile));
    aura::core::PreallocatedArena arena(storage.bytes());
    EXPECT_TRUE(tracker.prepare(spec, profile, arena));
    // Reserved up front: the callback runs inside the real-time context that RTSan checks.
    std::vector<PitchEpochFrame> frames;
    frames.reserve(audio.size() / 48 + 2);
    tracker.process(audio, [&](const PitchEpochFrame& frame) { frames.push_back(frame); });
    return frames;
}

std::vector<float> render(const LfVocalSpec& spec) {
    const auto vocal = aura::research::synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.has_value() ? vocal->audio : std::vector<float>{};
}

double share(const std::vector<PitchEpochFrame>& frames, PhonationState state, double from_sec,
             double to_sec) {
    double matching = 0.0;
    double total = 0.0;
    for (const PitchEpochFrame& frame : frames) {
        if (frame.time_sec >= from_sec && frame.time_sec < to_sec) {
            matching += frame.phonation.state == state ? 1.0 : 0.0;
            total += 1.0;
        }
    }
    return total > 0.0 ? matching / total : 0.0;
}

class PhonationVoices : public testing::TestWithParam<double> {}; // Rd

// Counted from the very first voiced frame, since creaky onsets are the case that matters.
TEST_P(PhonationVoices, FryRarelyDropsAnOctave) {
    double dropped = 0.0;
    double voiced = 0.0;
    double worst = 0.0;
    for (const auto& formants : kVowelsHz) {
        for (const double f0_hz : {70.0, 90.0, 105.0, 120.0, 150.0, 180.0}) {
            for (const auto& [doubling, alternation] :
                 {std::pair{0.05, 0.1}, {0.1, 0.3}, {0.2, 0.3}, {0.3, 0.5}}) {
                LfVocalSpec spec;
                spec.duration_sec = 0.6;
                spec.f0_hz = f0_hz;
                spec.rd = GetParam();
                spec.period_doubling = doubling;
                spec.amplitude_alternation = alternation;
                spec.formant_start_hz = formants;
                spec.formant_end_hz = formants;
                const std::vector<float> audio = render(spec);
                for (const LatencyProfile profile : kProfiles) {
                    double dropped_here = 0.0;
                    double voiced_here = 0.0;
                    for (const PitchEpochFrame& frame : track(audio, profile)) {
                        if (frame.pitch.f0_hz > 0.0) {
                            const double cents = 1200.0 * std::log2(frame.pitch.f0_hz / f0_hz);
                            dropped_here += std::abs(cents + 1200.0) < 100.0 ? 1.0 : 0.0;
                            voiced_here += 1.0;
                        }
                    }
                    dropped += dropped_here;
                    voiced += voiced_here;
                    const double rate = voiced_here > 0.0 ? dropped_here / voiced_here : 0.0;
                    if (rate > worst) {
                        worst = rate;
                        RecordProperty("worst_case", "F1 " + std::to_string(formants[0]) + " f0 " +
                                                         std::to_string(f0_hz) + " d " +
                                                         std::to_string(doubling) + " floor " +
                                                         std::to_string(min_f0_hz(profile)));
                    }
                }
            }
        }
    }
    ASSERT_GT(voiced, 0.0);
    RecordProperty("octave_drop_pct", std::to_string(100.0 * dropped / voiced));
    RecordProperty("worst_case_octave_drop_pct", std::to_string(100.0 * worst));
    EXPECT_LE(dropped / voiced, 0.02);
}

TEST_P(PhonationVoices, RegularVoiceIsModal) {
    double worst = 1.0;
    for (const auto& formants : kVowelsHz) {
        for (const double f0_hz : {45.0, 52.0, 60.0, 75.0, 90.0, 108.0, 150.0, 300.0}) {
            for (const double aspiration : {0.0, 0.01}) {
                LfVocalSpec spec;
                spec.duration_sec = 0.8;
                spec.f0_hz = f0_hz;
                spec.rd = GetParam();
                spec.aspiration_level = aspiration;
                spec.formant_start_hz = formants;
                spec.formant_end_hz = formants;
                const auto frames = track(render(spec), LatencyProfile::LiveDeepBass);
                const double modal = share(frames, PhonationState::ModalVoice, 0.15, 0.8);
                worst = std::min(worst, modal);
                EXPECT_GE(modal, 0.98)
                    << f0_hz << " Hz, F1 " << formants[0] << " Hz, aspiration " << aspiration;
            }
        }
    }
    RecordProperty("worst_modal_share_pct", std::to_string(100.0 * worst));
}

INSTANTIATE_TEST_SUITE_P(VoiceQualities, PhonationVoices, testing::Values(0.5, 1.0, 2.2));

TEST(PhonationClassifier, LabelsSilenceNoiseAndBursts) {
    std::vector<float> signal = aura::test::white_noise(96000, 4);
    for (std::size_t n = 0; n < signal.size(); ++n) {
        const double time = static_cast<double>(n) / kRateHz;
        const bool is_burst = time >= 0.3 && time < 0.305;
        signal[n] *= is_burst ? 0.5F : time < 0.6 ? 0.0F : 0.1F;
    }
    const auto frames = track(signal, LatencyProfile::LiveUniversal);
    EXPECT_EQ(share(frames, PhonationState::Silence, 0.0, 0.3), 1.0);
    EXPECT_GE(share(frames, PhonationState::Plosive, 0.301, 0.305), 0.99);
    EXPECT_GE(share(frames, PhonationState::Silence, 0.31, 0.6), 0.99);
    EXPECT_GE(share(frames, PhonationState::Unvoiced, 0.62, 1.0), 0.99);
}

// Audio in, vibrato out: the filter must also undo the delay of the pitch detector.
TEST(PitchEpochTracker, VibratoOfASungNoteIsTimely) {
    constexpr double kVibratoHz = 5.5;
    double worst_phase_deg = 0.0;
    double lowest_depth = 1.0;
    for (const double f0_hz : {110.0, 220.0, 440.0}) {
        LfVocalSpec spec;
        spec.duration_sec = 3.0;
        spec.f0_hz = f0_hz;
        spec.vibrato_rate_hz = kVibratoHz;
        spec.vibrato_depth_cents = 50.0;
        const std::vector<float> audio = render(spec);
        for (const LatencyProfile profile : kProfiles) {
            double sine = 0.0;
            double cosine = 0.0;
            double count = 0.0;
            for (const PitchEpochFrame& frame : track(audio, profile)) {
                if (frame.time_sec >= 1.0 && frame.time_sec < 1.0 + 10.0 / kVibratoHz) {
                    const double angle = 2.0 * std::numbers::pi * kVibratoHz * frame.time_sec;
                    sine += frame.vibrato.vibrato_cents * std::sin(angle);
                    cosine += frame.vibrato.vibrato_cents * std::cos(angle);
                    count += 1.0;
                }
            }
            const double depth = 2.0 * std::hypot(sine, cosine) / count / 50.0;
            const double phase_deg = std::atan2(cosine, sine) * 180.0 / std::numbers::pi;
            EXPECT_GE(depth, 0.95) << f0_hz << " Hz, floor " << min_f0_hz(profile);
            EXPECT_LE(std::abs(phase_deg), 5.0) << f0_hz << " Hz, floor " << min_f0_hz(profile);
            worst_phase_deg = std::max(worst_phase_deg, std::abs(phase_deg));
            lowest_depth = std::min(lowest_depth, depth);
        }
    }
    RecordProperty("worst_phase_deg", std::to_string(worst_phase_deg));
    RecordProperty("lowest_depth_pct", std::to_string(100.0 * lowest_depth));
}

} // namespace
