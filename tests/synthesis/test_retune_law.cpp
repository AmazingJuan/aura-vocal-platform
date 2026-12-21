#include "aura/synthesis/retune_law.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

namespace {

using aura::core::PhonationState;
using aura::synthesis::CharacterMode;
using aura::synthesis::RetuneLaw;
using aura::synthesis::RetuneParameters;
using aura::synthesis::SungPitch;

constexpr double kHopSec = 0.0005;

SungPitch sing(double carrier, double vibrato = 0.0, double velocity = 0.0) {
    return {{carrier, velocity, vibrato, 5.5}, PhonationState::ModalVoice, true};
}

RetuneParameters plain(float speed_ms) {
    RetuneParameters parameters;
    parameters.retune_speed_ms = speed_ms;
    parameters.transition_scoop_pct = 0.0F;
    parameters.humanize_pct = 0.0F;
    return parameters;
}

RetuneLaw make_law() {
    RetuneLaw law;
    law.prepare(kHopSec);
    return law;
}

// Correction reached after `seconds` on a note 40 cents flat.
double after(const RetuneParameters& parameters, double seconds, double velocity = 0.0) {
    RetuneLaw law = make_law();
    double shift = 0.0;
    for (int hop = 0; hop < std::lround(seconds / kHopSec); ++hop) {
        shift = law.update(sing(-40.0, 0.0, velocity), parameters);
    }
    return shift;
}

TEST(RetuneLaw, ZeroTimeSnapsWithinOneHop) {
    EXPECT_NEAR(after(plain(0.0F), kHopSec), 40.0, 1.0e-9);
}

TEST(RetuneLaw, RetuneSpeedIsTheTimeConstant) {
    for (const float ms : {2.0F, 15.0F, 100.0F, 400.0F}) {
        EXPECT_NEAR(after(plain(ms), 1.0e-3 * static_cast<double>(ms)),
                    40.0 * (1.0 - std::exp(-1.0)), 0.1)
            << ms;
    }
}

TEST(RetuneLaw, VibratoDepthScalesOnlyTheVibrato) {
    for (const float depth : {0.0F, 50.0F, 100.0F, 200.0F}) {
        RetuneParameters parameters = plain(0.0F);
        parameters.vibrato_depth_pct = depth;
        RetuneLaw law = make_law();
        for (int hop = 0; hop < 400; ++hop) {
            const double vibrato = 60.0 * std::sin(2.0 * std::numbers::pi * 5.5 * hop * kHopSec);
            const double heard = -30.0 + vibrato + law.update(sing(-30.0, vibrato), parameters);
            EXPECT_NEAR(heard, static_cast<double>(depth) / 100.0 * vibrato, 1.0e-9);
        }
    }
}

TEST(RetuneLaw, NothingToCorrectIsExactlyZero) {
    RetuneParameters parameters;
    parameters.scale.active_degrees_mask = 0;
    RetuneLaw law = make_law();
    for (int hop = 0; hop < 2000; ++hop) {
        EXPECT_EQ(law.update(sing(0.37 * hop, 50.0 * std::sin(hop), 700.0), parameters), 0.0);
    }
}

TEST(RetuneLaw, ScoopSlowsGlidesButNotZeroTime) {
    RetuneParameters parameters = plain(15.0F);
    const double without = after(parameters, 0.03, 1000.0);
    parameters.transition_scoop_pct = 100.0F;
    EXPECT_LT(after(parameters, 0.03, 1000.0), 0.2 * without);
    EXPECT_NEAR(after(parameters, 0.03, 0.0), without, 1.0e-9);
    parameters.retune_speed_ms = 0.0F;
    EXPECT_NEAR(after(parameters, kHopSec, 1000.0), 40.0, 1.0e-9);
}

TEST(RetuneLaw, HumanizeLetsSustainedNotesBreathe) {
    // Slow drift of 3 Hz around the note after a long hold
    const auto remaining = [](float humanize) {
        RetuneParameters parameters = plain(15.0F);
        parameters.humanize_pct = humanize;
        RetuneLaw law = make_law();
        double worst = 0.0;
        for (int hop = 0; hop < 4000; ++hop) {
            const double drift = 20.0 * std::sin(2.0 * std::numbers::pi * 3.0 * hop * kHopSec);
            const double heard = drift + law.update(sing(drift), parameters);
            worst = hop > 2000 ? std::max(worst, std::abs(heard)) : worst;
        }
        return worst;
    };
    EXPECT_LT(remaining(0.0F), 6.0);
    EXPECT_GT(remaining(100.0F), 15.0);
}

struct Motion {
    int note_changes = 0;
    double fastest = 0.0; // Largest change of the shift within 20 ms, in cents
};

// Sings the carrier that `pitch(time)` describes, for one second.
template <typename Pitch> Motion move(const RetuneParameters& parameters, Pitch&& pitch) {
    constexpr int kSpan = 40;
    RetuneLaw law = make_law();
    Motion motion;
    std::vector<double> shifts;
    for (int hop = 0; hop < 2000; ++hop) {
        const double before = law.target_cents();
        shifts.push_back(law.update(sing(pitch(hop * kHopSec)), parameters));
        motion.note_changes += hop > 0 && std::abs(law.target_cents() - before) > 1.0 ? 1 : 0;
        if (hop > 300) { // The onset is settled
            motion.fastest = std::max(motion.fastest,
                                      std::abs(shifts.back() - shifts[shifts.size() - 1 - kSpan]));
        }
    }
    return motion;
}

// From a real take in C minor: rising from Eb4 to F4, the voice lingers near E4, which the scale
// does not hold, and wavers there by 20 cents.
double hesitant_rise(double time) {
    const double waver = 20.0 * std::sin(2.0 * std::numbers::pi * 5.0 * time);
    const double rise = std::clamp((time - 0.3) / 0.1, 0.0, 1.0) * 100.0 +
                        std::clamp((time - 0.7) / 0.1, 0.0, 1.0) * 100.0;
    return -600.0 + rise + (time > 0.4 && time < 0.7 ? waver : 0.0);
}

TEST(RetuneLaw, AHesitantRiseChangesTheNoteOnce) {
    for (const CharacterMode character :
         {CharacterMode::OrganicSourceFilter, CharacterMode::HybridModernPop}) {
        RetuneParameters parameters;
        parameters.scale.active_degrees_mask = 0x5AD;
        parameters.character = character;
        const Motion motion = move(parameters, hesitant_rise);
        EXPECT_EQ(motion.note_changes, 1);
        EXPECT_LT(motion.fastest, 80.0);
    }
}

TEST(RetuneLaw, NotesGlideUnlessSnapping) {
    const auto rise = [](double time) {
        return -600.0 + 200.0 * std::clamp((time - 0.4) / 0.08, 0.0, 1.0);
    };
    RetuneParameters parameters;
    parameters.scale.active_degrees_mask = 0x5AD;
    parameters.character = CharacterMode::HybridModernPop;
    EXPECT_LT(move(parameters, rise).fastest, 80.0);
    parameters.retune_speed_ms = 0.0F;
    EXPECT_GT(move(parameters, rise).fastest, 100.0);
}

TEST(RetuneLaw, AMisreadOctaveDoesNotMoveTheShift) {
    RetuneParameters parameters = plain(5.0F);
    RetuneLaw law = make_law();
    double settled = 0.0;
    for (int hop = 0; hop < 400; ++hop) {
        settled = law.update(sing(-30.0), parameters);
    }
    for (int hop = 0; hop < 12; ++hop) { // 6 ms
        EXPECT_EQ(law.update(sing(1170.0), parameters), settled);
    }
    EXPECT_NEAR(law.update(sing(-30.0), parameters), settled, 1.0e-6);
}

TEST(RetuneLaw, MidiTargetReplacesTheScale) {
    RetuneParameters parameters = plain(0.0F);
    parameters.midi_target_override = true;
    parameters.midi_target_cents = 700.0F;
    RetuneLaw law = make_law();
    EXPECT_NEAR(law.update(sing(120.0), parameters), 580.0, 1.0e-9);
    parameters.midi_target_cents = 9000.0F;
    EXPECT_EQ(law.update(sing(0.0), parameters), 1200.0); // Never beyond an octave
}

TEST(RetuneLaw, FryIsLeftAloneUnlessSnapping) {
    RetuneParameters parameters = plain(0.0F);
    SungPitch fry = sing(-40.0);
    fry.phonation = PhonationState::VocalFryM0;
    RetuneLaw law = make_law();
    EXPECT_EQ(law.update(fry, parameters), 0.0);
    parameters.character = CharacterMode::ClassicGlottalSnap;
    EXPECT_NEAR(law.update(fry, parameters), 40.0, 1.0e-9);
    parameters.character = CharacterMode::OrganicSourceFilter;
    parameters.protect_vocal_fry = false;
    EXPECT_NEAR(law.update(fry, parameters), 40.0, 1.0e-9);
}

TEST(RetuneLaw, ModernPopIsNeverSlow) {
    RetuneParameters parameters = plain(400.0F);
    parameters.character = CharacterMode::HybridModernPop;
    EXPECT_GT(after(parameters, 0.02), 38.0);
}

TEST(RetuneLaw, APauseStartsANewNote) {
    RetuneLaw law = make_law();
    const RetuneParameters parameters = plain(100.0F);
    for (int hop = 0; hop < 2000; ++hop) {
        (void)law.update(sing(-40.0), parameters);
    }
    (void)law.update({}, parameters); // A consonant of one hop changes nothing
    EXPECT_GT(law.update(sing(-40.0), parameters), 39.0);
    for (int hop = 0; hop < 60; ++hop) {
        (void)law.update({}, parameters);
    }
    EXPECT_LT(law.update(sing(-40.0), parameters), 1.0);
}

TEST(RetuneLaw, SurvivesInvalidParameters) {
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    RetuneParameters parameters = plain(kNan);
    parameters.transition_scoop_pct = kNan;
    parameters.humanize_pct = kNan;
    parameters.vibrato_depth_pct = kNan;
    parameters.midi_target_override = true;
    parameters.midi_target_cents = kNan;
    RetuneLaw law = make_law();
    EXPECT_TRUE(std::isfinite(law.update(sing(-40.0, 10.0), parameters)));
}

} // namespace
