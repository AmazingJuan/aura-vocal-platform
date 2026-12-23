#include "aura/synthesis/scale_quantizer.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <utility>

namespace {

using aura::synthesis::kScalePresets;
using aura::synthesis::ScaleMask;
using aura::synthesis::ScaleQuantizer;

double nearest(const ScaleMask& scale, double cents) {
    ScaleQuantizer quantizer;
    return quantizer.quantize(scale, cents);
}

constexpr double kHopSec = 0.0005;

// The note after `seconds` at one pitch.
double after(ScaleQuantizer& quantizer, const ScaleMask& scale, double cents, double seconds) {
    double note = 0.0;
    for (int hop = 0; hop < std::lround(seconds / kHopSec); ++hop) {
        note = quantizer.quantize(scale, cents);
    }
    return note;
}

TEST(ScaleQuantizer, ChromaticRoundsToSemitones) {
    for (double cents = -4800.25; cents <= 4800.0; cents += 7.0) { // Never exactly between two
        EXPECT_NEAR(nearest({}, cents), 100.0 * std::round(cents / 100.0), 1.0e-9) << cents;
    }
}

TEST(ScaleQuantizer, PresetsHoldTheirNotes) {
    const auto notes = [](std::size_t preset) {
        const ScaleMask scale{kScalePresets[preset].active_degrees_mask};
        std::string text;
        for (int k = 0; k < 12; ++k) { // C4 is 900 cents below A4
            const double cents = -900.0 + 100.0 * k;
            text += std::abs(nearest(scale, cents) - cents) < 1.0e-9 ? 'x' : '.';
        }
        return text;
    };
    EXPECT_EQ(notes(0), "xxxxxxxxxxxx");
    EXPECT_EQ(notes(1), "x.x.xx.x.x.x"); // Major
    EXPECT_EQ(notes(2), "x.xx.x.xx.x."); // Minor
    EXPECT_EQ(notes(3), "x.xx.x.xx..x"); // Harmonic minor
    EXPECT_EQ(notes(4), "x.xx.x.x.x.x"); // Melodic minor
    EXPECT_EQ(notes(5), "x.xx.x.x.xx."); // Dorian
    EXPECT_EQ(notes(6), "x.x.xx.x.xx."); // Mixolydian
    EXPECT_EQ(notes(7), "x.x.x..x.x.."); // Major pentatonic
    EXPECT_EQ(notes(8), "x..x.x.x..x."); // Minor pentatonic
    EXPECT_EQ(notes(9), "x..x.xxx..x."); // Blues
}

TEST(ScaleQuantizer, FollowsKeyConcertPitchAndMicrotones) {
    ScaleMask scale{0x1};
    scale.root_key = 2; // Only D: 700 cents below A4
    EXPECT_NEAR(nearest(scale, 0.0), 500.0, 1.0e-9);
    scale.concert_a4_hz = 442.0F;
    EXPECT_NEAR(nearest(scale, 0.0), 500.0 + 1200.0 * std::log2(442.0 / 440.0), 1.0e-9);
    ScaleMask quarter_tones{(1ULL << 24U) - 1, 24, 9};
    EXPECT_NEAR(nearest(quarter_tones, 60.0), 50.0, 1.0e-9);
    quarter_tones.degree_cent_offsets[1] = -7.0F;
    EXPECT_NEAR(nearest(quarter_tones, 40.0), 43.0, 1.0e-6);
}

TEST(ScaleQuantizer, HoldsTheNoteNearTheBoundary) {
    const ScaleMask chromatic;
    const ScaleMask whole_tones{0x555, 12, 9}; // On A, like the pitch scale
    for (const auto& [scale, interval] : {std::pair{chromatic, 100.0}, {whole_tones, 200.0}}) {
        ScaleQuantizer quantizer;
        EXPECT_NEAR(after(quantizer, scale, 0.0, 0.1), 0.0, 1.0e-9);
        EXPECT_NEAR(after(quantizer, scale, 0.63 * interval, 1.0), 0.0, 1.0e-9);
        EXPECT_FALSE(quantizer.is_undecided());
        EXPECT_NEAR(after(quantizer, scale, 0.67 * interval, 0.01), 0.0, 1.0e-9);
        EXPECT_TRUE(quantizer.is_undecided());
        EXPECT_NEAR(after(quantizer, scale, 0.67 * interval, 0.03), interval, 1.0e-9);
        EXPECT_NEAR(after(quantizer, scale, 0.37 * interval, 1.0), interval, 1.0e-9);
    }
}

TEST(ScaleQuantizer, IgnoresMomentaryMisreadings) {
    for (const double misread : {-1200.0, 200.0, 702.0, 1200.0}) {
        ScaleQuantizer quantizer;
        EXPECT_NEAR(after(quantizer, {}, 3.0, 0.1), 0.0, 1.0e-9);
        for (int k = 0; k < 5; ++k) {
            EXPECT_NEAR(after(quantizer, {}, misread, 0.008), 0.0, 1.0e-9);
            EXPECT_NEAR(after(quantizer, {}, 3.0, 0.001), 0.0, 1.0e-9);
        }
        EXPECT_NEAR(after(quantizer, {}, misread, 0.012), 100.0 * std::round(misread / 100.0),
                    1.0e-9);
    }
}

TEST(ScaleQuantizer, DropsANoteThatLeftTheScaleAtOnce) {
    ScaleQuantizer quantizer;
    EXPECT_NEAR(quantizer.quantize({}, 102.0), 100.0, 1.0e-9);
    EXPECT_NEAR(quantizer.quantize({0x200}, 70.0), 0.0, 1.0e-9);
}

TEST(ScaleQuantizer, SurvivesSenselessScales) {
    EXPECT_EQ(nearest({0}, 33.0), 33.0);
    ScaleMask broken{~0ULL, 0, 255, std::numeric_limits<float>::quiet_NaN()};
    broken.degree_cent_offsets.fill(std::numeric_limits<float>::infinity());
    EXPECT_TRUE(std::isfinite(nearest(broken, 33.0)));
    broken.degrees_per_octave = 255;
    EXPECT_TRUE(std::isfinite(nearest(broken, 33.0)));
}

} // namespace
