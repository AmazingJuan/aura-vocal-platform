#include "aura/analysis/vibrato_ekf.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <random>

namespace {

using aura::analysis::VibratoEkf;
using aura::analysis::VibratoState;

constexpr double kHopSec = 0.0005;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

struct Sinusoid {
    double amplitude;
    double phase_deg;
};

// Accumulates a sine at one frequency over whole periods.
class Correlator {
  public:
    explicit Correlator(double rate_hz) : rate_hz_(rate_hz) {}
    void add(double time_sec, double value) {
        sine_ += value * std::sin(kTwoPi * rate_hz_ * time_sec);
        cosine_ += value * std::cos(kTwoPi * rate_hz_ * time_sec);
        ++count_;
    }
    [[nodiscard]] Sinusoid result() const {
        return {2.0 * std::hypot(sine_, cosine_) / count_,
                std::atan2(cosine_, sine_) * 360.0 / kTwoPi};
    }

  private:
    double rate_hz_;
    double sine_ = 0.0;
    double cosine_ = 0.0;
    int count_ = 0;
};

// The correction law of docs/03 section 1.2.C: snap the carrier in 2 ms, keep the vibrato.
TEST(VibratoEkf, FastRetuneKeepsVibratoDepthAndPhase) {
    const aura::test::ScopedRtAllocationTrap trap;
    for (const double rate_hz : {4.5, 5.5, 8.0}) {
        for (const double glide : {0.0, 100.0}) {
            VibratoEkf filter;
            filter.prepare(kHopSec);
            Correlator vibrato(rate_hz);
            const double retune = 1.0 - std::exp(-kHopSec / 0.002);
            double correction = 0.0;
            const double end_sec = 1.0 + 9.0 / rate_hz;
            for (int k = 0; k * kHopSec < end_sec; ++k) {
                const double time = k * kHopSec;
                const double wave = 50.0 * std::sin(kTwoPi * rate_hz * time);
                const VibratoState state = filter.update(20.0 + glide * time + wave, 1.0, 0.0);
                // Pull the carrier onto the note line `glide * time`; everything else stays.
                correction += retune * (glide * time - state.carrier_cents - correction);
                const double output = state.carrier_cents + correction + state.vibrato_cents;
                if (time >= 1.0) {
                    vibrato.add(time, output - glide * time);
                }
            }
            EXPECT_GE(vibrato.result().amplitude, 47.5) << rate_hz << " Hz, glide " << glide;
            EXPECT_LE(vibrato.result().amplitude, 52.5) << rate_hz << " Hz, glide " << glide;
            EXPECT_LE(std::abs(vibrato.result().phase_deg), 2.0) << rate_hz << " Hz";
        }
    }
}

TEST(VibratoEkf, ExtrapolationCancelsTheMeasurementDelay) {
    constexpr double kDelaySec = 0.015;
    VibratoEkf filter;
    filter.prepare(kHopSec);
    Correlator vibrato(5.5);
    for (int k = 0; k * kHopSec < 1.0 + 10.0 / 5.5; ++k) {
        const double time = k * kHopSec;
        const double late = 50.0 * std::sin(kTwoPi * 5.5 * (time - kDelaySec));
        const VibratoState state = filter.update(late, 1.0, kDelaySec);
        if (time >= 1.0) {
            vibrato.add(time, state.vibrato_cents);
        }
    }
    EXPECT_NEAR(vibrato.result().amplitude, 50.0, 1.0);
    EXPECT_LE(std::abs(vibrato.result().phase_deg), 2.0);
}

TEST(VibratoEkf, NoteChangesGoToTheCarrier) {
    for (const double ramp_sec : {kHopSec, 0.015}) {
        for (const double jump : {200.0, -700.0, 1200.0}) {
            VibratoEkf filter;
            filter.prepare(kHopSec);
            std::mt19937 rng(3);
            double worst_vibrato = 0.0;
            double worst_carrier = 0.0;
            for (int k = 0; k < 6000; ++k) {
                const double time = k * kHopSec;
                const double note = jump * std::clamp((time - 2.0) / ramp_sec, 0.0, 1.0);
                const double noise = static_cast<double>(rng()) * 0x1.0p-31 - 1.0;
                const VibratoState state = filter.update(note + 2.0 * noise, 1.0, 0.0);
                if (time >= 2.0) {
                    worst_vibrato = std::max(worst_vibrato, std::abs(state.vibrato_cents));
                }
                if (time >= 2.0 + ramp_sec + 0.005) {
                    worst_carrier = std::max(worst_carrier, std::abs(state.carrier_cents - note));
                }
            }
            EXPECT_LE(worst_vibrato, 15.0) << jump << " cents in " << ramp_sec << " s";
            EXPECT_LE(worst_carrier, 15.0) << jump << " cents in " << ramp_sec << " s";
        }
    }
}

TEST(VibratoEkf, StaysBoundedOnWildInput) {
    VibratoEkf filter;
    filter.prepare(kHopSec);
    std::mt19937 rng(11);
    for (int k = 0; k < 200000; ++k) {
        const double pitch = static_cast<double>(rng()) * 0x1.0p-31 * 4800.0 - 4800.0;
        const VibratoState state = filter.update(pitch, static_cast<double>(k % 2), 0.02);
        ASSERT_TRUE(std::isfinite(state.carrier_cents) && std::isfinite(state.vibrato_cents));
        ASSERT_GE(state.vibrato_rate_hz, VibratoEkf::kMinRateHz - 1.0e-9);
        ASSERT_LE(state.vibrato_rate_hz, VibratoEkf::kMaxRateHz + 1.0e-9);
    }
}

} // namespace
