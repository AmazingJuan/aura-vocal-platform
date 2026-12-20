#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/vocal_tract_model.hpp"
#include "support/harmonic_vowel.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace {

using aura::synthesis::VocalTractModel;

constexpr double kF0Hz = 110.0;

struct Rig {
    explicit Rig(double rate_hz) : sample_rate_hz(rate_hz) {
        const double max_period = rate_hz / 63.0;
        storage =
            aura::core::ArenaStorage(VocalTractModel::required_arena_bytes(rate_hz, max_period));
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(model.prepare(rate_hz, max_period, arena));
        EXPECT_GT(arena.bytes_used() + aura::core::kCacheLineBytes, arena.capacity_bytes());
    }
    // Analyses the same stretch of audio until the smoothing has settled.
    const VocalTractModel::Frame& settle(const std::vector<float>& newest_first, double period) {
        const aura::test::ScopedRtAllocationTrap trap;
        const auto end = static_cast<int64_t>(0.4 * sample_rate_hz);
        for (int64_t time = 0; time < end; ++time) {
            model.advance(time, newest_first.data(), {10.0, period});
        }
        return model.frame_at(end - 1);
    }
    // Strongest frequency of 1 / A within a range.
    double peak_hz(std::span<const double> a, double low, double high) const {
        double best_hz = low;
        double best = 1.0e300;
        for (double hz = low; hz <= high; hz += 5.0) {
            std::complex<double> sum(1.0);
            for (std::size_t k = 0; k < a.size(); ++k) {
                sum += a[k] * std::polar(1.0, -2.0 * std::numbers::pi * hz / sample_rate_hz *
                                                  static_cast<double>(k + 1));
            }
            if (std::norm(sum) < best) {
                best = std::norm(sum);
                best_hz = hz;
            }
        }
        return best_hz;
    }
    double sample_rate_hz;
    VocalTractModel model;
    aura::core::ArenaStorage storage{0};
};

std::vector<float> reversed_vowel(double rate_hz) {
    auto audio = aura::test::harmonic_vowel(rate_hz, kF0Hz, aura::test::kTestVowels[0], 0.1);
    std::ranges::reverse(audio);
    return audio;
}

class VocalTractModelAtRate : public testing::TestWithParam<double> {};

TEST_P(VocalTractModelAtRate, FormantRatioMovesTheFirstFormant) {
    Rig rig(GetParam());
    const auto audio = reversed_vowel(GetParam());
    const double neutral_hz =
        rig.peak_hz(rig.settle(audio, GetParam() / kF0Hz).inverse, 400.0, 1000.0);
    EXPECT_NEAR(neutral_hz, 700.0, 80.0);
    for (const double ratio : {0.5, 0.8, 1.25, 2.0}) {
        rig.model.set_formant_ratio(ratio);
        const auto& frame = rig.settle(audio, GetParam() / kF0Hz);
        EXPECT_EQ(rig.peak_hz(frame.inverse, 400.0, 1000.0), neutral_hz);
        EXPECT_NEAR(rig.peak_hz(std::span(frame.forward).first(frame.forward_order), 400.0 * ratio,
                                1000.0 * ratio) /
                        neutral_hz,
                    ratio, 0.05 * ratio);
        EXPECT_GT(frame.forward_gain, 0.0);
    }
    rig.model.set_formant_ratio(1.0);
    const auto& frame = rig.settle(audio, GetParam() / kF0Hz);
    EXPECT_FALSE(rig.model.is_warping());
    EXPECT_TRUE(std::equal(frame.inverse.begin(), frame.inverse.end(), frame.forward.begin()));
    EXPECT_EQ(frame.forward_order, rig.model.order());
    EXPECT_EQ(frame.forward_gain, 1.0);
}

// The impulse response of 1 / A must die out for noise, silence and a pure tone alike.
TEST_P(VocalTractModelAtRate, SynthesisFilterIsStable) {
    const auto noise = aura::test::white_noise(20000, 5);
    std::vector<float> tone(20000);
    for (std::size_t n = 0; n < tone.size(); ++n) {
        tone[n] = static_cast<float>(std::sin(0.02 * static_cast<double>(n)));
    }
    for (const auto& audio : {noise, tone, std::vector<float>(20000, 0.0F)}) {
        for (const double ratio : {1.0, 0.36, 2.8}) {
            Rig rig(GetParam());
            rig.model.set_formant_ratio(ratio);
            const auto frame = rig.settle(audio, 0.0);
            std::vector<double> response(static_cast<std::size_t>(GetParam()));
            for (std::size_t n = 0; n < response.size(); ++n) {
                response[n] = n == 0 ? 1.0 : 0.0;
                for (std::size_t k = 0; k < std::min(n, frame.forward_order); ++k) {
                    response[n] -= frame.forward[k] * response[n - 1 - k];
                }
                ASSERT_LT(std::abs(response[n]), 1.0e4);
            }
            EXPECT_LT(std::abs(response.back()), 1.0e-3);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Rates, VocalTractModelAtRate, testing::Values(44100.0, 48000.0, 192000.0));

} // namespace
