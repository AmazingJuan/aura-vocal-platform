#include "aura/analysis/latency_profile.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/low_band_filter.hpp"
#include "support/host_blocks.hpp"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

namespace {

using aura::synthesis::LowBandFilter;

class LowBandFilterAtRate : public testing::TestWithParam<double> {};

TEST_P(LowBandFilterAtRate, HighHalfRejectsTheCleanBandAndLowHalfRejectsTheAir) {
    const double rate_hz = GetParam();
    aura::core::ArenaStorage storage(LowBandFilter::required_arena_bytes(rate_hz));
    aura::core::PreallocatedArena arena(storage.bytes());
    LowBandFilter filter;
    ASSERT_TRUE(filter.prepare(rate_hz, arena));
    EXPECT_GT(arena.bytes_used() + aura::core::kCacheLineBytes, arena.capacity_bytes());

    const std::size_t delay = LowBandFilter::delay_samples(rate_hz);
    std::vector<float> history(2 * delay + 1, 0.0F);
    std::vector<double> taps;
    for (float& sample : history) {
        sample = 1.0F;
        taps.push_back(static_cast<double>(filter.process(history.data())));
        sample = 0.0F;
    }
    for (std::size_t k = 0; k < taps.size(); ++k) {
        ASSERT_EQ(taps[k], taps[taps.size() - 1 - k]); // Linear phase, so the halves add up
    }
    const auto low_gain = [&](double hz) {
        double sum = 0.0;
        for (std::size_t k = 0; k < taps.size(); ++k) {
            sum += taps[k] * std::cos(2.0 * std::numbers::pi * hz / rate_hz *
                                      (static_cast<double>(k) - static_cast<double>(delay)));
        }
        return sum;
    };
    for (double hz = 0.0; hz <= LowBandFilter::kCleanEdgeHz; hz += 50.0) {
        ASSERT_LT(std::abs(1.0 - low_gain(hz)), 1.0e-4) << hz; // -80 dB
    }
    for (double hz = 12500.0; hz < 0.5 * rate_hz; hz += 50.0) {
        ASSERT_LT(std::abs(low_gain(hz)), 1.0e-4) << hz;
    }
}

TEST_P(LowBandFilterAtRate, LeavesRoomWithinTheShortestLatency) {
    const double latency_ms =
        aura::analysis::algorithmic_latency_ms(aura::analysis::LatencyProfile::LiveHighMid);
    const double left_ms =
        latency_ms -
        1000.0 * static_cast<double>(LowBandFilter::delay_samples(GetParam())) / GetParam();
    EXPECT_GT(left_ms, 1.0);
}

INSTANTIATE_TEST_SUITE_P(AllRates, LowBandFilterAtRate,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

} // namespace
