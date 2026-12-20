#include "aura/core/arena_storage.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace {

using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;
using aura::core::SidechainDecimator;

class SidechainDecimatorRates : public testing::TestWithParam<double> {
  protected:
    void SetUp() override {
        spec.sample_rate_hz = GetParam();
        storage = ArenaStorage(decimator.required_arena_bytes(spec));
        PreallocatedArena arena(storage.bytes());
        decimator.prepare(spec, arena);
        ASSERT_FALSE(arena.exhausted());
        ASSERT_EQ(arena.bytes_used(), arena.capacity_bytes());
        RecordProperty("arena_bytes", std::to_string(arena.bytes_used()));
    }

    std::vector<float> render(std::span<const float> input) {
        decimator.reset();
        std::vector<float> output(decimator.max_output_frames(input.size()));
        output.resize(decimator.process(input, output));
        return output;
    }

    [[nodiscard]] std::vector<float> sine(double frequency_hz) const {
        std::vector<float> signal(static_cast<std::size_t>(spec.sample_rate_hz / 10.0));
        for (std::size_t i = 0; i < signal.size(); ++i) {
            signal[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * frequency_hz *
                                                    static_cast<double>(i) / spec.sample_rate_hz));
        }
        return signal;
    }

    aura::core::StreamSpec spec;
    SidechainDecimator decimator;
    ArenaStorage storage{0};
};

constexpr std::size_t kSettledOutputs = 16; // Longer than the 0.68 ms impulse response

double rms_db(double energy, std::size_t count) {
    return 10.0 * std::log10(energy / static_cast<double>(count) + 1.0e-30);
}

TEST_P(SidechainDecimatorRates, PassbandIsFlatWithExactLinearPhaseDelay) {
    static_assert(SidechainDecimator::kGroupDelayMs < 0.35);
    double worst_error_db = -300.0;
    for (const double frequency_hz : {40.0, 110.0, 440.0, 1000.0, 2100.0, 3500.0, 5000.0, 5300.0}) {
        const std::vector<float> output = render(sine(frequency_hz));
        ASSERT_EQ(output.size(), 1600U);
        double error_energy = 0.0;
        for (std::size_t m = kSettledOutputs; m < output.size(); ++m) {
            const double time_sec = static_cast<double>(m) / SidechainDecimator::kOutputRateHz -
                                    1.0e-3 * SidechainDecimator::kGroupDelayMs;
            const double ideal = std::sin(2.0 * std::numbers::pi * frequency_hz * time_sec);
            const double error = static_cast<double>(output[m]) - ideal;
            error_energy += error * error;
        }
        // Relative to the sine's own power; bounds gain ripple and any delay error together.
        const double error_db = rms_db(2.0 * error_energy, output.size() - kSettledOutputs);
        worst_error_db = std::max(worst_error_db, error_db);
        EXPECT_LE(error_db, -55.0) << frequency_hz << " Hz";
    }
    RecordProperty("worst_passband_error_db", std::to_string(worst_error_db));
}

TEST_P(SidechainDecimatorRates, StopbandIsRejected) {
    double worst_db = -300.0;
    for (double frequency_hz = SidechainDecimator::kStopbandEdgeHz;
         frequency_hz < 0.5 * spec.sample_rate_hz; frequency_hz += 613.0) {
        const std::vector<float> output = render(sine(frequency_hz));
        double energy = 0.0;
        for (std::size_t m = kSettledOutputs; m < output.size(); ++m) {
            energy += static_cast<double>(output[m]) * static_cast<double>(output[m]);
        }
        const double level_db = rms_db(2.0 * energy, output.size() - kSettledOutputs);
        worst_db = std::max(worst_db, level_db);
        EXPECT_LE(level_db, -55.0) << frequency_hz << " Hz";
    }
    RecordProperty("worst_stopband_db", std::to_string(worst_db));
}

TEST_P(SidechainDecimatorRates, OutputIsBitIdenticalForAnyHostBlocking) {
    const std::vector<float> signal =
        aura::test::white_noise(static_cast<std::size_t>(spec.sample_rate_hz / 2.0), 5);
    const std::vector<float> reference = render(signal);
    ASSERT_EQ(reference.size(), 8000U);
    for (uint32_t seed = 0; seed < 50; ++seed) {
        decimator.reset();
        std::vector<float> output(reference.size() + 1);
        std::size_t written = 0;
        std::size_t bound_violations = 0;
        aura::test::feed_in_random_blocks(signal, seed, [&](std::span<const float> block) {
            const aura::test::ScopedRtAllocationTrap trap;
            const std::size_t count = decimator.process(block, std::span(output).subspan(written));
            bound_violations += count > decimator.max_output_frames(block.size()) ? 1 : 0;
            written += count;
        });
        output.resize(written);
        ASSERT_EQ(bound_violations, 0U);
        ASSERT_EQ(output, reference) << "seed " << seed;
    }
}

TEST_P(SidechainDecimatorRates, RecoversFromNonFiniteInputWithinTheImpulseResponse) {
    std::vector<float> signal(static_cast<std::size_t>(spec.sample_rate_hz / 100.0), 0.5F);
    signal[0] = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> output = render(signal);
    ASSERT_GT(output.size(), kSettledOutputs);
    EXPECT_TRUE(std::isnan(output[0]));
    for (std::size_t m = kSettledOutputs; m < output.size(); ++m) {
        ASSERT_NEAR(output[m], 0.5F, 1.0e-6F);
    }
}

INSTANTIATE_TEST_SUITE_P(AllSampleRates, SidechainDecimatorRates,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

TEST(SidechainDecimator, ProducesNothingWithoutStorage) {
    SidechainDecimator decimator;
    PreallocatedArena empty({});
    decimator.prepare({}, empty);
    const std::vector<float> input(64, 1.0F);
    std::vector<float> output(64);
    EXPECT_EQ(decimator.process(input, output), 0U);
}

} // namespace
