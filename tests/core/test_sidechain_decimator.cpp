#include "aura/core/arena_storage.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <numeric>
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
        // Relative to the sine's own power; bounds gain ripple and any delay error together. A
        // ripple of 0.065 dB at the band edge alone amounts to -42.5 dB.
        const double error_db = rms_db(2.0 * error_energy, output.size() - kSettledOutputs);
        worst_error_db = std::max(worst_error_db, error_db);
        EXPECT_LE(error_db, -40.0) << frequency_hz << " Hz";
    }
    RecordProperty("worst_passband_error_db", std::to_string(worst_error_db));
}

// Output m weighs the inputs with polyphase branch (m * M) mod L. Unit impulses recover every
// branch, so its response can be evaluated directly instead of being averaged over all branches.
TEST_P(SidechainDecimatorRates, EveryPolyphaseBranchRejectsTheStopband) {
    const auto rate = static_cast<std::size_t>(spec.sample_rate_hz);
    const std::size_t divisor = std::gcd(rate, std::size_t{SidechainDecimator::kOutputRateHz});
    const std::size_t num_branches = SidechainDecimator::kOutputRateHz / divisor;
    const std::size_t decimation = rate / divisor;
    constexpr std::size_t kMaxTaps = 144;
    std::vector<std::vector<double>> branches(num_branches, std::vector<double>(kMaxTaps));
    // num_branches consecutive outputs visit every branch once and span `decimation` inputs.
    std::vector<float> input(kMaxTaps + 2 * decimation);
    for (std::size_t offset = 0; offset < kMaxTaps; ++offset) {
        // Impulses kMaxTaps apart: exactly one of them lies within the reach of each output.
        for (std::size_t position = 0; position < input.size(); ++position) {
            input[position] = position % kMaxTaps == offset ? 1.0F : 0.0F;
        }
        const std::vector<float> output = render(input);
        for (std::size_t m = 0; m < output.size(); ++m) {
            const std::size_t newest = m * decimation / num_branches;
            if (newest >= kMaxTaps) {
                const std::size_t tap = (newest - offset) % kMaxTaps;
                branches[m * decimation % num_branches][tap] = static_cast<double>(output[m]);
            }
        }
    }

    double worst_stopband = 0.0;
    double worst_ripple_db = 0.0;
    for (double frequency_hz = 0.0; frequency_hz <= 0.5 * spec.sample_rate_hz;
         frequency_hz += 50.0) {
        const bool in_passband = frequency_hz <= SidechainDecimator::kPassbandEdgeHz;
        if (!in_passband && frequency_hz < SidechainDecimator::kStopbandEdgeHz) {
            continue;
        }
        const std::complex<double> step =
            std::polar(1.0, -2.0 * std::numbers::pi * frequency_hz / spec.sample_rate_hz);
        for (const std::vector<double>& branch : branches) {
            std::complex<double> response = 0.0;
            for (std::size_t k = kMaxTaps; k-- > 0;) {
                response = response * step + branch[k];
            }
            const double magnitude = std::abs(response);
            if (in_passband) {
                worst_ripple_db = std::max(worst_ripple_db, std::abs(20.0 * std::log10(magnitude)));
            } else {
                worst_stopband = std::max(worst_stopband, magnitude);
            }
        }
    }
    const double worst_stopband_db = 20.0 * std::log10(worst_stopband);
    RecordProperty("worst_branch_stopband_db", std::to_string(worst_stopband_db));
    RecordProperty("passband_ripple_db", std::to_string(worst_ripple_db));
    EXPECT_LE(worst_stopband_db, -SidechainDecimator::kStopbandRejectionDb);
    EXPECT_LE(worst_ripple_db, 0.1);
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
            bound_violations += count > decimator.max_output_frames(block.size()) ? 1U : 0U;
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
