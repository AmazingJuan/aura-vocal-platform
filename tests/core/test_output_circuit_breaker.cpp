#include "aura/core/arena_storage.hpp"
#include "aura/core/output_circuit_breaker.hpp"
#include "aura/core/scoped_flush_denormals.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <vector>

namespace {

using aura::core::BreakerVerdict;
using aura::core::EngineFaultBit;
using aura::core::kOutputCeilingLinear;
using aura::core::OutputCircuitBreaker;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

void prepare(OutputCircuitBreaker& breaker, double sample_rate_hz) {
    aura::core::StreamSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    aura::core::ArenaStorage storage(breaker.required_arena_bytes(spec));
    aura::core::PreallocatedArena arena(storage.bytes());
    breaker.prepare(spec, arena);
    ASSERT_FALSE(arena.exhausted());
}

BreakerVerdict run(OutputCircuitBreaker& breaker, float* samples, std::size_t count) {
    const std::array<float*, 1> channels{samples};
    const aura::core::ScopedFlushDenormals flush;
    const aura::test::ScopedRtAllocationTrap trap;
    return breaker.process(channels, static_cast<uint32_t>(count));
}

std::vector<float> noise(std::size_t count, float amplitude, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    std::vector<float> out(count);
    std::ranges::generate(out, [&] { return dist(rng); });
    return out;
}

TEST(OutputCircuitBreaker, PassesInRangeAudioBitExactly) {
    OutputCircuitBreaker breaker;
    prepare(breaker, 48000.0);
    std::vector<float> signal = noise(4096, 8.0F, 1);
    signal[0] = 8.0F;
    signal[1] = -8.0F;
    signal[2] = -0.0F;
    signal[3] = 1.0e-39F; // Survives even with FTZ/DAZ on: the stage does no float arithmetic
    signal[4] = -1.0e-39F;
    const std::vector<float> original = signal;
    EXPECT_EQ(run(breaker, signal.data(), signal.size()), BreakerVerdict::Clean);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        ASSERT_EQ(std::bit_cast<uint32_t>(signal[i]), std::bit_cast<uint32_t>(original[i])) << i;
    }
    EXPECT_EQ(breaker.faults().take(), 0U);
}

TEST(OutputCircuitBreaker, ClampsOverCeilingAtEveryLengthAndPosition) {
    OutputCircuitBreaker breaker;
    prepare(breaker, 48000.0);
    const float just_over = std::nextafter(kOutputCeilingLinear, 100.0F);
    for (std::size_t length = 1; length <= 19; ++length) {
        for (std::size_t position = 0; position < length; ++position) {
            for (const float bad : {just_over, -just_over, 1.0e30F, -1.0e30F}) {
                std::vector<float> signal(length, 0.5F);
                signal[position] = bad;
                ASSERT_EQ(run(breaker, signal.data(), length), BreakerVerdict::Clamped);
                for (std::size_t i = 0; i < length; ++i) {
                    ASSERT_EQ(signal[i], i == position ? std::copysign(8.0F, bad) : 0.5F);
                }
            }
        }
    }
    EXPECT_EQ(breaker.faults().take(), static_cast<uint32_t>(EngineFaultBit::OutputClamped));
    EXPECT_EQ(breaker.faults().take(), 0U) << "take() must clear the sticky bits";
}

TEST(OutputCircuitBreaker, MutesBlockOnNonFiniteAtEveryLengthAndPosition) {
    const float signalling = std::bit_cast<float>(0x7F800001U);
    for (std::size_t length = 1; length <= 19; ++length) {
        for (std::size_t position = 0; position < length; ++position) {
            for (const float bad : {kNaN, -kNaN, signalling, kInf, -kInf}) {
                OutputCircuitBreaker breaker;
                prepare(breaker, 48000.0);
                std::vector<float> signal(length, 0.5F);
                signal[position] = bad;
                ASSERT_EQ(run(breaker, signal.data(), length), BreakerVerdict::StateResetRequired);
                ASSERT_TRUE(std::ranges::all_of(signal, [](float v) { return v == 0.0F; }));
                ASSERT_TRUE(breaker.faults().is_raised(EngineFaultBit::NonFiniteOutput));
            }
        }
    }
}

TEST(OutputCircuitBreaker, FaultOnOneChannelMutesAllChannels) {
    OutputCircuitBreaker breaker;
    prepare(breaker, 48000.0);
    std::array<float, 8> left{};
    std::array<float, 8> right{};
    left.fill(0.25F);
    right.fill(0.25F);
    right[7] = kNaN;
    const std::array<float*, 2> channels{left.data(), right.data()};
    EXPECT_EQ(breaker.process(channels, 8), BreakerVerdict::StateResetRequired);
    EXPECT_EQ(left, (std::array<float, 8>{}));
    EXPECT_EQ(right, (std::array<float, 8>{}));
}

TEST(OutputCircuitBreaker, EmptyBlocksAreClean) {
    OutputCircuitBreaker breaker;
    prepare(breaker, 48000.0);
    EXPECT_EQ(run(breaker, nullptr, 0), BreakerVerdict::Clean);
    EXPECT_EQ(breaker.process({}, 64), BreakerVerdict::Clean);
}

class BreakerRecovery : public testing::TestWithParam<double> {};

TEST_P(BreakerRecovery, FadesInOverTwoMillisecondsForAnyBlockSplit) {
    const double sample_rate_hz = GetParam();
    const auto ramp_samples = static_cast<std::size_t>(std::ceil(sample_rate_hz * 0.002));
    constexpr std::size_t kTotal = 4096;

    const auto render = [&](auto next_block) {
        OutputCircuitBreaker breaker;
        prepare(breaker, sample_rate_hz);
        float bad = kNaN;
        EXPECT_EQ(run(breaker, &bad, 1), BreakerVerdict::StateResetRequired);
        std::vector<float> signal(kTotal, 1.0F);
        for (std::size_t done = 0; done < kTotal;) {
            const std::size_t block = std::min<std::size_t>(next_block(), kTotal - done);
            EXPECT_EQ(run(breaker, signal.data() + done, block), BreakerVerdict::Clean);
            done += block;
        }
        return signal;
    };

    const std::vector<float> whole = render([] { return kTotal; });
    EXPECT_EQ(whole[0], 0.0F);
    EXPECT_LT(whole[ramp_samples - 1], 1.0F);
    for (std::size_t i = 1; i < ramp_samples; ++i) {
        ASSERT_GT(whole[i], whole[i - 1]);
    }
    EXPECT_TRUE(std::all_of(whole.begin() + static_cast<std::ptrdiff_t>(ramp_samples), whole.end(),
                            [](float v) { return v == 1.0F; }));

    std::mt19937 rng(7);
    constexpr std::array<std::size_t, 7> kBlocks{1, 7, 13, 64, 119, 513, 4096};
    for (int trial = 0; trial < 20; ++trial) {
        ASSERT_EQ(render([&] { return kBlocks[rng() % kBlocks.size()]; }), whole);
    }
}

TEST_P(BreakerRecovery, ResetCancelsTheFade) {
    OutputCircuitBreaker breaker;
    prepare(breaker, GetParam());
    float bad = kInf;
    EXPECT_EQ(run(breaker, &bad, 1), BreakerVerdict::StateResetRequired);
    breaker.reset();
    float good = 1.0F;
    EXPECT_EQ(run(breaker, &good, 1), BreakerVerdict::Clean);
    EXPECT_EQ(good, 1.0F);
}

INSTANTIATE_TEST_SUITE_P(AllSampleRates, BreakerRecovery,
                         testing::Values(44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0));

} // namespace
