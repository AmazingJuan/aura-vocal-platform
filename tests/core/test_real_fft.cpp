#include "aura/core/arena_storage.hpp"
#include "aura/core/real_fft.hpp"
#include "support/rt_allocation_trap.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <numbers>
#include <random>
#include <span>
#include <string>

namespace {

using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;
using aura::core::RealFft;

class RealFftSizes : public testing::TestWithParam<std::size_t> {
  protected:
    void SetUp() override { ASSERT_TRUE(fft.prepare(size, arena)); }

    const std::size_t size = GetParam();
    ArenaStorage storage{RealFft::required_arena_bytes(size) +
                         3 * PreallocatedArena::span_bytes<float>(size)};
    PreallocatedArena arena{storage.bytes()};
    RealFft fft;
};

TEST_P(RealFftSizes, RoundTripResidualIsBelowMinus140Dbfs) {
    const auto input = arena.allocate_span<float>(size);
    const auto spectrum = arena.allocate_span<float>(size);
    const auto output = arena.allocate_span<float>(size);
    ASSERT_EQ(output.size(), size);
    std::mt19937 rng(static_cast<unsigned>(size));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (float& sample : input) {
        sample = dist(rng);
    }
    {
        const aura::test::ScopedRtAllocationTrap trap;
        fft.forward(input, spectrum);
        fft.inverse(spectrum, output);
    }
    double error_energy = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        const double error = static_cast<double>(output[i]) - static_cast<double>(input[i]);
        error_energy += error * error;
    }
    const double residual_dbfs =
        10.0 * std::log10(error_energy / static_cast<double>(size) + 1.0e-30);
    RecordProperty("residual_dbfs", std::to_string(residual_dbfs));
    EXPECT_LE(residual_dbfs, -140.0);
}

TEST_P(RealFftSizes, SpectrumLayoutMatchesTheAnalyticTransform) {
    const auto time = arena.allocate_span<float>(size);
    const auto spectrum = arena.allocate_span<float>(size);
    const std::size_t bin = size / 8 + 1;
    const double n = static_cast<double>(size);
    for (std::size_t i = 0; i < size; ++i) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(bin * i % size) / n;
        const double nyquist = i % 2 == 0 ? 0.125 : -0.125;
        time[i] =
            static_cast<float>(0.25 + nyquist + 0.5 * std::cos(angle) - 0.25 * std::sin(angle));
    }
    fft.forward(time, spectrum);
    const double tolerance = 2.0e-6 * n;
    EXPECT_NEAR(spectrum[0], 0.25 * n, tolerance);
    EXPECT_NEAR(spectrum[1], 0.125 * n, tolerance);
    for (std::size_t k = 1; k < size / 2; ++k) {
        ASSERT_NEAR(spectrum[2 * k], k == bin ? 0.25 * n : 0.0, tolerance) << k;
        ASSERT_NEAR(spectrum[2 * k + 1], k == bin ? 0.125 * n : 0.0, tolerance) << k;
    }
}

INSTANTIATE_TEST_SUITE_P(Sizes, RealFftSizes,
                         testing::Values(32, 64, 96, 160, 256, 480, 512, 1024, 2048, 4096, 8192));

TEST(RealFft, RejectsUnsupportedSizesAndSmallArenas) {
    ArenaStorage storage(1024);
    PreallocatedArena arena(storage.bytes());
    RealFft fft;
    for (const std::size_t size : {0U, 1U, 16U, 33U, 48U, 224U}) {
        EXPECT_FALSE(RealFft::is_supported_size(size)) << size;
        EXPECT_FALSE(fft.prepare(size, arena)) << size;
        EXPECT_EQ(fft.size(), 0U);
    }
    EXPECT_FALSE(arena.exhausted());
    EXPECT_FALSE(fft.prepare(512, arena));
    EXPECT_TRUE(fft.prepare(128, arena));
    EXPECT_EQ(fft.size(), 128U);
}

} // namespace
