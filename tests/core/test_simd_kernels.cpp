#include "aura/core/simd_kernels.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace {

TEST(SimdKernels, DotProductMatchesScalarReferenceForEveryLengthAndAlignment) {
    aura::core::initialize_simd_dispatch();
    RecordProperty("simd_target", aura::core::active_simd_target());
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> a(160);
    std::vector<float> b(160);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }
    for (std::size_t offset = 0; offset < 8; ++offset) {
        for (std::size_t count = 0; count <= 140; ++count) {
            double expected = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                expected += static_cast<double>(a[offset + i]) * static_cast<double>(b[i]);
            }
            float actual = 0.0F;
            {
                const aura::test::ScopedRtAllocationTrap trap;
                actual = aura::core::dot_product(a.data() + offset, b.data(), count);
            }
            ASSERT_NEAR(actual, expected, 4.0e-6) << count << " @ " << offset;
        }
    }
}

TEST(SimdKernels, DoublePrecisionDotProductMatchesScalarReference) {
    aura::core::initialize_simd_dispatch();
    const auto a = aura::test::white_noise(160, 12);
    const auto b = aura::test::white_noise(160, 13);
    for (std::size_t count = 0; count <= 150; ++count) {
        const std::size_t offset = count % 8;
        double expected = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            expected += static_cast<double>(a[offset + i]) * static_cast<double>(b[i]);
        }
        const aura::test::ScopedRtAllocationTrap trap;
        ASSERT_NEAR(aura::core::dot_product_f64(a.data() + offset, b.data(), count), expected,
                    1.0e-13)
            << count;
    }
}

TEST(SimdKernels, SlidAutocorrelationMatchesADirectSum) {
    aura::core::initialize_simd_dispatch();
    constexpr std::size_t kWindow = 45;
    for (const std::size_t lags : {1U, 7U, 8U, 31U, 32U, 63U}) {
        for (std::size_t hop = 0; hop <= 8; ++hop) {
            // Exactly as long as documented, so that ASan catches any read beyond it.
            const auto x = aura::test::white_noise(kWindow + hop + lags - 1, 14);
            const auto direct = [&](std::size_t age, std::size_t lag) {
                double sum = 0.0;
                for (std::size_t n = age; n < age + kWindow; ++n) {
                    sum += static_cast<double>(x[n]) * static_cast<double>(x[n + lag]);
                }
                return sum;
            };
            std::vector<double> sums(lags);
            for (std::size_t lag = 0; lag < lags; ++lag) {
                sums[lag] = direct(hop, lag);
            }
            {
                const aura::test::ScopedRtAllocationTrap trap;
                aura::core::slide_autocorrelation(sums, x.data(), kWindow, hop);
            }
            for (std::size_t lag = 0; lag < lags; ++lag) {
                ASSERT_NEAR(sums[lag], direct(0, lag), 1.0e-13) << lags << " " << hop << " " << lag;
            }
        }
    }
}

TEST(SimdKernels, AutocorrelationMatchesADirectSum) {
    aura::core::initialize_simd_dispatch();
    constexpr std::size_t kCount = 45;
    for (const std::size_t num_lags : {1U, 7U, 8U, 31U, 49U}) {
        const auto noise = aura::test::white_noise(kCount + num_lags - 1, 15);
        const std::vector<double> x(noise.begin(), noise.end());
        std::vector<double> lags(num_lags, 1.0e9); // Must be overwritten
        aura::core::autocorrelation(lags, x.data(), kCount);
        for (std::size_t lag = 0; lag < num_lags; ++lag) {
            double direct = 0.0;
            for (std::size_t i = 0; i < kCount; ++i) {
                direct += x[i] * x[i + lag];
            }
            ASSERT_NEAR(lags[lag], direct, 1.0e-13) << num_lags << " " << lag;
            ASSERT_NEAR(aura::core::dot_product_f64(x.data(), x.data() + lag, kCount), direct,
                        1.0e-13);
        }
    }
}

} // namespace
