#include "aura/core/simd_kernels.hpp"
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

} // namespace
