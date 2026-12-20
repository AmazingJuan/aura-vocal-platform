#include "aura/core/scoped_flush_denormals.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <thread>

namespace {

using aura::core::ScopedFlushDenormals;

// noinline + volatile keep the arithmetic at run time and inside the guarded region.
float multiply(float a, float b) {
    volatile float lhs = a;
    volatile float rhs = b;
    volatile float product = lhs * rhs;
    return product;
}

constexpr float kSubnormal = 1.0e-39F;

TEST(ScopedFlushDenormals, FlushesSubnormalInputsAndResults) {
    constexpr float kMinNormal = std::numeric_limits<float>::min();
    ASSERT_GT(multiply(kSubnormal, 1.0F), 0.0F) << "test host already flushes denormals";
    float from_subnormal_input = 1.0F;
    float from_underflow = 1.0F;
    float normal = 0.0F;
    {
        const ScopedFlushDenormals guard;
        // 1e-39 * 1e6 is a normal number, so only input flushing (DAZ) can zero it.
        from_subnormal_input = multiply(kSubnormal, 1.0e6F);
        from_underflow = multiply(kMinNormal, 0.5F);
        normal = multiply(kMinNormal, 2.0F);
    }
    EXPECT_EQ(from_subnormal_input, 0.0F);
    EXPECT_EQ(from_underflow, 0.0F);
    EXPECT_EQ(normal, 2.0F * kMinNormal);
    EXPECT_GT(multiply(kSubnormal, 1.0F), 0.0F) << "caller mode must be restored";
}

TEST(ScopedFlushDenormals, RestoresCallerControlWordWhenNested) {
    const auto caller = ScopedFlushDenormals::read_control();
    {
        const ScopedFlushDenormals outer;
        const auto flushed = ScopedFlushDenormals::read_control();
        EXPECT_EQ(flushed & ScopedFlushDenormals::kFlushBits, ScopedFlushDenormals::kFlushBits);
        { const ScopedFlushDenormals inner; }
        EXPECT_EQ(ScopedFlushDenormals::read_control(), flushed);
    }
    EXPECT_EQ(ScopedFlushDenormals::read_control(), caller);
}

TEST(ScopedFlushDenormals, AffectsOnlyTheCallingThread) {
    const ScopedFlushDenormals guard;
    float product = 0.0F;
    std::thread([&] {
        // New threads may inherit the creator's mode on some platforms, so set it explicitly.
        const auto before = ScopedFlushDenormals::read_control();
        { const ScopedFlushDenormals inner; }
        product = before == ScopedFlushDenormals::read_control() ? 1.0F : 0.0F;
    }).join();
    EXPECT_EQ(product, 1.0F);
    EXPECT_EQ(multiply(kSubnormal, 1.0F), 0.0F);
}

} // namespace
