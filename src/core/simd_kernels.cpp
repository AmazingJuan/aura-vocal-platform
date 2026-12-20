#include "aura/core/simd_kernels.hpp"

// Highway compiles this file once per instruction set by re-including it.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "core/simd_kernels.cpp" // Relative to src/
#include "hwy/foreach_target.h"                    // IWYU pragma: keep
// Must follow foreach_target.h
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace aura::core::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

float dot_product_kernel(const float* HWY_RESTRICT a, const float* HWY_RESTRICT b,
                         std::size_t count) {
    const hn::ScalableTag<float> d;
    const std::size_t lanes = hn::Lanes(d);
    auto sum0 = hn::Zero(d);
    auto sum1 = hn::Zero(d);
    std::size_t i = 0;
    for (; i + 2 * lanes <= count; i += 2 * lanes) {
        sum0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), sum0);
        sum1 = hn::MulAdd(hn::LoadU(d, a + i + lanes), hn::LoadU(d, b + i + lanes), sum1);
    }
    for (; i < count; i += lanes) {
        const std::size_t remaining = count - i;
        sum0 = hn::MulAdd(hn::LoadN(d, a + i, remaining), hn::LoadN(d, b + i, remaining), sum0);
    }
    return hn::ReduceSum(d, hn::Add(sum0, sum1));
}

const char* target_name_kernel() {
    return hwy::TargetName(HWY_TARGET);
}

} // namespace aura::core::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace aura::core {

HWY_EXPORT(dot_product_kernel);
HWY_EXPORT(target_name_kernel);

void initialize_simd_dispatch() noexcept {
    hwy::GetChosenTarget().Update(hwy::SupportedTargets());
}

const char* active_simd_target() noexcept {
    return HWY_DYNAMIC_DISPATCH(target_name_kernel)();
}

float dot_product(const float* a, const float* b, std::size_t count) noexcept AURA_RT_SAFE {
    return HWY_DYNAMIC_DISPATCH(dot_product_kernel)(a, b, count);
}

} // namespace aura::core
#endif // HWY_ONCE
