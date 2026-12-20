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

double dot_product_f64_kernel(const float* HWY_RESTRICT a, const float* HWY_RESTRICT b,
                              std::size_t count) {
    const hn::ScalableTag<double> d;
    const hn::Rebind<float, decltype(d)> df;
    const std::size_t lanes = hn::Lanes(d);
    const auto load = [&](const float* from)
                          HWY_ATTR { return hn::PromoteTo(d, hn::LoadU(df, from)); };
    auto sum0 = hn::Zero(d);
    auto sum1 = hn::Zero(d);
    auto sum2 = hn::Zero(d);
    auto sum3 = hn::Zero(d);
    std::size_t i = 0;
    for (; i + 4 * lanes <= count; i += 4 * lanes) {
        sum0 = hn::MulAdd(load(a + i), load(b + i), sum0);
        sum1 = hn::MulAdd(load(a + i + lanes), load(b + i + lanes), sum1);
        sum2 = hn::MulAdd(load(a + i + 2 * lanes), load(b + i + 2 * lanes), sum2);
        sum3 = hn::MulAdd(load(a + i + 3 * lanes), load(b + i + 3 * lanes), sum3);
    }
    double tail = 0.0;
    for (; i < count; ++i) {
        tail += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return hn::ReduceSum(d, hn::Add(hn::Add(sum0, sum1), hn::Add(sum2, sum3))) + tail;
}

double dot_product_double_kernel(const double* HWY_RESTRICT a, const double* HWY_RESTRICT b,
                                 std::size_t count) {
    const hn::ScalableTag<double> d;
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

// Updates kVectors vectors of neighbouring lags, which keeps the multiply-add pipelines busy.
template <std::size_t kVectors, class D>
HWY_INLINE void slide_lags(D d, double* HWY_RESTRICT sums, const float* HWY_RESTRICT x,
                           std::size_t lag, std::size_t window, std::size_t hop) {
    const hn::Rebind<float, D> df;
    const std::size_t lanes = hn::Lanes(d);
    auto s0 = hn::LoadU(d, sums + lag);
    auto s1 = s0;
    auto s2 = s0;
    auto s3 = s0;
    if constexpr (kVectors == 4) {
        s1 = hn::LoadU(d, sums + lag + lanes);
        s2 = hn::LoadU(d, sums + lag + 2 * lanes);
        s3 = hn::LoadU(d, sums + lag + 3 * lanes);
    }
    for (std::size_t i = 0; i < hop; ++i) {
        const auto entering = hn::Set(d, static_cast<double>(x[i]));
        const auto leaving = hn::Set(d, static_cast<double>(x[window + i]));
        const float* const now = x + i + lag;
        const float* const then = now + window;
        const auto update = [&](auto sum, std::size_t at) HWY_ATTR {
            sum = hn::MulAdd(entering, hn::PromoteTo(d, hn::LoadU(df, now + at)), sum);
            return hn::NegMulAdd(leaving, hn::PromoteTo(d, hn::LoadU(df, then + at)), sum);
        };
        s0 = update(s0, 0);
        if constexpr (kVectors == 4) {
            s1 = update(s1, lanes);
            s2 = update(s2, 2 * lanes);
            s3 = update(s3, 3 * lanes);
        }
    }
    hn::StoreU(s0, d, sums + lag);
    if constexpr (kVectors == 4) {
        hn::StoreU(s1, d, sums + lag + lanes);
        hn::StoreU(s2, d, sums + lag + 2 * lanes);
        hn::StoreU(s3, d, sums + lag + 3 * lanes);
    }
}

void slide_autocorrelation_kernel(double* HWY_RESTRICT sums, std::size_t lags,
                                  const float* HWY_RESTRICT x, std::size_t window,
                                  std::size_t hop) {
    const hn::ScalableTag<double> d;
    const std::size_t lanes = hn::Lanes(d);
    std::size_t lag = 0;
    for (; lag + 4 * lanes <= lags; lag += 4 * lanes) {
        slide_lags<4>(d, sums, x, lag, window, hop);
    }
    for (; lag + lanes <= lags; lag += lanes) {
        slide_lags<1>(d, sums, x, lag, window, hop);
    }
    for (; lag < lags; ++lag) {
        slide_lags<1>(hn::CappedTag<double, 1>(), sums, x, lag, window, hop);
    }
}

template <std::size_t kVectors, class D>
HWY_INLINE void correlate_lags(D d, double* HWY_RESTRICT lags, const double* HWY_RESTRICT x,
                               std::size_t lag, std::size_t count) {
    const std::size_t lanes = hn::Lanes(d);
    auto s0 = hn::Zero(d);
    auto s1 = s0;
    auto s2 = s0;
    auto s3 = s0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto now = hn::Set(d, x[i]);
        const double* const then = x + i + lag;
        s0 = hn::MulAdd(now, hn::LoadU(d, then), s0);
        if constexpr (kVectors == 4) {
            s1 = hn::MulAdd(now, hn::LoadU(d, then + lanes), s1);
            s2 = hn::MulAdd(now, hn::LoadU(d, then + 2 * lanes), s2);
            s3 = hn::MulAdd(now, hn::LoadU(d, then + 3 * lanes), s3);
        }
    }
    hn::StoreU(s0, d, lags + lag);
    if constexpr (kVectors == 4) {
        hn::StoreU(s1, d, lags + lag + lanes);
        hn::StoreU(s2, d, lags + lag + 2 * lanes);
        hn::StoreU(s3, d, lags + lag + 3 * lanes);
    }
}

void autocorrelation_kernel(double* HWY_RESTRICT lags, std::size_t num_lags,
                            const double* HWY_RESTRICT x, std::size_t count) {
    const hn::ScalableTag<double> d;
    const std::size_t lanes = hn::Lanes(d);
    std::size_t lag = 0;
    for (; lag + 4 * lanes <= num_lags; lag += 4 * lanes) {
        correlate_lags<4>(d, lags, x, lag, count);
    }
    for (; lag + lanes <= num_lags; lag += lanes) {
        correlate_lags<1>(d, lags, x, lag, count);
    }
    for (; lag < num_lags; ++lag) {
        correlate_lags<1>(hn::CappedTag<double, 1>(), lags, x, lag, count);
    }
}

const char* target_name_kernel() {
    return hwy::TargetName(HWY_TARGET);
}

} // namespace aura::core::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace aura::core {

HWY_EXPORT(dot_product_kernel);
HWY_EXPORT(dot_product_f64_kernel);
HWY_EXPORT(dot_product_double_kernel);
HWY_EXPORT(slide_autocorrelation_kernel);
HWY_EXPORT(autocorrelation_kernel);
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

double dot_product_f64(const float* a, const float* b, std::size_t count) noexcept AURA_RT_SAFE {
    return HWY_DYNAMIC_DISPATCH(dot_product_f64_kernel)(a, b, count);
}

double dot_product_f64(const double* a, const double* b, std::size_t count) noexcept AURA_RT_SAFE {
    return HWY_DYNAMIC_DISPATCH(dot_product_double_kernel)(a, b, count);
}

void slide_autocorrelation(std::span<double> sums, const float* x, std::size_t window,
                           std::size_t hop) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(slide_autocorrelation_kernel)
    (sums.data(), sums.size(), x, window, hop);
}

void autocorrelation(std::span<double> lags, const double* x,
                     std::size_t count) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(autocorrelation_kernel)(lags.data(), lags.size(), x, count);
}

} // namespace aura::core
#endif // HWY_ONCE
