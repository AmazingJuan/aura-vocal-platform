#include "aura/core/neural_kernels.hpp"

// Highway compiles this file once per instruction set by re-including it.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "core/neural_kernels.cpp" // Relative to src/
#include "hwy/foreach_target.h"                      // IWYU pragma: keep
// Must follow foreach_target.h
#include "hwy/contrib/math/math-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace aura::core::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

using Tag = hn::CappedTag<float, kNeuralLanes>;

// Computes kVectors output vectors at once, which keeps the multiply-add pipelines busy. A dense
// row multiplies every output by the same input; a depthwise row has one input per output.
template <bool kIsDense, std::size_t kVectors>
HWY_INLINE void sum_rows(const float* HWY_RESTRICT weights, const float* HWY_RESTRICT bias,
                         const float* HWY_RESTRICT x, std::size_t rows, std::size_t stride,
                         float* HWY_RESTRICT y) {
    const Tag d;
    const std::size_t lanes = hn::Lanes(d);
    auto s0 = hn::LoadU(d, bias);
    auto s1 = s0;
    auto s2 = s0;
    auto s3 = s0;
    auto s4 = s0;
    auto s5 = s0;
    auto s6 = s0;
    auto s7 = s0;
    if constexpr (kVectors >= 2) {
        s1 = hn::LoadU(d, bias + lanes);
    }
    if constexpr (kVectors >= 4) {
        s2 = hn::LoadU(d, bias + 2 * lanes);
        s3 = hn::LoadU(d, bias + 3 * lanes);
    }
    if constexpr (kVectors >= 8) {
        s4 = hn::LoadU(d, bias + 4 * lanes);
        s5 = hn::LoadU(d, bias + 5 * lanes);
        s6 = hn::LoadU(d, bias + 6 * lanes);
        s7 = hn::LoadU(d, bias + 7 * lanes);
    }
    for (std::size_t row = 0; row < rows; ++row) {
        const float* HWY_RESTRICT const w = weights + row * stride;
        const float* HWY_RESTRICT const v = kIsDense ? x + row : x + row * stride;
        const auto common = hn::Set(d, v[0]);
        const auto factor = [&](std::size_t k) HWY_ATTR {
            if constexpr (kIsDense) {
                static_cast<void>(k);
                return common;
            } else {
                return hn::LoadU(d, v + k * lanes);
            }
        };
        s0 = hn::MulAdd(factor(0), hn::LoadU(d, w), s0);
        if constexpr (kVectors >= 2) {
            s1 = hn::MulAdd(factor(1), hn::LoadU(d, w + lanes), s1);
        }
        if constexpr (kVectors >= 4) {
            s2 = hn::MulAdd(factor(2), hn::LoadU(d, w + 2 * lanes), s2);
            s3 = hn::MulAdd(factor(3), hn::LoadU(d, w + 3 * lanes), s3);
        }
        if constexpr (kVectors >= 8) {
            s4 = hn::MulAdd(factor(4), hn::LoadU(d, w + 4 * lanes), s4);
            s5 = hn::MulAdd(factor(5), hn::LoadU(d, w + 5 * lanes), s5);
            s6 = hn::MulAdd(factor(6), hn::LoadU(d, w + 6 * lanes), s6);
            s7 = hn::MulAdd(factor(7), hn::LoadU(d, w + 7 * lanes), s7);
        }
    }
    hn::StoreU(s0, d, y);
    if constexpr (kVectors >= 2) {
        hn::StoreU(s1, d, y + lanes);
    }
    if constexpr (kVectors >= 4) {
        hn::StoreU(s2, d, y + 2 * lanes);
        hn::StoreU(s3, d, y + 3 * lanes);
    }
    if constexpr (kVectors >= 8) {
        hn::StoreU(s4, d, y + 4 * lanes);
        hn::StoreU(s5, d, y + 5 * lanes);
        hn::StoreU(s6, d, y + 6 * lanes);
        hn::StoreU(s7, d, y + 7 * lanes);
    }
}

template <bool kIsDense>
HWY_INLINE void sum_all_rows(const float* weights, const float* bias, const float* x,
                             std::size_t rows, std::size_t outputs, float* y) {
    const std::size_t lanes = hn::Lanes(Tag{});
    std::size_t at = 0;
    const auto advance = [&]<std::size_t kVectors>() HWY_ATTR {
        for (; at + kVectors * lanes <= outputs; at += kVectors * lanes) {
            const float* const input = kIsDense ? x : x + at;
            sum_rows<kIsDense, kVectors>(weights + at, bias + at, input, rows, outputs, y + at);
        }
    };
    advance.template operator()<8>();
    advance.template operator()<4>();
    advance.template operator()<2>();
    advance.template operator()<1>();
}

void matrix_vector_kernel(const float* weights, const float* bias, const float* x,
                          std::size_t inputs, std::size_t outputs, float* y) {
    sum_all_rows<true>(weights, bias, x, inputs, outputs, y);
}

void depthwise_sum_kernel(const float* weights, const float* bias, const float* x, std::size_t taps,
                          std::size_t channels, float* y) {
    sum_all_rows<false>(weights, bias, x, taps, channels, y);
}

void relu_kernel(float* values, std::size_t count) {
    const Tag d;
    for (std::size_t i = 0; i < count; i += hn::Lanes(d)) {
        hn::StoreU(hn::Max(hn::LoadU(d, values + i), hn::Zero(d)), d, values + i);
    }
}

void sigmoid_kernel(float* values, std::size_t count) {
    const Tag d;
    const auto half = hn::Set(d, 0.5F);
    for (std::size_t i = 0; i < count; i += hn::Lanes(d)) {
        const auto tanh = hn::Tanh(d, hn::Mul(half, hn::LoadU(d, values + i)));
        hn::StoreU(hn::MulAdd(half, tanh, half), d, values + i);
    }
}

void hyperbolic_tangent_kernel(float* values, std::size_t count) {
    const Tag d;
    for (std::size_t i = 0; i < count; i += hn::Lanes(d)) {
        hn::StoreU(hn::Tanh(d, hn::LoadU(d, values + i)), d, values + i);
    }
}

} // namespace aura::core::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace aura::core {

HWY_EXPORT(matrix_vector_kernel);
HWY_EXPORT(depthwise_sum_kernel);
HWY_EXPORT(relu_kernel);
HWY_EXPORT(sigmoid_kernel);
HWY_EXPORT(hyperbolic_tangent_kernel);

void matrix_vector(std::span<const float> weights, std::span<const float> bias,
                   std::span<const float> x, std::span<float> y) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(matrix_vector_kernel)
    (weights.data(), bias.data(), x.data(), x.size(), y.size(), y.data());
}

void depthwise_sum(std::span<const float> weights, std::span<const float> bias, const float* x,
                   std::span<float> y) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(depthwise_sum_kernel)
    (weights.data(), bias.data(), x, weights.size() / y.size(), y.size(), y.data());
}

void relu(std::span<float> values) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(relu_kernel)(values.data(), values.size());
}

void sigmoid(std::span<float> values) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(sigmoid_kernel)(values.data(), values.size());
}

void hyperbolic_tangent(std::span<float> values) noexcept AURA_RT_SAFE {
    HWY_DYNAMIC_DISPATCH(hyperbolic_tangent_kernel)(values.data(), values.size());
}

} // namespace aura::core
#endif // HWY_ONCE
