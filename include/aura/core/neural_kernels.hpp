#pragma once
#include "aura/core/rt_annotations.hpp"

#include <cstddef>
#include <span>

namespace aura::core {

// SIMD kernels of the real-time networks. Every output lane accumulates its terms in input order,
// so results do not depend on the vector width.
//
// Output sizes are padded to kNeuralLanes: buffers and matrix columns must have
// padded_lanes(outputs) elements, and the padding is computed along with the rest.
inline constexpr std::size_t kNeuralLanes = 16;

[[nodiscard]] constexpr std::size_t padded_lanes(std::size_t count) noexcept {
    return (count + kNeuralLanes - 1) / kNeuralLanes * kNeuralLanes;
}

// y = bias + W x, with W stored as one padded column per input: weights[input * y.size() + output].
// y.size() is a multiple of kNeuralLanes; x must not be empty or
// alias y.
void matrix_vector(std::span<const float> weights, std::span<const float> bias,
                   std::span<const float> x, std::span<float> y) noexcept AURA_RT_SAFE;

// y[c] = bias[c] + sum over t of weights[t][c] * x[t][c]: one output position of a depthwise
// convolution. Rows are y.size() apart, and y.size() is a multiple of kNeuralLanes.
void depthwise_sum(std::span<const float> weights, std::span<const float> bias, const float* x,
                   std::span<float> y) noexcept AURA_RT_SAFE;

// In place, for sizes that are multiples of kNeuralLanes.
void relu(std::span<float> values) noexcept AURA_RT_SAFE;
void sigmoid(std::span<float> values) noexcept AURA_RT_SAFE;
void hyperbolic_tangent(std::span<float> values) noexcept AURA_RT_SAFE;

} // namespace aura::core
