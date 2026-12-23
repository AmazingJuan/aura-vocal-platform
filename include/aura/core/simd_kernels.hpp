#pragma once
#include "aura/core/rt_annotations.hpp"

#include <cstddef>
#include <span>

namespace aura::core {

// Detects the CPU and fixes the dispatch target. Call from prepare() so that the audio thread
// never runs the detection itself.
void initialize_simd_dispatch() noexcept;

// Name of the instruction set in use, e.g. "AVX2", "AVX3", "NEON".
[[nodiscard]] const char* active_simd_target() noexcept;

// Sum of a[i] * b[i]. The operation order depends only on `count`, never on pointer alignment.
[[nodiscard]] float dot_product(const float* a, const float* b,
                                std::size_t count) noexcept AURA_RT_SAFE;

// The same sum, accumulated in double precision.
[[nodiscard]] double dot_product_f64(const float* a, const float* b,
                                     std::size_t count) noexcept AURA_RT_SAFE;
[[nodiscard]] double dot_product_f64(const double* a, const double* b,
                                     std::size_t count) noexcept AURA_RT_SAFE;

// Moves running autocorrelations forward by `hop` samples. `x` is newest first and already holds
// the new samples. For every lag < sums.size():
//   sums[lag] += sum over i < hop of x[i] * x[i + lag] - x[window + i] * x[window + i + lag].
// Reads x[0 .. window + hop + sums.size() - 2].
void slide_autocorrelation(std::span<double> sums, const float* x, std::size_t window,
                           std::size_t hop) noexcept AURA_RT_SAFE;

// lags[k] = sum over i < count of x[i] * x[i + k]. Reads x[0 .. count + lags.size() - 2].
void autocorrelation(std::span<double> lags, const double* x,
                     std::size_t count) noexcept AURA_RT_SAFE;

} // namespace aura::core
