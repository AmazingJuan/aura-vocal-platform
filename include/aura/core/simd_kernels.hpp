#pragma once
#include "aura/core/rt_annotations.hpp"

#include <cstddef>

namespace aura::core {

// Detects the CPU and fixes the dispatch target. Call from prepare() so that the audio thread
// never runs the detection itself.
void initialize_simd_dispatch() noexcept;

// Name of the instruction set in use, e.g. "AVX2", "AVX3", "NEON".
[[nodiscard]] const char* active_simd_target() noexcept;

// Sum of a[i] * b[i]. The operation order depends only on `count`, never on pointer alignment.
[[nodiscard]] float dot_product(const float* a, const float* b,
                                std::size_t count) noexcept AURA_RT_SAFE;

} // namespace aura::core
