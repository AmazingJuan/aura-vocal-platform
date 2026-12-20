#pragma once
#include "aura/core/rt_annotations.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#else
#include <arm_neon.h>
#endif

namespace aura::core::detail {

struct ClampScan {
    bool any_non_finite = false;
    bool any_over_ceiling = false; // Also true for NaN/Inf
};

// Clamps |x| to `ceiling` in place and reports what it saw, without per-sample branches.
// Works purely on IEEE-754 bit patterns: for a cleared sign bit, integer order equals magnitude
// order and NaN/Inf sort above every finite value. In-range samples are therefore never rewritten
// with different bits (subnormals included), and fast-math flags cannot elide the NaN test.
inline ClampScan clamp_and_scan(float* samples, std::size_t count,
                                float ceiling) noexcept AURA_RT_SAFE {
    constexpr int32_t kMagnitudeMask = 0x7FFFFFFF;
    constexpr int32_t kLargestFiniteBits = 0x7F7FFFFF;
    const int32_t ceiling_bits = std::bit_cast<int32_t>(ceiling);
    std::size_t i = 0;
    bool non_finite = false;
    bool over = false;

#if defined(__x86_64__) || defined(_M_X64)
    const __m128i magnitude_mask = _mm_set1_epi32(kMagnitudeMask);
    const __m128i largest_finite = _mm_set1_epi32(kLargestFiniteBits);
    const __m128i limit = _mm_set1_epi32(ceiling_bits);
    __m128i non_finite_acc = _mm_setzero_si128();
    __m128i over_acc = _mm_setzero_si128();
    for (; i + 4 <= count; i += 4) {
        const __m128i bits = _mm_castps_si128(_mm_loadu_ps(samples + i));
        const __m128i magnitude = _mm_and_si128(bits, magnitude_mask);
        const __m128i is_over = _mm_cmpgt_epi32(magnitude, limit);
        non_finite_acc = _mm_or_si128(non_finite_acc, _mm_cmpgt_epi32(magnitude, largest_finite));
        over_acc = _mm_or_si128(over_acc, is_over);
        const __m128i signed_limit = _mm_or_si128(_mm_andnot_si128(magnitude_mask, bits), limit);
        const __m128i result =
            _mm_or_si128(_mm_and_si128(is_over, signed_limit), _mm_andnot_si128(is_over, bits));
        _mm_storeu_ps(samples + i, _mm_castsi128_ps(result));
    }
    non_finite = _mm_movemask_epi8(non_finite_acc) != 0;
    over = _mm_movemask_epi8(over_acc) != 0;
#else
    const int32x4_t magnitude_mask = vdupq_n_s32(kMagnitudeMask);
    const int32x4_t largest_finite = vdupq_n_s32(kLargestFiniteBits);
    const int32x4_t limit = vdupq_n_s32(ceiling_bits);
    uint32x4_t non_finite_acc = vdupq_n_u32(0);
    uint32x4_t over_acc = vdupq_n_u32(0);
    for (; i + 4 <= count; i += 4) {
        const int32x4_t bits = vreinterpretq_s32_f32(vld1q_f32(samples + i));
        const int32x4_t magnitude = vandq_s32(bits, magnitude_mask);
        const uint32x4_t is_over = vcgtq_s32(magnitude, limit);
        non_finite_acc = vorrq_u32(non_finite_acc, vcgtq_s32(magnitude, largest_finite));
        over_acc = vorrq_u32(over_acc, is_over);
        const int32x4_t signed_limit = vorrq_s32(vbicq_s32(bits, magnitude_mask), limit);
        vst1q_f32(samples + i, vreinterpretq_f32_s32(vbslq_s32(is_over, signed_limit, bits)));
    }
    non_finite = vmaxvq_u32(non_finite_acc) != 0;
    over = vmaxvq_u32(over_acc) != 0;
#endif

    for (; i < count; ++i) {
        const int32_t bits = std::bit_cast<int32_t>(samples[i]);
        const int32_t magnitude = bits & kMagnitudeMask;
        const bool is_over = magnitude > ceiling_bits;
        non_finite |= magnitude > kLargestFiniteBits;
        over |= is_over;
        samples[i] =
            std::bit_cast<float>(is_over ? ((bits & ~kMagnitudeMask) | ceiling_bits) : bits);
    }
    return {non_finite, over};
}

} // namespace aura::core::detail
