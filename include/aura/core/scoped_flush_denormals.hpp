#pragma once
#include "aura/core/rt_annotations.hpp"

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#elif !defined(__aarch64__)
#error "AURA supports x86_64 and ARM64 only"
#endif

namespace aura::core {

// Forces subnormal floats to zero on the calling thread for the lifetime of the guard, then
// restores the caller's floating-point control register exactly.
//   x86_64: MXCSR.FTZ (bit 15) | MXCSR.DAZ (bit 6)
//   ARM64:  FPCR.FZ (bit 24), which flushes both inputs and results
class ScopedFlushDenormals {
  public:
#if defined(__x86_64__) || defined(_M_X64)
    using ControlWord = uint32_t;
    static constexpr ControlWord kFlushBits = 0x8040U;
#else
    using ControlWord = uint64_t;
    static constexpr ControlWord kFlushBits = uint64_t{1} << 24U;
#endif

    ScopedFlushDenormals() noexcept AURA_RT_SAFE : caller_control_(read_control()) {
        write_control(caller_control_ | kFlushBits);
    }
    ~ScopedFlushDenormals() AURA_RT_SAFE { write_control(caller_control_); }

    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

    [[nodiscard]] static ControlWord read_control() noexcept AURA_RT_SAFE {
#if defined(__x86_64__) || defined(_M_X64)
        return _mm_getcsr();
#elif defined(_M_ARM64)
        return static_cast<ControlWord>(_ReadStatusReg(ARM64_FPCR));
#else
        ControlWord value = 0;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(value));
        return value;
#endif
    }

  private:
    static void write_control(ControlWord value) noexcept AURA_RT_SAFE {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_setcsr(value);
#elif defined(_M_ARM64)
        _WriteStatusReg(ARM64_FPCR, static_cast<__int64>(value));
#else
        __asm__ __volatile__("msr fpcr, %0" : : "r"(value));
#endif
    }

    ControlWord caller_control_;
};

} // namespace aura::core
