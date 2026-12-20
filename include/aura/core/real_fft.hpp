#pragma once
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <cstddef>
#include <memory>
#include <span>

struct PFFFT_Setup;

namespace aura::core {

// Real FFT over PFFFT. prepare() builds the twiddle tables, which PFFFT allocates itself, and
// takes the work buffer from the arena; transforms then run without any allocation.
//
// Spectrum layout (size() floats): [DC, Nyquist, re1, im1, re2, im2, ...].
// All buffers passed to forward() and inverse() must be cache-line aligned.
class RealFft {
  public:
    // Multiples of 32 whose remaining factors are 2, 3 and 5.
    [[nodiscard]] static bool is_supported_size(std::size_t size) noexcept;
    [[nodiscard]] static std::size_t required_arena_bytes(std::size_t size) noexcept;

    // Returns false, leaving size() == 0, for unsupported sizes or an exhausted arena.
    [[nodiscard]] bool prepare(std::size_t size, PreallocatedArena& arena) noexcept;
    [[nodiscard]] std::size_t size() const noexcept AURA_RT_SAFE { return work_.size(); }

    // `time` and `spectrum` may alias. inverse(forward(x)) == x.
    void forward(std::span<const float> time, std::span<float> spectrum) noexcept AURA_RT_SAFE;
    void inverse(std::span<const float> spectrum, std::span<float> time) noexcept AURA_RT_SAFE;

  private:
    struct SetupDeleter {
        void operator()(PFFFT_Setup* setup) const noexcept;
    };
    std::unique_ptr<PFFFT_Setup, SetupDeleter> setup_;
    std::span<float> work_;
};

} // namespace aura::core
