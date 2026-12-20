#pragma once
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::synthesis {

// Reads a newest-first history between its samples with an 8-tap Kaiser-windowed sinc.
class FractionalReader {
  public:
    static constexpr std::size_t kTaps = 8;
    // A position must be at least this much older than the newest sample.
    static constexpr double kLookaheadSamples = kTaps / 2;

    struct Weights {
        std::array<float, kTaps> taps{};
        std::size_t newest = 0; // Index of the first tap in the history
        bool is_inside = false;
    };

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;

    // `age` counts samples back from the newest one. Outside of the history reads return 0.
    [[nodiscard]] Weights weights_at(double age,
                                     std::size_t history_size) const noexcept AURA_RT_SAFE;
    [[nodiscard]] static float read(const float* newest_first,
                                    const Weights& weights) noexcept AURA_RT_SAFE {
        if (!weights.is_inside) {
            return 0.0F;
        }
        const float* const x = newest_first + weights.newest;
        std::array<float, kTaps> products{};
        for (std::size_t k = 0; k < kTaps; ++k) {
            products[k] = weights.taps[k] * x[k];
        }
        return ((products[0] + products[7]) + (products[1] + products[6])) +
               ((products[2] + products[5]) + (products[3] + products[4]));
    }

  private:
    static constexpr std::size_t kPhases = 512;
    std::span<float> table_; // [phase][tap]
};

} // namespace aura::synthesis
