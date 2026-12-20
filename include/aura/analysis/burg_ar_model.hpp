#pragma once
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::analysis {

// AR(10) model fitted with Burg's lattice recursion, which always yields a stable predictor. Its
// prediction residual removes the vocal tract and exposes glottal closures as isolated pulses.
class BurgArModel {
  public:
    static constexpr std::size_t kOrder = 10;

    [[nodiscard]] static std::size_t required_arena_bytes(std::size_t max_window) noexcept;
    [[nodiscard]] bool prepare(std::size_t max_window, core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // The window may run in either time direction: Burg's method is symmetric under time reversal.
    // Needs kOrder < window.size() <= max_window; other sizes keep the previous model.
    void fit(std::span<const float> window) noexcept AURA_RT_SAFE;

    // Prediction error of newest_first[0] given the kOrder values after it.
    [[nodiscard]] double residual(const float* newest_first) const noexcept AURA_RT_SAFE;

    // a[0] = 1; the model is x[n] = -sum(a[k] * x[n - k]) + e[n].
    [[nodiscard]] const std::array<double, kOrder + 1>& coefficients() const noexcept AURA_RT_SAFE {
        return coefficients_;
    }

  private:
    std::span<double> forward_;
    std::span<double> backward_;
    std::array<double, kOrder + 1> coefficients_{1.0};
};

} // namespace aura::analysis
