#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/analysis/newest_first_history.hpp"
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::analysis {

struct PitchEstimate {
    double period_samples = 0.0; // At the 16 kHz analysis rate; 0 when unvoiced
    double f0_hz = 0.0;          // 0 when unvoiced
    double confidence = 0.0;     // NSDF peak height, 0..1
    double delay_samples = 0.0;  // Age of the instant that the estimate describes
};

// Normalised square difference pitch detector on the 16 kHz sidechain. The correlation window is
// one period of the profile's pitch floor and holds measured samples only (ADR-008).
class NsdfPitchDetector {
  public:
    static constexpr double kMaxF0Hz = 2100.0;
    static constexpr double kVoicingThreshold = 0.6;
    static constexpr std::size_t kInterpolationTaps = 16;

    [[nodiscard]] static std::size_t required_arena_bytes(LatencyProfile profile) noexcept;
    [[nodiscard]] bool prepare(LatencyProfile profile, core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    void push(float sample) noexcept AURA_RT_SAFE;
    [[nodiscard]] PitchEstimate estimate() noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kStepsPerLag = 8;

    void refresh_correlations() noexcept AURA_RT_SAFE;
    void compute_nsdf() noexcept AURA_RT_SAFE;
    [[nodiscard]] std::size_t first_strong_peak() const noexcept AURA_RT_SAFE;
    [[nodiscard]] double interpolate_peak(std::size_t lag) const noexcept AURA_RT_SAFE;
    [[nodiscard]] double peak_height(std::size_t lag) const noexcept AURA_RT_SAFE;
    [[nodiscard]] PitchEstimate refine_over_periods(double period) const noexcept AURA_RT_SAFE;

    NewestFirstHistory<float> history_;
    std::span<double> correlation_; // Running sum of x[n] * x[n - lag] over the window
    std::span<double> nsdf_;
    std::array<std::array<double, kInterpolationTaps>, 2 * kStepsPerLag + 1> interpolator_{};
    std::size_t window_ = 0;
    std::size_t refresh_lag_ = 0;
};

} // namespace aura::analysis
