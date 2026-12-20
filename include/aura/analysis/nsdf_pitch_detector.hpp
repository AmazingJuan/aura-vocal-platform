#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/core/newest_first_history.hpp"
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

// Where another source, such as the pitch verifier, heard the period to be. It only chooses between
// peaks that the detector measured itself.
struct PitchHint {
    double period_samples = 0.0;
    double weight = 0.0; // 0 = ignore, 1 = fully trusted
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
    [[nodiscard]] PitchEstimate estimate(const PitchHint& hint = {}) noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kStepsPerLag = 8;
    static constexpr std::size_t kMaxPending = 8; // Samples per correlation update

    struct PeakChoice {
        std::size_t lag = 0;         // 0 if there is no peak
        double voicing_height = 0.0; // Compared with kVoicingThreshold
    };

    void apply_pending_samples() noexcept AURA_RT_SAFE;
    void refresh_correlations() noexcept AURA_RT_SAFE;
    void compute_nsdf() noexcept AURA_RT_SAFE;
    [[nodiscard]] bool is_peak(std::size_t lag) const noexcept AURA_RT_SAFE;
    [[nodiscard]] PeakChoice select_peak(const PitchHint& hint) const noexcept AURA_RT_SAFE;
    // Highest peak near the hinted period, or 0.
    [[nodiscard]] std::size_t hinted_peak(double period,
                                          double min_height) const noexcept AURA_RT_SAFE;
    [[nodiscard]] double interpolate_peak(std::size_t lag) const noexcept AURA_RT_SAFE;
    [[nodiscard]] double peak_height(std::size_t lag) const noexcept AURA_RT_SAFE;
    [[nodiscard]] PitchEstimate refine_over_periods(double period) const noexcept AURA_RT_SAFE;

    core::NewestFirstHistory<float> history_;
    std::span<double> correlation_; // Running sum of x[n] * x[n - lag], without pending samples
    std::span<double> nsdf_;
    std::array<std::array<double, kInterpolationTaps>, 2 * kStepsPerLag + 1> interpolator_{};
    std::size_t window_ = 0;
    std::size_t refresh_lag_ = 0;
    std::size_t pending_ = 0; // Newest samples that correlation_ does not cover yet
};

} // namespace aura::analysis
