#pragma once
#include "aura/analysis/nsdf_pitch_detector.hpp"
#include "aura/core/types.hpp"

#include <cstddef>

namespace aura::analysis {

struct Phonation {
    core::PhonationState state = core::PhonationState::Silence;
    double period_doubling_idx = 0.0;
};

// Tells vocal fry from modal voice and labels unvoiced hops (docs/03 section 1.2.B). In fry every
// second glottal cycle differs, so the pitch detector reports two cycles as one period. The second
// closure then shows as a strong residual pulse in the middle of that period.
class PhonationClassifier {
  public:
    // Longest residual history that classify() reads, for a given longest period.
    [[nodiscard]] static constexpr std::size_t required_history(std::size_t max_period) noexcept {
        return max_period + (max_period * 3 + 3) / 4 + 2;
    }

    void reset() noexcept AURA_RT_SAFE { *this = {}; }

    // One hop. `residual` is newest first and holds required_history() values. In fry, `pitch` is
    // corrected from the doubled period to the modal one.
    [[nodiscard]] Phonation classify(double mean_square, const double* residual,
                                     PitchEstimate& pitch) noexcept AURA_RT_SAFE;

  private:
    void observe_cycle(const double* residual, std::size_t period) noexcept AURA_RT_SAFE;
    [[nodiscard]] core::PhonationState classify_unvoiced(double mean_square) noexcept AURA_RT_SAFE;

    double pulse_ratio_ = 0.0; // Smoothed height of the middle pulse relative to the main one
    double doubling_idx_ = 0.0;
    double samples_until_cycle_ = 0.0;
    double background_ = 0.0; // Slow mean square, the level that a plosive burst stands out from
    int burst_hops_ = 0;
    bool was_voiced_ = false;
    bool is_fry_ = false;
};

} // namespace aura::analysis
