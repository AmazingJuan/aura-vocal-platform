#pragma once
#include "aura/analysis/vibrato_ekf.hpp"
#include "aura/core/types.hpp"
#include "aura/synthesis/glottal_psola.hpp"
#include "aura/synthesis/scale_quantizer.hpp"

#include <cstdint>

namespace aura::synthesis {

struct RetuneParameters {
    ScaleMask scale{};
    CharacterMode character = CharacterMode::OrganicSourceFilter;
    float retune_speed_ms = 15.0F;      // [0, 400] time constant of the correction
    float transition_scoop_pct = 35.0F; // [0, 100] keeps glides between and into notes
    float humanize_pct = 20.0F;         // [0, 100] relaxes sustained notes
    float vibrato_depth_pct = 100.0F;   // [0, 200] of the vibrato that was sung
    float formant_shift_st = 0.0F;      // [-12, +12]
    float throat_length_pct = 100.0F;   // [70, 140]
    bool preserve_formants = true;
    bool protect_vocal_fry = true;
    bool sidechain_bleed_filter = false;
    bool midi_target_override = false;
    float midi_target_cents = 0.0F; // Relative to A4 = 440 Hz
    float dry_wet_mix = 1.0F;       // 0 is the delayed input
};

// One hop of the analysis, as far as the retune law needs it.
struct SungPitch {
    analysis::VibratoState vibrato;
    core::PhonationState phonation = core::PhonationState::Silence;
    bool is_voiced = false;
};

// Decides how far to shift each hop (docs/03 section 1.2.C, ADR-013). The correction moves the
// carrier towards its scale note and scales the vibrato, but never touches what lies between them:
// without correction the shift is exactly zero. While a note change is in
// doubt the shift rests, so the voice moves as it was sung; the line that the carrier follows then
// glides from the pitch being heard to the new note (ADR-015).
class RetuneLaw {
  public:
    void prepare(double hop_sec) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Returns the pitch shift in cents.
    [[nodiscard]] double update(const SungPitch& sung,
                                const RetuneParameters& parameters) noexcept AURA_RT_SAFE;

    // The note that the latest voiced hop was pulled towards.
    [[nodiscard]] double target_cents() const noexcept AURA_RT_SAFE { return target_cents_; }

  private:
    // Moves the line towards `target`.
    void follow_target(double target, double carrier,
                       const RetuneParameters& parameters) noexcept AURA_RT_SAFE;
    [[nodiscard]] double time_constant_sec(const RetuneParameters& parameters,
                                           double velocity) const noexcept AURA_RT_SAFE;

    ScaleQuantizer quantizer_;
    double hop_sec_ = 0.0005;
    double correction_cents_ = 0.0;
    double target_cents_ = 0.0;
    double line_cents_ = 0.0; // Glides from one target to the next
    double held_sec_ = 0.0;   // Since the target last changed
    int unvoiced_hops_ = 0;
    bool is_undecided_ = false; // The pitch is between two notes; the shift rests
    bool is_singing_ = false;
};

} // namespace aura::synthesis

namespace aura {
using synthesis::CharacterMode;
using synthesis::RetuneParameters;
} // namespace aura
