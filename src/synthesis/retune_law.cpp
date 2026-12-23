#include "aura/synthesis/retune_law.hpp"

#include <algorithm>
#include <cmath>

namespace aura::synthesis {

namespace {

constexpr double kMaxRetuneSec = 0.4;
constexpr double kTightSnapSec = 0.005;  // HybridModernPop never corrects more slowly
constexpr double kTransitionSec = 0.1;   // Glide between notes at full transition scoop
constexpr double kGlideVelocity = 250.0; // Cents per second that count as halfway to a glide
constexpr double kGlideSlowdown = 20.0;
constexpr double kSustainSlowdown = 8.0;
constexpr double kSustainDelaySec = 0.15;
constexpr double kSustainRampSec = 0.35;
constexpr double kFryReleaseSec = 0.010;
constexpr double kNoteGapSec = 0.020; // As long as the vibrato filter keeps its state
constexpr double kMaxShiftCents = 1200.0;

double fraction(float percent, double limit) noexcept {
    return std::isfinite(percent) ? std::clamp(static_cast<double>(percent) / 100.0, 0.0, limit)
                                  : 0.0;
}

double retune_sec(const RetuneParameters& parameters) noexcept {
    const double seconds =
        std::isfinite(parameters.retune_speed_ms)
            ? std::clamp(1.0e-3 * static_cast<double>(parameters.retune_speed_ms), 0.0,
                         kMaxRetuneSec)
            : 0.0;
    return parameters.character == CharacterMode::HybridModernPop ? std::min(seconds, kTightSnapSec)
                                                                  : seconds;
}

bool has_midi_target(const RetuneParameters& parameters) noexcept {
    return parameters.midi_target_override && std::isfinite(parameters.midi_target_cents);
}

// Share of the remaining way that one hop covers.
double smoothing_step(double hop_sec, double time_constant_sec) noexcept {
    return time_constant_sec > 0.0 ? 1.0 - std::exp(-hop_sec / time_constant_sec) : 1.0;
}

} // namespace

void RetuneLaw::prepare(double hop_sec) noexcept {
    hop_sec_ = hop_sec;
    quantizer_.prepare(hop_sec);
    reset();
}

void RetuneLaw::reset() noexcept AURA_RT_SAFE {
    quantizer_.reset();
    correction_cents_ = 0.0;
    target_cents_ = 0.0;
    line_cents_ = 0.0;
    held_sec_ = 0.0;
    unvoiced_hops_ = 0;
    is_undecided_ = false;
    is_singing_ = false;
}

double RetuneLaw::time_constant_sec(const RetuneParameters& parameters,
                                    double velocity) const noexcept AURA_RT_SAFE {
    const double speed = velocity / kGlideVelocity;
    const double glide = speed * speed / (1.0 + speed * speed);
    const double sustain = std::clamp((held_sec_ - kSustainDelaySec) / kSustainRampSec, 0.0, 1.0);
    return retune_sec(parameters) *
           (1.0 + kGlideSlowdown * fraction(parameters.transition_scoop_pct, 1.0) * glide +
            kSustainSlowdown * fraction(parameters.humanize_pct, 1.0) * sustain);
}

void RetuneLaw::follow_target(double target, double carrier,
                              const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    const bool is_same_note = std::abs(target - target_cents_) < 1.0;
    const bool was_undecided = is_undecided_;
    is_undecided_ = !has_midi_target(parameters) && quantizer_.is_undecided();
    const bool has_note = has_midi_target(parameters) || quantizer_.has_note();
    if (!is_singing_ || !has_note) {
        line_cents_ = target; // Nothing to glide from, or nothing to correct
    } else if (!is_same_note || (was_undecided && !is_undecided_)) {
        line_cents_ = carrier + correction_cents_; // The pitch being heard
    }
    held_sec_ = is_same_note ? held_sec_ + hop_sec_ : 0.0;
    target_cents_ = target;
    // Retune times below the fastest pop setting lead to the hard snap: at zero, notes jump.
    const double softness = std::min(retune_sec(parameters) / kTightSnapSec, 1.0);
    const double glide_sec =
        kTransitionSec * softness * fraction(parameters.transition_scoop_pct, 1.0);
    line_cents_ += smoothing_step(hop_sec_, glide_sec) * (target - line_cents_);
}

double RetuneLaw::update(const SungPitch& sung,
                         const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    if (!sung.is_voiced) {
        if (++unvoiced_hops_ * hop_sec_ > kNoteGapSec && is_singing_) {
            reset(); // The next note starts uncorrected, as it was sung
        }
        return correction_cents_;
    }
    unvoiced_hops_ = 0;
    const double carrier = sung.vibrato.carrier_cents;
    const double target = has_midi_target(parameters)
                              ? static_cast<double>(parameters.midi_target_cents)
                              : quantizer_.quantize(parameters.scale, carrier);
    follow_target(target, carrier, parameters);
    is_singing_ = true;

    const bool is_classic =
        parameters.character == CharacterMode::ClassicGlottalSnap || !parameters.preserve_formants;
    const bool is_resting = parameters.protect_vocal_fry && !is_classic &&
                            sung.phonation == core::PhonationState::VocalFryM0;
    const double goal =
        is_resting ? 0.0 : std::clamp(line_cents_ - carrier, -kMaxShiftCents, kMaxShiftCents);
    const double seconds =
        is_resting ? kFryReleaseSec
                   : time_constant_sec(parameters, sung.vibrato.carrier_velocity_cents_per_sec);
    if (!is_undecided_ || is_resting) {
        correction_cents_ += smoothing_step(hop_sec_, seconds) * (goal - correction_cents_);
    }

    const double depth = is_resting ? 1.0 : fraction(parameters.vibrato_depth_pct, 2.0);
    return std::clamp(correction_cents_ + (depth - 1.0) * sung.vibrato.vibrato_cents,
                      -kMaxShiftCents, kMaxShiftCents);
}

} // namespace aura::synthesis
