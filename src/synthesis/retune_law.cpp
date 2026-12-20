#include "aura/synthesis/retune_law.hpp"

#include <algorithm>
#include <cmath>

namespace aura::synthesis {

namespace {

constexpr double kMaxRetuneSec = 0.4;
constexpr double kTightSnapSec = 0.005;  // HybridModernPop never corrects more slowly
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

} // namespace

void RetuneLaw::prepare(double hop_sec) noexcept {
    hop_sec_ = hop_sec;
    reset();
}

void RetuneLaw::reset() noexcept AURA_RT_SAFE {
    quantizer_.reset();
    correction_cents_ = 0.0;
    target_cents_ = 0.0;
    held_sec_ = 0.0;
    unvoiced_hops_ = 0;
    is_singing_ = false;
}

double RetuneLaw::time_constant_sec(const RetuneParameters& parameters,
                                    double velocity) const noexcept AURA_RT_SAFE {
    double seconds = std::isfinite(parameters.retune_speed_ms)
                         ? std::clamp(1.0e-3 * static_cast<double>(parameters.retune_speed_ms), 0.0,
                                      kMaxRetuneSec)
                         : 0.0;
    if (parameters.character == CharacterMode::HybridModernPop) {
        seconds = std::min(seconds, kTightSnapSec);
    }
    const double speed = velocity / kGlideVelocity;
    const double glide = speed * speed / (1.0 + speed * speed);
    const double sustain = std::clamp((held_sec_ - kSustainDelaySec) / kSustainRampSec, 0.0, 1.0);
    return seconds *
           (1.0 + kGlideSlowdown * fraction(parameters.transition_scoop_pct, 1.0) * glide +
            kSustainSlowdown * fraction(parameters.humanize_pct, 1.0) * sustain);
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
    is_singing_ = true;
    const double carrier = sung.vibrato.carrier_cents;
    const double midi = static_cast<double>(parameters.midi_target_cents);
    const double target = parameters.midi_target_override && std::isfinite(midi)
                              ? midi
                              : quantizer_.quantize(parameters.scale, carrier);
    held_sec_ = std::abs(target - target_cents_) < 1.0 ? held_sec_ + hop_sec_ : 0.0;
    target_cents_ = target;

    const bool is_classic =
        parameters.character == CharacterMode::ClassicGlottalSnap || !parameters.preserve_formants;
    const bool is_resting = parameters.protect_vocal_fry && !is_classic &&
                            sung.phonation == core::PhonationState::VocalFryM0;
    const double goal =
        is_resting ? 0.0 : std::clamp(target - carrier, -kMaxShiftCents, kMaxShiftCents);
    const double seconds =
        is_resting ? kFryReleaseSec
                   : time_constant_sec(parameters, sung.vibrato.carrier_velocity_cents_per_sec);
    const double step = seconds > 0.0 ? 1.0 - std::exp(-hop_sec_ / seconds) : 1.0;
    correction_cents_ += step * (goal - correction_cents_);

    const double depth = is_resting ? 1.0 : fraction(parameters.vibrato_depth_pct, 2.0);
    return std::clamp(correction_cents_ + (depth - 1.0) * sung.vibrato.vibrato_cents,
                      -kMaxShiftCents, kMaxShiftCents);
}

} // namespace aura::synthesis
