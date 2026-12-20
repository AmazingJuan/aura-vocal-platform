#include "aura/synthesis/scale_quantizer.hpp"

#include <algorithm>
#include <cmath>

namespace aura::synthesis {

namespace {

constexpr double kOctaveCents = 1200.0;
constexpr double kSameNoteCents = 0.5; // The current note still exists in an edited scale
constexpr float kMinConcertHz = 400.0F;
constexpr float kMaxConcertHz = 480.0F;

} // namespace

double concert_offset_cents(float concert_a4_hz) noexcept AURA_RT_SAFE {
    if (!std::isfinite(concert_a4_hz) || concert_a4_hz == 440.0F) {
        return 0.0;
    }
    const float hz = std::clamp(concert_a4_hz, kMinConcertHz, kMaxConcertHz);
    return kOctaveCents * std::log2(static_cast<double>(hz) / 440.0);
}

double ScaleQuantizer::quantize(const ScaleMask& scale, double pitch_cents) noexcept AURA_RT_SAFE {
    const std::size_t degrees =
        std::clamp<std::size_t>(scale.degrees_per_octave, 1, scale.degree_cent_offsets.size());
    const double root_cents = 100.0 * (static_cast<double>(scale.root_key % 12) - 9.0) +
                              concert_offset_cents(scale.concert_a4_hz);
    double best = pitch_cents;
    double best_distance = kOctaveCents;
    double held_distance = kOctaveCents;
    double held = note_cents_;
    for (std::size_t degree = 0; degree < degrees; ++degree) {
        if ((scale.active_degrees_mask >> degree & 1U) == 0) {
            continue;
        }
        const double offset = static_cast<double>(scale.degree_cent_offsets[degree]);
        const double above_root =
            root_cents + (std::isfinite(offset) ? offset : 0.0) +
            kOctaveCents * static_cast<double>(degree) / static_cast<double>(degrees);
        const auto in_octave_near = [above_root](double cents) {
            return above_root + kOctaveCents * std::round((cents - above_root) / kOctaveCents);
        };
        const double note = in_octave_near(pitch_cents);
        const double distance = std::abs(note - pitch_cents);
        if (distance < best_distance) {
            best = note;
            best_distance = distance;
        }
        const double same = in_octave_near(note_cents_);
        if (has_note_ && std::abs(same - note_cents_) < kSameNoteCents) {
            held = same;
            held_distance = std::abs(same - pitch_cents);
        }
    }
    if (best_distance >= kOctaveCents) {
        has_note_ = false;
        return pitch_cents;
    }
    note_cents_ = held_distance < best_distance + kHysteresisCents ? held : best;
    has_note_ = true;
    return note_cents_;
}

} // namespace aura::synthesis
