#pragma once
#include "aura/core/rt_annotations.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace aura::synthesis {

// The notes that pitch may be corrected to. Equal divisions of the octave, up to 36, each with its
// own offset.
struct ScaleMask {
    uint64_t active_degrees_mask = 0xFFF; // Bit k: k divisions above the root. Chromatic default
    uint8_t degrees_per_octave = 12;
    uint8_t root_key = 0; // 0 = C .. 11 = B
    float concert_a4_hz = 440.0F;
    std::array<float, 36> degree_cent_offsets{};
};

struct ScalePreset {
    std::string_view name;
    uint64_t active_degrees_mask;
};
inline constexpr std::array kScalePresets{ScalePreset{"Chromatic", 0xFFF},
                                          ScalePreset{"Major", 0xAB5},
                                          ScalePreset{"Minor", 0x5AD},
                                          ScalePreset{"Harmonic Minor", 0x9AD},
                                          ScalePreset{"Melodic Minor", 0xAAD},
                                          ScalePreset{"Dorian", 0x6AD},
                                          ScalePreset{"Mixolydian", 0x6B5},
                                          ScalePreset{"Major Pentatonic", 0x295},
                                          ScalePreset{"Minor Pentatonic", 0x4A9},
                                          ScalePreset{"Blues", 0x4E9}};

inline constexpr std::array<std::string_view, 12> kKeyNames{"C",  "C#", "D",  "D#", "E",  "F",
                                                            "F#", "G",  "G#", "A",  "A#", "B"};

// Distance of the concert pitch from 440 Hz. Pitches here are in cents relative to A4 = 440 Hz.
[[nodiscard]] double concert_offset_cents(float concert_a4_hz) noexcept AURA_RT_SAFE;

// Nearest scale note with hysteresis: a pitch halfway between two notes must not flicker.
class ScaleQuantizer {
  public:
    // How much nearer than the current note another one must be to replace it.
    static constexpr double kHysteresisCents = 20.0;

    void reset() noexcept AURA_RT_SAFE { has_note_ = false; }
    // Returns `pitch_cents` itself when the scale holds no note.
    [[nodiscard]] double quantize(const ScaleMask& scale, double pitch_cents) noexcept AURA_RT_SAFE;

  private:
    double note_cents_ = 0.0;
    bool has_note_ = false;
};

} // namespace aura::synthesis

namespace aura {
using synthesis::ScaleMask;
} // namespace aura
