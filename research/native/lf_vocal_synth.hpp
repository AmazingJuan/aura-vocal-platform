#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace aura::research {

inline constexpr std::size_t kNumFormants = 4;

// Pitch in cents relative to f0_hz is  100 * glide_st_per_sec * t + vibrato_depth_cents *
// sin(2 pi vibrato_rate_hz t), so F0(t) is known in closed form.
struct LfVocalSpec {
    double sample_rate_hz = 96000.0;
    double duration_sec = 1.0;
    double f0_hz = 220.0;
    double glide_st_per_sec = 0.0;
    double vibrato_rate_hz = 5.5;
    double vibrato_depth_cents = 0.0;
    double rd = 1.0;
    // M0 fry: cycles alternate between (1 + d) and (1 - d) nominal periods, and every second
    // closure is weaker by the factor (1 - amplitude_alternation).
    double period_doubling = 0.0;
    double amplitude_alternation = 0.0;
    double voicing_level = 1.0;    // 0 produces unvoiced, purely aspirated sound
    double aspiration_level = 0.0; // Noise amplitude relative to the closure peak
    // Formants move linearly from start to end.
    std::array<double, kNumFormants> formant_start_hz{700.0, 1220.0, 2600.0, 3500.0};
    std::array<double, kNumFormants> formant_end_hz{700.0, 1220.0, 2600.0, 3500.0};
    std::array<double, kNumFormants> bandwidth_hz{80.0, 90.0, 120.0, 180.0};
    uint32_t seed = 1;
};

struct LfVocal {
    std::vector<float> audio;         // Peak-normalised to 0.5
    std::vector<double> excitation;   // Glottal flow derivative plus aspiration, before the tract
    std::vector<double> f0_hz;        // Modal F0 per sample; 0 when unvoiced
    std::vector<double> formants_hz;  // Row-major [sample][formant]
    std::vector<double> gci_time_sec; // Glottal closure instants, not quantised to samples
    std::vector<double> gci_amplitude;
};

// Glottal pulse train driving a cascade of time-varying two-pole resonators (an all-pole tract).
// Returns nullopt if any parameter is out of range.
[[nodiscard]] std::optional<LfVocal> synthesize_lf_vocal(const LfVocalSpec& spec);

} // namespace aura::research
