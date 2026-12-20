#pragma once
#include <cmath>
#include <cstdint>

namespace aura::analysis {

// What the pitch verifier heard, posted from its worker to the audio thread.
struct NeuralPitchPrior {
    int64_t reference_sample_pos = 0; // The 16 kHz sidechain sample that the answer describes
    float f0_prior_hz = 0.0F;
    float voicing_prob = 0.0F; // Modal voice or fry
    float octave_up_prob = 0.0F;
    float octave_down_prob = 0.0F;
};

// Influence of a prior on the pitch decision, 0..1. A worker that keeps up delivers answers up to
// 46 ms old: half a 64 ms window, an 8 ms hop, the polling period and one host block. Beyond that
// the influence decays with a time constant of 25 ms, so a starved worker is soon ignored.
[[nodiscard]] inline double prior_weight(const NeuralPitchPrior& prior,
                                         int64_t now_sample_pos) noexcept {
    constexpr double kSamplesPerMs = 16.0;
    constexpr double kFreshMs = 46.0;
    constexpr double kDecayMs = 25.0;
    if (prior.f0_prior_hz <= 0.0F) {
        return 0.0;
    }
    const double age_ms =
        static_cast<double>(now_sample_pos - prior.reference_sample_pos) / kSamplesPerMs;
    const double certainty =
        static_cast<double>(prior.voicing_prob) *
        (1.0 - static_cast<double>(prior.octave_up_prob + prior.octave_down_prob));
    return certainty * std::exp(-std::fmax(age_ms - kFreshMs, 0.0) / kDecayMs);
}

} // namespace aura::analysis
