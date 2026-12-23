#pragma once
#include "aura/core/types.hpp"
#include "aura/synthesis/fractional_reader.hpp"

#include <cstddef>

namespace aura::synthesis {

// Pitch marks one period apart. Each period is measured on the waveform itself, by least squares
// between neighbouring cycles, because PSOLA turns 0.01 samples of mark jitter into -60 dB of
// noise. Detected closures only place the marks within the period: they jitter by whole samples.
// Times are in host samples of the low band.
class PitchMarkTracker {
  public:
    void prepare(double sample_rate_hz, double max_period) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Detected period, or 0 when unvoiced. Without trust the period is held and the marks keep only
    // their phase lock to the waveform.
    void set_period(double period, bool is_trusted) noexcept AURA_RT_SAFE;
    // Returns how far the marks moved. The caller moves its grains along, which leaves the sound
    // unchanged and only recentres the windows on the closures.
    [[nodiscard]] double observe_epoch(double time) noexcept AURA_RT_SAFE;
    // `newest_time` is the time of low_band[0].
    void advance(double newest_time, const float* low_band, std::size_t history_size,
                 const FractionalReader& reader) noexcept AURA_RT_SAFE;

    [[nodiscard]] bool is_active() const noexcept AURA_RT_SAFE { return period_ > 0.0; }
    [[nodiscard]] double period() const noexcept AURA_RT_SAFE { return period_; }
    // Latest mark not after `time`, extrapolated if necessary.
    [[nodiscard]] double mark_at_or_before(double time) const noexcept AURA_RT_SAFE;

  private:
    // Returns 0 if the two cycles have too little in common.
    [[nodiscard]] double measure_period(double center, double newest_time, const float* low_band,
                                        std::size_t history_size,
                                        const FractionalReader& reader) const noexcept AURA_RT_SAFE;

    double min_period_ = 0.0;
    double max_period_ = 0.0;
    double min_epoch_period_ = 0.0;
    double detected_period_ = 0.0;
    double period_ = 0.0;
    double mark_ = 0.0; // Latest measured mark
    double epoch_offset_ = 0.0;
    double disagreement_samples_ = 0.0;
    double patience_samples_ = 0.0;
    bool has_mark_ = false;
    bool is_trusted_ = false;
};

} // namespace aura::synthesis
