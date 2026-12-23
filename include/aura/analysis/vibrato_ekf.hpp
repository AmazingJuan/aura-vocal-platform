#pragma once
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>

namespace aura::analysis {

struct VibratoState {
    double carrier_cents = 0.0;
    double carrier_velocity_cents_per_sec = 0.0;
    double vibrato_cents = 0.0;
    double vibrato_rate_hz = 0.0;
};

// Extended Kalman filter that splits pitch into a note carrier and a 4..8.2 Hz vibrato oscillator
// without lookahead (docs/03 section 1.2.C). Note changes are recognised by a run of innovations of
// one sign and assigned to the carrier; otherwise they would ring in the oscillator.
class VibratoEkf {
  public:
    static constexpr double kMinRateHz = 4.0;
    static constexpr double kMaxRateHz = 8.2;

    void prepare(double hop_sec) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // One voiced hop. `confidence` in 0..1 scales the measurement noise. The first call after
    // reset() starts a new note at `pitch_cents`. The result is extrapolated by `delay_sec`, the
    // age of the measurement, so that it describes the present.
    VibratoState update(double pitch_cents, double confidence,
                        double delay_sec) noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kStates = 5; // Carrier, its velocity, vibrato pair, angular rate
    using Vector = std::array<double, kStates>;
    using Matrix = std::array<Vector, kStates>;

    void start(double pitch_cents) noexcept AURA_RT_SAFE;
    void predict() noexcept AURA_RT_SAFE;
    void detect_note_change(double innovation, double variance) noexcept AURA_RT_SAFE;
    void correct(double innovation, double noise) noexcept AURA_RT_SAFE;
    // Variance of carrier + vibrato, the part of the state that the measurement sees.
    [[nodiscard]] double predicted_variance() const noexcept AURA_RT_SAFE;

    Vector x_{};
    Matrix p_{};
    double hop_sec_ = 0.0005;
    double velocity_decay_ = 1.0;
    double noise_smoothing_ = 0.0;
    double noise_ = 0.0;
    double previous_innovation_ = 0.0;
    double rising_ = 0.0;
    double falling_ = 0.0;
    bool is_running_ = false;
};

} // namespace aura::analysis
