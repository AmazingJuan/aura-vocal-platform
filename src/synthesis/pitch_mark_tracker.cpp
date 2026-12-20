#include "aura/synthesis/pitch_mark_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace aura::synthesis {

namespace {

constexpr double kMaxF0Hz = 2200.0;
constexpr int kIterations = 2;
constexpr double kMaxPeriodChange = 0.04; // Per period, about 70 cents
constexpr double kMinSimilarity = 0.5;
constexpr double kMaxDisagreement = 0.06; // One semitone to the detector
constexpr double kPatienceSec = 0.030;    // The detector looks up to 25 ms into the past
constexpr double kMaxEpochF0Hz =
    280.0; // Above, closures jump between neighbouring pulses (ADR-008)
constexpr double kEpochSmoothing = 0.2;
constexpr double kEpochDeadZone = 0.15; // In periods

} // namespace

void PitchMarkTracker::prepare(double sample_rate_hz, double max_period) noexcept {
    min_period_ = sample_rate_hz / kMaxF0Hz;
    max_period_ = max_period;
    min_epoch_period_ = sample_rate_hz / kMaxEpochF0Hz;
    patience_samples_ = kPatienceSec * sample_rate_hz;
    reset();
}

void PitchMarkTracker::reset() noexcept AURA_RT_SAFE {
    detected_period_ = 0.0;
    period_ = 0.0;
    epoch_offset_ = 0.0;
    disagreement_samples_ = 0.0;
    has_mark_ = false;
    is_trusted_ = false;
}

void PitchMarkTracker::set_period(double period, bool is_trusted) noexcept AURA_RT_SAFE {
    if (!(period > 0.0)) {
        reset();
        return;
    }
    detected_period_ = std::clamp(period, min_period_, max_period_);
    is_trusted_ = is_trusted;
    if (period_ <= 0.0) {
        period_ = detected_period_;
    }
}

double PitchMarkTracker::mark_at_or_before(double time) const noexcept AURA_RT_SAFE {
    return mark_ + std::floor((time - mark_) / period_) * period_;
}

double PitchMarkTracker::observe_epoch(double time) noexcept AURA_RT_SAFE {
    if (!is_active() || !is_trusted_ || period_ < min_epoch_period_) {
        return 0.0;
    }
    if (!has_mark_) {
        mark_ = time;
        has_mark_ = true;
        return 0.0;
    }
    const double periods = (time - mark_) / period_;
    const double offset = periods - std::round(periods);
    // Differences wrap around, so closures on either side of half a period do not cancel out.
    const double change = offset - epoch_offset_;
    epoch_offset_ += kEpochSmoothing * (change - std::round(change));
    if (std::abs(epoch_offset_) < kEpochDeadZone) {
        return 0.0;
    }
    const double shift = epoch_offset_ * period_;
    epoch_offset_ = 0.0;
    mark_ += shift;
    return shift;
}

void PitchMarkTracker::advance(double newest_time, const float* low_band, std::size_t history_size,
                               const FractionalReader& reader) noexcept AURA_RT_SAFE {
    if (!is_active()) {
        return;
    }
    if (!has_mark_) {
        mark_ = newest_time - period_;
        has_mark_ = true;
    }
    const double reach = 0.5 * period_ + FractionalReader::kLookaheadSamples;
    if (newest_time < mark_ + period_ + reach) {
        return;
    }
    // After an old closure only the latest cycle is worth measuring.
    mark_ = std::max(mark_, mark_at_or_before(newest_time - reach) - period_);
    const double measured =
        measure_period(mark_ + period_, newest_time, low_band, history_size, reader);
    mark_ += measured > 0.0 ? measured : period_;
    if (!is_trusted_) {
        return;
    }
    if (measured > 0.0) {
        period_ = std::clamp(measured, min_period_, max_period_);
    }
    if (measured > 0.0 && std::abs(period_ / detected_period_ - 1.0) < kMaxDisagreement) {
        disagreement_samples_ = 0.0;
        return;
    }
    disagreement_samples_ += period_;
    if (disagreement_samples_ > patience_samples_) {
        period_ = detected_period_;
        disagreement_samples_ = 0.0;
    }
}

// Gauss-Newton on the lag that predicts the cycle around `center` from the one before it, up to a
// gain. Its fixed point is exact for a periodic signal, whatever the window length.
double
PitchMarkTracker::measure_period(double center, double newest_time, const float* low_band,
                                 std::size_t history_size,
                                 const FractionalReader& reader) const noexcept AURA_RT_SAFE {
    const double newest_age = std::ceil(newest_time - center - 0.5 * period_);
    const auto first = static_cast<std::size_t>(std::max(newest_age, 0.0));
    const auto count = static_cast<std::size_t>(std::ceil(period_));
    double lag = period_;
    double similarity = 0.0;
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        FractionalReader::Weights weights =
            reader.weights_at(static_cast<double>(first) + lag, history_size);
        if (!weights.is_inside || weights.newest == 0 ||
            weights.newest + count + FractionalReader::kTaps >= history_size) {
            return 0.0;
        }
        --weights.newest;
        double newer = static_cast<double>(FractionalReader::read(low_band, weights));
        ++weights.newest;
        double here = static_cast<double>(FractionalReader::read(low_band, weights));
        double cross = 0.0;
        double energy = 0.0;
        double past_energy = 0.0;
        double now_slope = 0.0;
        double past_slope = 0.0;
        double slope_energy = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            ++weights.newest;
            const auto older = static_cast<double>(FractionalReader::read(low_band, weights));
            const auto now = static_cast<double>(low_band[first + i]);
            const double slope = 0.5 * (newer - older);
            cross += now * here;
            energy += now * now;
            past_energy += here * here;
            now_slope += now * slope;
            past_slope += here * slope;
            slope_energy += slope * slope;
            newer = here;
            here = older;
        }
        const double scale = std::sqrt(energy * past_energy);
        if (!(cross > kMinSimilarity * scale) || !(slope_energy > 0.0)) {
            return 0.0;
        }
        similarity = cross / scale;
        const double gain = cross / past_energy;
        lag -= (now_slope - gain * past_slope) / (gain * slope_energy);
        if (!(std::abs(lag / period_ - 1.0) < kMaxPeriodChange)) {
            return 0.0;
        }
    }
    return similarity > kMinSimilarity ? lag : 0.0;
}

} // namespace aura::synthesis
