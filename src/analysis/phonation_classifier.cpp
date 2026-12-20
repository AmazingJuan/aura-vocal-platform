#include "aura/analysis/phonation_classifier.hpp"

#include "aura/core/sidechain_decimator.hpp"

#include <algorithm>
#include <cmath>

namespace aura::analysis {

namespace {

constexpr double kRateHz = core::SidechainDecimator::kOutputRateHz;
constexpr double kHopSamples = kRateHz / 2000.0;
// Formant ringing can fill the middle of shorter periods, and doubled cycles are not that short.
constexpr double kMaxDoubledRateHz = 110.0;
constexpr double kEnterRatio = 0.7;
constexpr double kLeaveRatio = 0.6;
constexpr double kCycleSmoothing = 0.3;
constexpr double kAmplitudeWeight = 0.5;      // lambda_a of the period-doubling index
constexpr double kSilencePower = 1.0e-7;      // -70 dBFS
constexpr double kBurstRatio = 16.0;          // 12 dB above the background
constexpr int kBurstHops = 20;                // 10 ms
constexpr double kBackgroundSmoothing = 0.02; // 25 ms

} // namespace

void PhonationClassifier::observe_cycle(const double* residual,
                                        std::size_t period) noexcept AURA_RT_SAFE {
    const double* const main = std::max_element(residual, residual + period);
    const double* const first = main + period / 4;
    const double* const last = main + period * 3 / 4;
    const double* const middle = std::max_element(first, last + 1);
    // The edge of the range is a slope of the main pulse or of the next one, not a pulse.
    const bool is_pulse = middle != first && middle != last;
    const double ratio = is_pulse && *main > 0.0 ? std::clamp(*middle / *main, 0.0, 1.0) : 0.0;
    pulse_ratio_ = was_voiced_ ? pulse_ratio_ + kCycleSmoothing * (ratio - pulse_ratio_) : ratio;

    const double interval = static_cast<double>(middle - main);
    const double length = static_cast<double>(period);
    const double timing = std::abs(2.0 * interval - length) / length;
    doubling_idx_ = timing + kAmplitudeWeight * (1.0 - ratio) / (1.0 + ratio);
}

core::PhonationState
PhonationClassifier::classify_unvoiced(double mean_square) noexcept AURA_RT_SAFE {
    if (mean_square < kSilencePower) {
        burst_hops_ = 0;
        return core::PhonationState::Silence;
    }
    if (mean_square > kBurstRatio * std::max(background_, kSilencePower)) {
        burst_hops_ = std::min(burst_hops_ + 1, kBurstHops + 1);
    } else {
        burst_hops_ = 0;
    }
    return burst_hops_ > 0 && burst_hops_ <= kBurstHops ? core::PhonationState::Plosive
                                                        : core::PhonationState::Unvoiced;
}

Phonation PhonationClassifier::classify(double mean_square, const double* residual,
                                        PitchEstimate& pitch) noexcept AURA_RT_SAFE {
    Phonation result;
    if (pitch.f0_hz <= 0.0) {
        result.state = classify_unvoiced(mean_square);
        was_voiced_ = false;
        is_fry_ = false;
    } else {
        burst_hops_ = 0;
        if (pitch.f0_hz > kMaxDoubledRateHz) {
            is_fry_ = false;
            was_voiced_ = false; // The next long period starts a fresh average
        } else {
            samples_until_cycle_ -= kHopSamples;
            if (!was_voiced_ || samples_until_cycle_ <= 0.0) {
                observe_cycle(residual, static_cast<std::size_t>(pitch.period_samples + 0.5));
                samples_until_cycle_ = pitch.period_samples;
                was_voiced_ = true;
            }
            is_fry_ = pulse_ratio_ >= (is_fry_ ? kLeaveRatio : kEnterRatio);
        }
        result.state =
            is_fry_ ? core::PhonationState::VocalFryM0 : core::PhonationState::ModalVoice;
        if (is_fry_) {
            result.period_doubling_idx = doubling_idx_;
            pitch.period_samples *= 0.5;
            pitch.f0_hz *= 2.0;
        }
    }
    // A burst must not raise the level that it is compared with.
    if (result.state != core::PhonationState::Plosive) {
        background_ += kBackgroundSmoothing * (mean_square - background_);
    }
    return result;
}

} // namespace aura::analysis
