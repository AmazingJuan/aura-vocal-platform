#include "aura/analysis/zff_epoch_detector.hpp"

#include "aura/analysis/phonation_classifier.hpp"
#include "aura/core/sidechain_decimator.hpp"

#include <algorithm>
#include <cmath>

namespace aura::analysis {

namespace {

constexpr double kRateHz = core::SidechainDecimator::kOutputRateHz;
constexpr double kPoleDecayPerSec = 128.5; // Pole radius 0.992 at 16 kHz
constexpr double kDefaultPeriodSec = 0.008;
constexpr std::size_t kAdaptInterval = core::SidechainDecimator::kOutputRateHz / 200; // 5 ms
constexpr std::size_t kMinModelWindow = core::SidechainDecimator::kOutputRateHz / 100;
constexpr std::size_t kMaxModelWindow = core::SidechainDecimator::kOutputRateHz / 40;
constexpr double kSearchRadius = 0.4;     // In periods, around the zero crossing
constexpr double kMinSpacing = 0.5;       // In periods, between neighbouring epochs
constexpr double kEarlyAcceptance = 0.95; // Relative to the highest pulse of the last period
// Sidechain filter and AR(10) inverse together place the residual pulse this long after the
// closure, measured on the LF testbench.
constexpr double kPulseDelaySamples = 4.1;

std::size_t max_period(LatencyProfile profile) noexcept {
    return static_cast<std::size_t>(std::ceil(1.1 * kRateHz / min_f0_hz(profile)));
}

} // namespace

std::size_t ZffEpochDetector::required_arena_bytes(LatencyProfile profile) noexcept {
    const std::size_t period = max_period(profile);
    return core::NewestFirstHistory<float>::required_arena_bytes(kMaxModelWindow) +
           core::NewestFirstHistory<double>::required_arena_bytes(
               PhonationClassifier::required_history(period)) +
           2 * core::NewestFirstHistory<double>::required_arena_bytes(period + 4) +
           BurgArModel::required_arena_bytes(kMaxModelWindow);
}

bool ZffEpochDetector::prepare(LatencyProfile profile, core::PreallocatedArena& arena) noexcept {
    max_period_ = max_period(profile);
    pole_radius_ = std::exp(-kPoleDecayPerSec / kRateHz);
    bool ok = input_.prepare(kMaxModelWindow, arena);
    ok = residual_.prepare(PhonationClassifier::required_history(max_period_), arena) && ok;
    for (Trend& trend : trends_) {
        ok = trend.history.prepare(max_period_ + 4, arena) && ok;
    }
    ok = model_.prepare(kMaxModelWindow, arena) && ok;
    if (ok) {
        reset();
    }
    return ok;
}

void ZffEpochDetector::reset() noexcept AURA_RT_SAFE {
    input_.reset();
    residual_.reset();
    resonators_ = {};
    for (Trend& trend : trends_) {
        trend.history.reset();
        trend.sum = 0.0;
    }
    model_.reset();
    search_ = {};
    trend_window_ = std::min(static_cast<std::size_t>(kDefaultPeriodSec * kRateHz), max_period_);
    until_adapt_ = kAdaptInterval;
    previous_input_ = 0.0;
    previous_filtered_ = 0.0;
    last_time_ = 0.0;
    has_last_ = false;
    now_ = -1;
}

// Follows the pitch period and refits the vocal tract model. Summing the trend windows afresh also
// clears their accumulated rounding error.
void ZffEpochDetector::adapt(double period_samples) noexcept AURA_RT_SAFE {
    if (period_samples > 0.0) {
        trend_window_ =
            std::clamp(static_cast<std::size_t>(period_samples + 0.5), std::size_t{3}, max_period_);
    }
    for (Trend& trend : trends_) {
        trend.sum = 0.0;
        for (std::size_t n = 0; n < trend_window_; ++n) {
            trend.sum += trend.history.data()[n];
        }
    }
    model_.fit({input_.data(), std::clamp(2 * trend_window_, kMinModelWindow, kMaxModelWindow)});
}

double ZffEpochDetector::zero_frequency_filter(double sample) noexcept AURA_RT_SAFE {
    double value = sample - previous_input_;
    previous_input_ = sample;
    for (Resonator& state : resonators_) {
        value += 2.0 * pole_radius_ * state.y1 - pole_radius_ * pole_radius_ * state.y2;
        state = {value, state.y1};
    }
    for (Trend& trend : trends_) {
        trend.history.push(value);
        trend.sum += value - trend.history.data()[trend_window_];
        value -= trend.sum / static_cast<double>(trend_window_);
    }
    return value;
}

void ZffEpochDetector::examine(std::size_t age) noexcept AURA_RT_SAFE {
    const double* const residual = residual_.data();
    const double newer = residual[age - 1];
    const double peak = residual[age];
    const double older = residual[age + 1];
    if (peak <= search_.best_amplitude || peak < newer || peak <= older) {
        return;
    }
    const double curvature = older - 2.0 * peak + newer;
    const double offset = curvature < 0.0 ? 0.5 * (older - newer) / curvature : 0.0;
    search_.best_time = static_cast<double>(now_ - static_cast<int64_t>(age)) + offset;
    search_.best_amplitude = peak;
}

void ZffEpochDetector::begin_search(double crossing_time,
                                    double period_samples) noexcept AURA_RT_SAFE {
    double first = crossing_time - kSearchRadius * period_samples;
    if (has_last_) {
        first = std::max(first, last_time_ + kMinSpacing * period_samples);
    }
    search_ = {.active = true, .last_candidate = crossing_time + kSearchRadius * period_samples};
    const double oldest =
        std::clamp(static_cast<double>(now_) - first, 0.0, static_cast<double>(max_period_));
    // Measured on the residual itself: comparing with the previously chosen pulse instead would let
    // one wrong choice confirm the next.
    const auto period = std::min(static_cast<std::size_t>(period_samples + 1.0), max_period_);
    search_.reference_amplitude = *std::max_element(residual_.data(), residual_.data() + period);
    // Age 1 is left to the regular per-sample examination.
    for (auto age = static_cast<std::size_t>(oldest); age >= 2; --age) {
        examine(age);
    }
}

std::optional<GlottalEpoch> ZffEpochDetector::finish_search() noexcept AURA_RT_SAFE {
    const Search result = search_;
    search_ = {};
    if (result.best_amplitude <= 0.0) {
        return std::nullopt;
    }
    last_time_ = result.best_time;
    has_last_ = true;
    return GlottalEpoch{result.best_time - kPulseDelaySamples, result.best_amplitude};
}

std::optional<GlottalEpoch> ZffEpochDetector::process(float sample,
                                                      double period_samples) noexcept AURA_RT_SAFE {
    if (max_period_ == 0) {
        return std::nullopt;
    }
    ++now_;
    input_.push(sample);
    residual_.push(model_.residual(input_.data()));
    const double filtered = zero_frequency_filter(static_cast<double>(sample));
    const double previous = previous_filtered_;
    previous_filtered_ = filtered;
    if (--until_adapt_ == 0) {
        until_adapt_ = kAdaptInterval;
        adapt(period_samples);
    }
    if (period_samples <= 0.0) {
        search_ = {};
        has_last_ = false;
        return std::nullopt;
    }
    if (!search_.active && previous < 0.0 && filtered >= 0.0) {
        const double fraction = previous / (previous - filtered);
        begin_search(static_cast<double>(now_ - 1) + fraction, period_samples);
    }
    if (!search_.active) {
        return std::nullopt;
    }
    examine(1);
    // A pulse about as strong as the last period's highest needs no confirmation by later samples.
    const bool is_clear = search_.best_amplitude > 0.0 &&
                          search_.best_amplitude >= kEarlyAcceptance * search_.reference_amplitude;
    if (is_clear || static_cast<double>(now_ - 1) >= search_.last_candidate) {
        return finish_search();
    }
    return std::nullopt;
}

} // namespace aura::analysis
