#include "aura/analysis/nsdf_pitch_detector.hpp"

#include "aura/core/sidechain_decimator.hpp"
#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::analysis {

namespace {

constexpr double kRateHz = core::SidechainDecimator::kOutputRateHz;
constexpr double kFloorMargin = 1.06; // One semitone below the pitch floor is still searched
constexpr double kMinPeriod = kRateHz / (kFloorMargin * NsdfPitchDetector::kMaxF0Hz);
constexpr auto kMinLag = static_cast<std::size_t>(kRateHz / NsdfPitchDetector::kMaxF0Hz);
constexpr double kMinSampledHeight = 0.4; // Lower samples cannot belong to a voiced peak
// The first peak within a margin of the highest one wins. The margin grows with the aperiodicity of
// the signal: in a clean voice even a small deficit marks a formant on the second harmonic rather
// than the period, while in a breathy voice noise alone separates the peaks that much.
constexpr double kMinPeakMargin = 0.02;
constexpr double kMarginPerAperiodicity = 3.0;
constexpr double kMaxPeakMargin = 0.2;
// A hint may pick a peak that is lower than the highest one by this much. It is about 40 ms old, so
// the voice may have moved since, but never by as much as the octaves and fifths it tells apart.
constexpr double kHintedPeakMargin = 0.3;
constexpr double kHintRange = 1.26; // Four semitones either way
constexpr double kMinHintWeight = 0.5;
constexpr std::size_t kMaxPeriods = 16;    // Longest multiple used to refine the period
constexpr std::size_t kLagsPerRefresh = 2; // Every lag is renewed within 0.1 s
constexpr double kSilencePower = 1.0e-12;  // Mean square of -120 dBFS

// Lags beyond the window that peak interpolation at the window's end reaches.
constexpr std::size_t kExtraLags = NsdfPitchDetector::kInterpolationTaps / 2 + 1;

std::size_t max_lag(LatencyProfile profile) noexcept {
    return static_cast<std::size_t>(std::ceil(kFloorMargin * kRateHz / min_f0_hz(profile)));
}

// Window, longest delay and the outgoing samples of one correlation update.
std::size_t history_size(std::size_t window, std::size_t max_pending) noexcept {
    return 2 * window + kExtraLags + max_pending;
}

} // namespace

std::size_t NsdfPitchDetector::required_arena_bytes(LatencyProfile profile) noexcept {
    const std::size_t window = max_lag(profile);
    return core::NewestFirstHistory<float>::required_arena_bytes(
               history_size(window, kMaxPending)) +
           2 * core::PreallocatedArena::span_bytes<double>(window + kExtraLags);
}

bool NsdfPitchDetector::prepare(LatencyProfile profile, core::PreallocatedArena& arena) noexcept {
    window_ = max_lag(profile);
    const bool has_history = history_.prepare(history_size(window_, kMaxPending), arena);
    correlation_ = arena.allocate_span<double>(window_ + kExtraLags);
    nsdf_ = arena.allocate_span<double>(window_ + kExtraLags);
    refresh_lag_ = 0;
    pending_ = 0;
    core::initialize_simd_dispatch();

    // Hann-windowed sinc, one row per fractional lag in (-1, 1).
    for (std::size_t row = 0; row < interpolator_.size(); ++row) {
        const double fraction = static_cast<double>(row) / kStepsPerLag - 1.0;
        for (std::size_t k = 0; k < kInterpolationTaps; ++k) {
            const double distance =
                std::numbers::pi * (static_cast<double>(k) - kInterpolationTaps / 2 - fraction);
            const double sinc = std::abs(distance) < 1.0e-9 ? 1.0 : std::sin(distance) / distance;
            const double taper = std::cos(distance / (kInterpolationTaps + 2.0));
            interpolator_[row][k] = sinc * taper * taper;
        }
    }
    return has_history && !correlation_.empty() && !nsdf_.empty();
}

void NsdfPitchDetector::reset() noexcept AURA_RT_SAFE {
    history_.reset();
    std::fill_n(correlation_.data(), correlation_.size(), 0.0);
    refresh_lag_ = 0;
    pending_ = 0;
}

void NsdfPitchDetector::push(float sample) noexcept AURA_RT_SAFE {
    history_.push(sample);
    if (++pending_ == kMaxPending) {
        apply_pending_samples();
    }
}

// Several samples at once: each correlation is then loaded and stored only once per update.
void NsdfPitchDetector::apply_pending_samples() noexcept AURA_RT_SAFE {
    core::slide_autocorrelation(correlation_, history_.data(), window_, pending_);
    pending_ = 0;
}

// Recomputes a few lags exactly per call, so rounding errors left by loud passages die out.
void NsdfPitchDetector::refresh_correlations() noexcept AURA_RT_SAFE {
    const float* const x = history_.data();
    for (std::size_t i = 0; i < kLagsPerRefresh; ++i) {
        correlation_[refresh_lag_] = core::dot_product_f64(x, x + refresh_lag_, window_);
        refresh_lag_ = (refresh_lag_ + 1) % correlation_.size();
    }
}

void NsdfPitchDetector::compute_nsdf() noexcept AURA_RT_SAFE {
    const float* const x = history_.data();
    const auto square = [x](std::size_t n) {
        return static_cast<double>(x[n]) * static_cast<double>(x[n]);
    };
    const double undelayed_energy = core::dot_product_f64(x, x, window_);
    const double floor = kSilencePower * static_cast<double>(window_);
    double energy = undelayed_energy;
    // nsdf_ first receives the energies of the delayed windows. Four lags share one step of the
    // recursion, because a chain of one addition per lag would stall the processor.
    const auto change = [&](std::size_t lag) { return square(window_ + lag) - square(lag); };
    std::size_t next = 0;
    for (; next + 4 <= nsdf_.size(); next += 4) {
        const double first = change(next);
        const double second = first + change(next + 1);
        const double third = change(next + 2);
        nsdf_[next] = energy;
        nsdf_[next + 1] = energy + first;
        nsdf_[next + 2] = energy + second;
        nsdf_[next + 3] = energy + (second + third);
        energy += second + (third + change(next + 3));
    }
    for (; next < nsdf_.size(); ++next) {
        nsdf_[next] = energy;
        energy += change(next);
    }
    // Kept apart from the recursion above so that the compiler can vectorise the divisions.
    for (std::size_t lag = 0; lag < nsdf_.size(); ++lag) {
        nsdf_[lag] =
            2.0 * correlation_[lag] / (std::max(undelayed_energy + nsdf_[lag], 0.0) + floor);
    }
}

// Band-limited interpolation. Sampled heights, and parabolas through them, understate a short
// period that falls between two lags, which would then lose to one of its multiples.
double NsdfPitchDetector::peak_height(std::size_t lag) const noexcept AURA_RT_SAFE {
    const double offset = interpolate_peak(lag) - static_cast<double>(lag);
    const auto centre = static_cast<std::size_t>((offset + 1.0) * kStepsPerLag + 0.5);
    double height = nsdf_[lag];
    for (std::size_t row = std::max<std::size_t>(centre, 1) - 1;
         row <= std::min(centre + 1, interpolator_.size() - 1); ++row) {
        double value = 0.0;
        for (std::size_t k = 0; k < kInterpolationTaps; ++k) {
            const std::size_t position = lag + k;
            constexpr std::size_t kHalf = kInterpolationTaps / 2;
            // The function is even, so negative lags mirror positive ones.
            value += interpolator_[row][k] *
                     nsdf_[position >= kHalf ? position - kHalf : kHalf - position];
        }
        height = std::max(height, value);
    }
    return height;
}

bool NsdfPitchDetector::is_peak(std::size_t lag) const noexcept AURA_RT_SAFE {
    return nsdf_[lag] >= kMinSampledHeight && nsdf_[lag] > nsdf_[lag - 1] &&
           nsdf_[lag] >= nsdf_[lag + 1];
}

std::size_t NsdfPitchDetector::hinted_peak(double period,
                                           double min_height) const noexcept AURA_RT_SAFE {
    const auto first = std::max(kMinLag, static_cast<std::size_t>(period / kHintRange));
    const auto last = std::min(window_, static_cast<std::size_t>(period * kHintRange) + 1);
    std::size_t best = 0;
    double best_height = min_height;
    for (std::size_t lag = first; lag <= last; ++lag) {
        if (is_peak(lag)) {
            const double height = peak_height(lag);
            if (height >= best_height) {
                best = lag;
                best_height = height;
            }
        }
    }
    return best;
}

NsdfPitchDetector::PeakChoice
NsdfPitchDetector::select_peak(const PitchHint& hint) const noexcept AURA_RT_SAFE {
    double highest = 0.0;
    for (std::size_t lag = kMinLag; lag <= window_; ++lag) {
        highest = is_peak(lag) ? std::max(highest, peak_height(lag)) : highest;
    }
    if (hint.weight >= kMinHintWeight && hint.period_samples > 0.0 && highest > 0.0) {
        const std::size_t lag =
            hinted_peak(hint.period_samples, highest - kHintedPeakMargin * hint.weight);
        if (lag != 0) {
            return {.lag = lag, .voicing_height = highest}; // Moving the pitch must not mute it
        }
    }
    const double aperiodicity = std::max(1.0 - highest, 0.0);
    const double margin =
        std::min(kMinPeakMargin + kMarginPerAperiodicity * aperiodicity, kMaxPeakMargin);
    for (std::size_t lag = kMinLag; lag <= window_ && highest > 0.0; ++lag) {
        if (is_peak(lag) && peak_height(lag) >= highest - margin) {
            return {.lag = lag, .voicing_height = nsdf_[lag]};
        }
    }
    return {};
}

double NsdfPitchDetector::interpolate_peak(std::size_t lag) const noexcept AURA_RT_SAFE {
    const double left = nsdf_[lag - 1];
    const double right = nsdf_[lag + 1];
    const double curvature = left - 2.0 * nsdf_[lag] + right;
    const double offset = curvature < 0.0 ? 0.5 * (left - right) / curvature : 0.0;
    return static_cast<double>(lag) + std::clamp(offset, -1.0, 1.0);
}

// The peak at k periods locates the period k times more precisely than the first peak does.
PitchEstimate NsdfPitchDetector::refine_over_periods(double period) const noexcept AURA_RT_SAFE {
    double longest_lag = period;
    for (std::size_t k = 2; k <= kMaxPeriods; ++k) {
        const double expected = static_cast<double>(k) * period;
        if (expected + 3.0 > static_cast<double>(window_)) {
            break;
        }
        const auto centre = static_cast<std::size_t>(expected + 0.5);
        std::size_t best = centre - 2;
        for (std::size_t lag = centre - 1; lag <= centre + 2; ++lag) {
            best = nsdf_[lag] > nsdf_[best] ? lag : best;
        }
        // Cymbals and hiss have no peak there. Following their slopes would let the period drift.
        if (nsdf_[best] < nsdf_[best - 1] || nsdf_[best] < nsdf_[best + 1]) {
            break;
        }
        longest_lag = interpolate_peak(best);
        period = longest_lag / static_cast<double>(k);
    }
    // The comparison spans the window and its copy one lag earlier; it describes their middle.
    return {.period_samples = period,
            .f0_hz = kRateHz / period,
            .delay_samples = 0.5 * (static_cast<double>(window_ - 1) + longest_lag)};
}

PitchEstimate NsdfPitchDetector::estimate(const PitchHint& hint) noexcept AURA_RT_SAFE {
    if (nsdf_.empty()) {
        return {};
    }
    apply_pending_samples();
    refresh_correlations();
    compute_nsdf();
    const auto [lag, voicing_height] = select_peak(hint);
    if (lag == 0) {
        return {};
    }
    const double confidence = std::clamp(nsdf_[lag], 0.0, 1.0);
    if (voicing_height < kVoicingThreshold) {
        return {.confidence = confidence};
    }
    PitchEstimate estimate = refine_over_periods(interpolate_peak(lag));
    if (estimate.period_samples < kMinPeriod) {
        return {.confidence = confidence};
    }
    estimate.confidence = confidence;
    return estimate;
}

} // namespace aura::analysis
