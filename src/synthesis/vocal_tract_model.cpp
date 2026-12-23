#include "aura/synthesis/vocal_tract_model.hpp"

#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::synthesis {

namespace {

constexpr double kSegmentSec = 0.020;
constexpr double kHopSec = 0.001;
constexpr double kSmoothingSec = 0.020;
constexpr double kMinLagWindowHz = 40.0;
constexpr double kLagWindowPerF0 = 0.5; // Keeps the poles from locking onto single harmonics
constexpr double kWhiteNoise = 1.0e-5;
constexpr double kWarpedWhiteNoise = 1.0e-6;
constexpr double kMaxReflection = 0.99999;
constexpr double kSilence = 1.0e-9; // Windowed energy below which there is nothing to model
constexpr double kMaxBinHz = 50.0;
constexpr double kNeutralReflections = 1.0e-5;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

std::size_t fft_size_for(double sample_rate_hz) noexcept {
    std::size_t size = 1024;
    while (sample_rate_hz / static_cast<double>(size) > kMaxBinHz) {
        size *= 2;
    }
    return size;
}

// Whole periods, at least two of them and at least 20 ms.
double segment_samples(double sample_rate_hz, double period) noexcept {
    const double shortest = kSegmentSec * sample_rate_hz;
    return period > 0.0 ? period * std::max(2.0, std::ceil(shortest / period)) : shortest;
}

// Appends one reflection to a predictor of order m. `reversed` holds the same predictor backwards,
// so both updates run over contiguous memory.
void append_reflection(std::span<double> forward, std::span<double> reversed, std::size_t m,
                       double reflection) noexcept {
    for (std::size_t i = 0; i < m; ++i) {
        const double ahead = forward[i];
        const double behind = reversed[i];
        forward[i] = ahead + reflection * behind;
        reversed[i] = behind + reflection * ahead;
    }
    forward[m] = reflection;
    // The reversed predictor gains its new coefficient at the front.
    std::copy_backward(reversed.begin(), reversed.begin() + static_cast<std::ptrdiff_t>(m),
                       reversed.begin() + static_cast<std::ptrdiff_t>(m) + 1);
    reversed[0] = reflection;
}

using PredictorBuffer = std::array<double, VocalTractModel::kMaxForwardOrder + 1>;

void step_up(std::span<const double> reflections, std::span<double> coefficients) noexcept {
    PredictorBuffer reversed;
    for (std::size_t m = 0; m < reflections.size(); ++m) {
        append_reflection(coefficients, reversed, m, reflections[m]);
    }
}

void levinson(std::span<const double> lags, std::span<double> reflections) noexcept {
    PredictorBuffer forward;
    PredictorBuffer reversed;
    double error = lags[0];
    for (std::size_t m = 0; m < reflections.size(); ++m) {
        // sum of a[k] * lags[m - k], with a[0] = 1
        const double sum = lags[m + 1] + core::dot_product_f64(reversed.data(), lags.data() + 1, m);
        reflections[m] =
            error > 0.0 ? std::clamp(-sum / error, -kMaxReflection, kMaxReflection) : 0.0;
        append_reflection(forward, reversed, m, reflections[m]);
        error *= 1.0 - reflections[m] * reflections[m];
    }
}

} // namespace

std::size_t VocalTractModel::max_segment_samples(double sample_rate_hz,
                                                 double max_period) noexcept {
    return static_cast<std::size_t>(
               std::ceil(std::max(2.0 * max_period, 2.0 * kSegmentSec * sample_rate_hz))) +
           2; // Both ends of a segment with a fractional position
}

std::size_t VocalTractModel::required_arena_bytes(double sample_rate_hz,
                                                  double max_period) noexcept {
    const std::size_t size = fft_size_for(sample_rate_hz);
    return core::RealFft::required_arena_bytes(size) +
           2 * core::PreallocatedArena::span_bytes<float>(size) +
           core::PreallocatedArena::span_bytes<double>(size / 2 + 1) +
           core::PreallocatedArena::span_bytes<double>(
               max_segment_samples(sample_rate_hz, max_period) + kMaxOrder) +
           core::PreallocatedArena::span_bytes<Frame>(kFrames);
}

bool VocalTractModel::prepare(double sample_rate_hz, double max_period,
                              core::PreallocatedArena& arena) noexcept {
    const std::size_t size = fft_size_for(sample_rate_hz);
    const bool has_fft = fft_.prepare(size, arena);
    spectrum_ = arena.allocate_span<float>(size);
    warped_ = arena.allocate_span<float>(size);
    warp_curve_ = arena.allocate_span<double>(size / 2 + 1);
    max_segment_ = max_segment_samples(sample_rate_hz, max_period);
    segment_ = arena.allocate_span<double>(max_segment_ + kMaxOrder);
    frames_ = arena.allocate_span<Frame>(kFrames);
    sample_rate_hz_ = sample_rate_hz;
    hop_ = std::lround(kHopSec * sample_rate_hz);
    decay_ = std::exp(-static_cast<double>(hop_) / (kSmoothingSec * sample_rate_hz));
    order_ = std::clamp<std::size_t>(static_cast<std::size_t>(sample_rate_hz / 1000.0) + 4, 14,
                                     kMaxOrder);
    reset();
    return has_fft && !spectrum_.empty() && !warped_.empty() && !warp_curve_.empty() &&
           !segment_.empty() && !frames_.empty();
}

void VocalTractModel::reset() noexcept AURA_RT_SAFE {
    for (Frame& frame : frames_) {
        frame = Frame{};
    }
    target_ = {};
    warped_target_ = {};
    state_ = {};
    warped_state_ = {};
    energy_ = 0.0;
    remembered_energy_ = 0.0;
    forward_order_ = order_;
    steps_until_fit_ = 0;
    is_warping_ = false;
}

void VocalTractModel::set_formant_ratio(double ratio) noexcept AURA_RT_SAFE {
    formant_ratio_ = ratio;
    if (ratio < 1.0) {
        constexpr std::size_t kMultiple = 8; // Whole SIMD registers
        const auto wanted = static_cast<std::size_t>(static_cast<double>(order_) / ratio);
        // Never shrinks while the old model still fades out
        forward_order_ =
            std::max(forward_order_,
                     std::min((wanted + kMultiple - 1) / kMultiple * kMultiple, kMaxForwardOrder));
    }
}

const VocalTractModel::Frame& VocalTractModel::frame_at(int64_t time) const noexcept AURA_RT_SAFE {
    return frames_[static_cast<std::size_t>(std::max<int64_t>(time, 0) / hop_) % kFrames];
}

void VocalTractModel::advance(int64_t time, const float* low_band,
                              const Segment& segment) noexcept AURA_RT_SAFE {
    if (time % hop_ != 0) {
        return;
    }
    if (--steps_until_fit_ <= 0) {
        steps_until_fit_ = kStepsPerFit;
        fit(low_band, segment);
    }
    smooth();
    Frame& frame = frames_[static_cast<std::size_t>(time / hop_) % kFrames];
    step_up(std::span(state_).first(order_), frame.inverse);
    if (!is_warping_) {
        std::copy_n(frame.inverse.begin(), order_, frame.forward.begin());
        frame.forward_order = order_;
        frame.forward_gain = 1.0;
        return;
    }
    step_up(std::span(warped_state_).first(forward_order_), frame.forward);
    frame.forward_order = forward_order_;
    double power_ratio = 1.0;
    for (std::size_t k = 0; k < forward_order_; ++k) {
        const double original = k < order_ ? state_[k] : 0.0;
        power_ratio *= (1.0 - warped_state_[k] * warped_state_[k]) / (1.0 - original * original);
    }
    frame.forward_gain = std::sqrt(power_ratio);
}

// Hann window over [0, length], read from `offset` on. Its cosine comes from phasors that advance
// in parallel, several samples at a time.
void VocalTractModel::apply_window(const float* samples, double offset, double length,
                                   std::size_t count) noexcept AURA_RT_SAFE {
    constexpr std::size_t kLanes = 8;
    const double step = kTwoPi / length;
    std::array<double, kLanes> cosine{};
    std::array<double, kLanes> sine{};
    for (std::size_t k = 0; k < kLanes; ++k) {
        cosine[k] = std::cos(step * (offset + static_cast<double>(k)));
        sine[k] = std::sin(step * (offset + static_cast<double>(k)));
    }
    const double turn_cosine = std::cos(step * static_cast<double>(kLanes));
    const double turn_sine = std::sin(step * static_cast<double>(kLanes));
    for (std::size_t i = 0; i < count; i += kLanes) {
        const std::size_t lanes = std::min(kLanes, count - i);
        for (std::size_t k = 0; k < lanes; ++k) {
            segment_[i + k] = (0.5 - 0.5 * cosine[k]) * static_cast<double>(samples[i + k]);
        }
        for (std::size_t k = 0; k < kLanes; ++k) {
            const double next = cosine[k] * turn_cosine - sine[k] * turn_sine;
            sine[k] = sine[k] * turn_cosine + cosine[k] * turn_sine;
            cosine[k] = next;
        }
    }
}

void VocalTractModel::fit(const float* low_band, const Segment& segment) noexcept AURA_RT_SAFE {
    const double length = std::min(segment_samples(sample_rate_hz_, segment.period_samples),
                                   static_cast<double>(max_segment_ - 2));
    const auto first = static_cast<std::size_t>(std::ceil(segment.end_age_samples));
    const auto last = static_cast<std::size_t>(segment.end_age_samples + length);
    const std::size_t count = std::min(last - first + 1, max_segment_);
    apply_window(low_band + first, static_cast<double>(first) - segment.end_age_samples, length,
                 count);
    std::fill_n(segment_.data() + count, order_, 0.0);
    std::array<double, kMaxOrder + 1> lags{};
    core::autocorrelation(std::span(lags).first(order_ + 1), segment_.data(), count);
    if (lags[0] < kSilence || count <= order_) {
        energy_ = 0.0; // Keep the last model
        return;
    }
    energy_ = lags[0] / length;
    const double f0_hz =
        segment.period_samples > 0.0 ? sample_rate_hz_ / segment.period_samples : 0.0;
    const double width =
        kTwoPi * std::max(kMinLagWindowHz, kLagWindowPerF0 * f0_hz) / sample_rate_hz_;
    for (std::size_t k = 1; k <= order_; ++k) {
        const double x = width * static_cast<double>(k);
        lags[k] *= std::exp(-0.5 * x * x);
    }
    lags[0] *= 1.0 + kWhiteNoise;
    levinson(std::span(lags).first(order_ + 1), std::span(target_).first(order_));
    if (formant_ratio_ != 1.0) {
        warp_target();
    }
}

// The spectrum bin of the original tract that each bin of the shifted one is read from.
void VocalTractModel::update_warp_curve() noexcept AURA_RT_SAFE {
    curve_ratio_ = formant_ratio_;
    const double mu = (1.0 - formant_ratio_) / (1.0 + formant_ratio_);
    const auto half = static_cast<double>(warp_curve_.size() - 1);
    const double bins_per_rad = half / std::numbers::pi;
    for (std::size_t bin = 0; bin < warp_curve_.size(); ++bin) {
        const double omega = static_cast<double>(bin) / bins_per_rad;
        const double source =
            omega + 2.0 * std::atan2(mu * std::sin(omega), 1.0 - mu * std::cos(omega));
        warp_curve_[bin] = std::clamp(source * bins_per_rad, 0.0, half);
    }
}

// Samples the all-pole envelope along the frequency curve of a first-order all-pass and fits a new
// all-pole model to it. Unlike a filter built from all-passes, the result runs in direct form.
void VocalTractModel::warp_target() noexcept AURA_RT_SAFE {
    std::array<double, kMaxOrder> coefficients{};
    step_up(std::span(target_).first(order_), coefficients);
    std::fill_n(spectrum_.data(), spectrum_.size(), 0.0F);
    spectrum_[0] = 1.0F;
    for (std::size_t k = 0; k < order_; ++k) {
        spectrum_[k + 1] = static_cast<float>(coefficients[k]);
    }
    fft_.forward(spectrum_, spectrum_);

    const std::size_t half = fft_.size() / 2;
    const auto inverse_power = [&](std::size_t bin) {
        if (bin == 0 || bin == half) {
            const auto value = static_cast<double>(spectrum_[bin == 0 ? 0 : 1]);
            return value * value;
        }
        const auto re = static_cast<double>(spectrum_[2 * bin]);
        const auto im = static_cast<double>(spectrum_[2 * bin + 1]);
        return re * re + im * im;
    };
    if (curve_ratio_ != formant_ratio_) {
        update_warp_curve();
    }
    std::fill_n(warped_.data(), warped_.size(), 0.0F);
    for (std::size_t bin = 0; bin <= half; ++bin) {
        const double position = warp_curve_[bin];
        const std::size_t below = std::min(static_cast<std::size_t>(position), half - 1);
        const double blend = position - static_cast<double>(below);
        const double value =
            (1.0 - blend) * inverse_power(below) + blend * inverse_power(below + 1);
        const auto power = static_cast<float>(1.0 / std::max(value, 1.0e-12));
        warped_[bin == 0 ? 0 : (bin == half ? 1 : 2 * bin)] = power;
    }
    fft_.inverse(warped_, warped_);

    std::array<double, kMaxForwardOrder + 1> lags{};
    const std::size_t order = formant_ratio_ < 1.0 ? forward_order_ : order_;
    for (std::size_t k = 0; k <= order; ++k) {
        lags[k] = static_cast<double>(warped_[k]);
    }
    lags[0] *= 1.0 + kWarpedWhiteNoise;
    warped_target_ = {};
    levinson(std::span(lags).first(order + 1), std::span(warped_target_).first(order));
}

// Averages over the last 20 ms, weighted by energy: an attack is adopted at once, and a quiet tail
// does not blur the model of the voice before it.
void VocalTractModel::smooth() noexcept AURA_RT_SAFE {
    if (!is_warping_ && formant_ratio_ != 1.0) {
        is_warping_ = true;
        warped_state_ = {};
        std::copy_n(state_.begin(), order_, warped_state_.begin());
    }
    remembered_energy_ = decay_ * remembered_energy_ + energy_;
    const double gain = energy_ > 0.0 ? energy_ / remembered_energy_ : 0.0;
    for (std::size_t k = 0; k < order_; ++k) {
        state_[k] += gain * (target_[k] - state_[k]);
    }
    if (!is_warping_) {
        return;
    }
    const bool is_leaving = formant_ratio_ == 1.0;
    const double warped_gain = is_leaving ? std::max(gain, 1.0 - decay_) : gain;
    double distance = 0.0;
    for (std::size_t k = 0; k < forward_order_; ++k) {
        const double original = k < order_ ? state_[k] : 0.0;
        const double goal = is_leaving ? original : warped_target_[k];
        warped_state_[k] += warped_gain * (goal - warped_state_[k]);
        distance = std::max(distance, std::abs(warped_state_[k] - original));
    }
    if (is_leaving && distance < kNeutralReflections) {
        is_warping_ = false;
        forward_order_ = order_;
    }
}

} // namespace aura::synthesis
