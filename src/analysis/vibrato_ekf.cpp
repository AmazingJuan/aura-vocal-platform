#include "aura/analysis/vibrato_ekf.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::analysis {

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kInitialRateHz = 5.5;
constexpr double kVelocityDecaySec = 0.1;
constexpr double kNoiseSmoothingSec = 0.05;
constexpr double kMinNoise = 4.0; // Measurement variance in cents^2
constexpr double kMaxNoise = 400.0;
// Process noise per second: cents^2, (cents/s)^2, cents^2 twice, (rad/s)^2.
constexpr std::array<double, 5> kProcessNoise{100.0, 1.0e4, 100.0, 100.0, 10.0};
constexpr std::array<double, 5> kInitialVariance{100.0, 1.0e4, 400.0, 400.0, 25.0};
// Cumulative sum test on normalised innovations.
constexpr double kDrift = 0.75;
constexpr double kLimit = 5.0;
constexpr double kMaxStep = 6.0;
constexpr double kMinJumpVariance = 25.0;

} // namespace

void VibratoEkf::prepare(double hop_sec) noexcept {
    hop_sec_ = hop_sec;
    velocity_decay_ = std::exp(-hop_sec / kVelocityDecaySec);
    noise_smoothing_ = 1.0 - std::exp(-hop_sec / kNoiseSmoothingSec);
    reset();
}

void VibratoEkf::reset() noexcept AURA_RT_SAFE {
    is_running_ = false;
}

void VibratoEkf::start(double pitch_cents) noexcept AURA_RT_SAFE {
    x_ = {pitch_cents, 0.0, 0.0, 0.0, kTwoPi * kInitialRateHz};
    p_ = {};
    for (std::size_t i = 0; i < kStates; ++i) {
        p_[i][i] = kInitialVariance[i];
    }
    noise_ = kMinNoise;
    previous_innovation_ = 0.0;
    rising_ = 0.0;
    falling_ = 0.0;
    is_running_ = true;
}

double VibratoEkf::predicted_variance() const noexcept AURA_RT_SAFE {
    return p_[0][0] + 2.0 * p_[0][2] + p_[2][2];
}

void VibratoEkf::predict() noexcept AURA_RT_SAFE {
    const double cosine = std::cos(x_[4] * hop_sec_);
    const double sine = std::sin(x_[4] * hop_sec_);
    const double in_phase = cosine * x_[2] + sine * x_[3];
    const double quadrature = -sine * x_[2] + cosine * x_[3];

    Matrix f{};
    f[0][0] = 1.0;
    f[0][1] = hop_sec_;
    f[1][1] = velocity_decay_;
    f[2][2] = cosine;
    f[2][3] = sine;
    f[2][4] = hop_sec_ * quadrature;
    f[3][2] = -sine;
    f[3][3] = cosine;
    f[3][4] = -hop_sec_ * in_phase;
    f[4][4] = 1.0;

    x_ = {x_[0] + hop_sec_ * x_[1], velocity_decay_ * x_[1], in_phase, quadrature, x_[4]};

    Matrix fp{};
    for (std::size_t i = 0; i < kStates; ++i) {
        for (std::size_t j = 0; j < kStates; ++j) {
            for (std::size_t k = 0; k < kStates; ++k) {
                fp[i][j] += f[i][k] * p_[k][j];
            }
        }
    }
    for (std::size_t i = 0; i < kStates; ++i) {
        for (std::size_t j = i; j < kStates; ++j) {
            double sum = i == j ? kProcessNoise[i] * hop_sec_ : 0.0;
            for (std::size_t k = 0; k < kStates; ++k) {
                sum += fp[i][k] * f[j][k];
            }
            p_[i][j] = sum;
            p_[j][i] = sum;
        }
    }
}

void VibratoEkf::detect_note_change(double innovation, double variance) noexcept AURA_RT_SAFE {
    const double step = innovation / std::sqrt(variance);
    rising_ = std::max(0.0, rising_ + std::min(step, kMaxStep) - kDrift);
    falling_ = std::max(0.0, falling_ + std::min(-step, kMaxStep) - kDrift);
    if (std::max(rising_, falling_) > kLimit) {
        p_[0][0] += std::max(innovation * innovation, kMinJumpVariance);
        rising_ = 0.0;
        falling_ = 0.0;
    }
}

void VibratoEkf::correct(double innovation, double noise) noexcept AURA_RT_SAFE {
    const double variance = predicted_variance() + noise;
    Vector cross{};
    for (std::size_t i = 0; i < kStates; ++i) {
        cross[i] = p_[i][0] + p_[i][2];
    }
    for (std::size_t i = 0; i < kStates; ++i) {
        x_[i] += cross[i] / variance * innovation;
        for (std::size_t j = 0; j < kStates; ++j) {
            p_[i][j] -= cross[i] * cross[j] / variance;
        }
    }
    x_[4] = std::clamp(x_[4], kTwoPi * kMinRateHz, kTwoPi * kMaxRateHz);
}

VibratoState VibratoEkf::update(double pitch_cents, double confidence,
                                double delay_sec) noexcept AURA_RT_SAFE {
    if (!is_running_) {
        start(pitch_cents);
    } else {
        predict();
        const double innovation = pitch_cents - x_[0] - x_[2];
        const double weight = std::max(confidence * confidence, 0.05);
        detect_note_change(innovation, predicted_variance() + noise_ / weight);
        // Differences of successive innovations show the noise but not slow trends.
        const double difference = innovation - previous_innovation_;
        const double sample = std::min(0.5 * difference * difference, 9.0 * noise_);
        noise_ = std::clamp(noise_ + noise_smoothing_ * (sample - noise_), kMinNoise, kMaxNoise);
        previous_innovation_ = innovation;
        correct(innovation, noise_ / weight);
    }
    const double angle = x_[4] * delay_sec;
    return {.carrier_cents = x_[0] + delay_sec * x_[1],
            .carrier_velocity_cents_per_sec = x_[1],
            .vibrato_cents = std::cos(angle) * x_[2] + std::sin(angle) * x_[3],
            .vibrato_rate_hz = x_[4] / kTwoPi};
}

} // namespace aura::analysis
