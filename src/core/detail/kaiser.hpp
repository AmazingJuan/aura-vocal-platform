#pragma once
#include <cmath>
#include <numbers>

namespace aura::core::detail {

// Modified Bessel function of the first kind, order zero, by its power series.
inline double bessel_i0(double x) noexcept {
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; term > 1.0e-17 * sum; ++k) {
        const double ratio = x / (2.0 * k);
        term *= ratio * ratio;
        sum += term;
    }
    return sum;
}

// Kaiser window over position in [-1, 1]; zero outside.
inline double kaiser(double position, double beta) noexcept {
    const double remainder = 1.0 - position * position;
    return remainder < 0.0 ? 0.0 : bessel_i0(beta * std::sqrt(remainder)) / bessel_i0(beta);
}

// sin(pi x) / (pi x)
inline double sinc(double x) noexcept {
    const double angle = std::numbers::pi * x;
    return std::abs(angle) < 1.0e-9 ? 1.0 : std::sin(angle) / angle;
}

} // namespace aura::core::detail
