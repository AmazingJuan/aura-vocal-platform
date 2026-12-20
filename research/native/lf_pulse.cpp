#include "lf_pulse.hpp"

#include <cmath>
#include <numbers>

namespace aura::research {

namespace {

// Root of a function that is positive at `lo` and negative at `hi`, to full double precision.
template <typename F> double bisect(double lo, double hi, F&& f) noexcept {
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (f(mid) > 0.0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

} // namespace

LfPulse::LfPulse(double rd) noexcept {
    // Fant (1995) regressions for the LF timing ratios.
    const double ra = (-1.0 + 4.8 * rd) / 100.0;
    const double rk = (22.4 + 11.8 * rd) / 100.0;
    const double rg = rk / (4.0 * (0.11 * rd / (0.5 + 1.2 * rk) - ra));
    const double tp = 1.0 / (2.0 * rg);
    te_ = tp * (1.0 + rk);
    ta_ = ra;
    omega_ = std::numbers::pi / tp;

    const double return_length = 1.0 - te_;
    epsilon_ = bisect(1.0e-6, 1.0 / ta_, [&](double epsilon) {
        return 1.0 - std::exp(-epsilon * return_length) - epsilon * ta_;
    });
    alpha_ = bisect(-50.0, 200.0, [&](double alpha) { return area_for(alpha); });
    e0_ = -1.0 / (std::exp(alpha_ * te_) * std::sin(omega_ * te_));
}

double LfPulse::area_for(double alpha) const noexcept {
    const double sine = std::sin(omega_ * te_);
    const double cosine = std::cos(omega_ * te_);
    // Written with exp(-alpha te) factored in, so that E0 never overflows.
    const double open = -(alpha * sine - omega_ * cosine + omega_ * std::exp(-alpha * te_)) /
                        (sine * (alpha * alpha + omega_ * omega_));
    const double length = 1.0 - te_;
    const double decay = std::exp(-epsilon_ * length);
    const double closing = -((1.0 - decay) / epsilon_ - length * decay) / (epsilon_ * ta_);
    return open + closing;
}

double LfPulse::evaluate(double phase) const noexcept {
    if (phase <= te_) {
        return e0_ * std::exp(alpha_ * phase) * std::sin(omega_ * phase);
    }
    return -(std::exp(-epsilon_ * (phase - te_)) - std::exp(-epsilon_ * (1.0 - te_))) /
           (epsilon_ * ta_);
}

} // namespace aura::research
