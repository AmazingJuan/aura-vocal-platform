#pragma once

namespace aura::research {

// Liljencrants-Fant model of one cycle of differentiated glottal flow, on a period normalised to
// [0, 1) with the main excitation (the glottal closure instant) scaled to -1.
//   open phase    t <= te:  E0 exp(alpha t) sin(omega t)
//   return phase  t >  te:  -(exp(-epsilon (t - te)) - exp(-epsilon (1 - te))) / (epsilon ta)
// Shape follows Fant's single parameter Rd: 0.3 (pressed) .. 2.5 (breathy). Beyond about 2.55 the
// LF equations place the flow-derivative minimum before te, so the closure instant would no longer
// be the excitation peak that the ground truth promises.
class LfPulse {
  public:
    static constexpr double kMinRd = 0.3;
    static constexpr double kMaxRd = 2.5;

    explicit LfPulse(double rd) noexcept;

    [[nodiscard]] double evaluate(double phase) const noexcept;
    [[nodiscard]] double closure_phase() const noexcept { return te_; }
    // Closed-form integral over the whole cycle; zero for a valid pulse (no net flow drift).
    [[nodiscard]] double net_area() const noexcept { return area_for(alpha_); }

  private:
    [[nodiscard]] double area_for(double alpha) const noexcept;

    double te_ = 0.0;
    double ta_ = 0.0;
    double omega_ = 0.0;
    double epsilon_ = 0.0;
    double alpha_ = 0.0;
    double e0_ = 0.0;
};

} // namespace aura::research
