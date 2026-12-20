#include "lf_pulse.hpp"

#include <cmath>
#include <gtest/gtest.h>

namespace {

using aura::research::LfPulse;

class LfPulseShapes : public testing::TestWithParam<double> {};

TEST_P(LfPulseShapes, SatisfiesTheDefiningConstraints) {
    const LfPulse pulse(GetParam());
    const double te = pulse.closure_phase();
    ASSERT_GT(te, 0.3);
    ASSERT_LT(te, 0.95);
    EXPECT_EQ(pulse.evaluate(0.0), 0.0);
    EXPECT_NEAR(pulse.evaluate(te), -1.0, 1.0e-12);
    EXPECT_NEAR(pulse.evaluate(te + 1.0e-12), -1.0, 1.0e-9) << "continuous at closure";
    EXPECT_NEAR(pulse.evaluate(1.0), 0.0, 1.0e-12);
    EXPECT_NEAR(pulse.net_area(), 0.0, 1.0e-12);
}

TEST_P(LfPulseShapes, ClosureIsTheGlobalMinimumAndClosedFormAreaIsRight) {
    const LfPulse pulse(GetParam());
    constexpr int kSteps = 200000;
    double integral = 0.0;
    double minimum = 0.0;
    double minimum_phase = 0.0;
    for (int i = 0; i < kSteps; ++i) {
        const double phase = (i + 0.5) / kSteps;
        const double value = pulse.evaluate(phase);
        integral += value / kSteps;
        if (value < minimum) {
            minimum = value;
            minimum_phase = phase;
        }
    }
    EXPECT_NEAR(integral, 0.0, 1.0e-7);
    EXPECT_NEAR(minimum_phase, pulse.closure_phase(), 2.0 / kSteps);
}

INSTANTIATE_TEST_SUITE_P(Rd, LfPulseShapes, testing::Values(0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5));

} // namespace
