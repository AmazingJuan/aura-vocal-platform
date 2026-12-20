#include "aura/analysis/burg_ar_model.hpp"
#include "aura/core/arena_storage.hpp"
#include "support/host_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace {

using aura::analysis::BurgArModel;

class BurgArModelTest : public testing::Test {
  protected:
    static constexpr std::size_t kWindow = 4000;

    void SetUp() override {
        aura::core::PreallocatedArena arena(storage.bytes());
        ASSERT_TRUE(model.prepare(kWindow, arena));
        ASSERT_EQ(arena.bytes_used(), arena.capacity_bytes());
    }

    aura::core::ArenaStorage storage{BurgArModel::required_arena_bytes(kWindow)};
    BurgArModel model;
};

// x[n] = 1.6 x[n-1] - 0.9 x[n-2] + noise
std::vector<float> resonant_noise(std::size_t count) {
    std::vector<float> signal = aura::test::white_noise(count, 5);
    double y1 = 0.0;
    double y2 = 0.0;
    for (float& sample : signal) {
        const double y = 0.1 * static_cast<double>(sample) + 1.6 * y1 - 0.9 * y2;
        y2 = y1;
        y1 = y;
        sample = static_cast<float>(y);
    }
    return signal;
}

TEST_F(BurgArModelTest, RecoversKnownModelInEitherTimeDirection) {
    std::vector<float> signal = resonant_noise(kWindow);
    for (int direction = 0; direction < 2; ++direction) {
        model.fit(signal);
        const auto& a = model.coefficients();
        EXPECT_DOUBLE_EQ(a[0], 1.0);
        EXPECT_NEAR(a[1], -1.6, 0.06);
        EXPECT_NEAR(a[2], 0.9, 0.1);
        std::ranges::reverse(signal);
    }
}

TEST_F(BurgArModelTest, ResidualIsTheExcitation) {
    std::vector<float> signal = resonant_noise(kWindow);
    const std::vector<float> noise = aura::test::white_noise(kWindow, 5);
    std::ranges::reverse(signal); // Newest first
    model.fit(signal);
    double error = 0.0;
    double energy = 0.0;
    for (std::size_t age = 0; age + BurgArModel::kOrder < kWindow; ++age) {
        const double excitation = 0.1 * static_cast<double>(noise[kWindow - 1 - age]);
        error += std::pow(model.residual(signal.data() + age) - excitation, 2.0);
        energy += excitation * excitation;
    }
    EXPECT_LT(error, 0.01 * energy);
}

TEST_F(BurgArModelTest, SilenceAndUnusableWindowsAreSafe) {
    model.fit(std::vector<float>(kWindow, 0.0F));
    for (std::size_t k = 1; k <= BurgArModel::kOrder; ++k) {
        EXPECT_EQ(model.coefficients()[k], 0.0);
    }
    model.fit(resonant_noise(kWindow));
    const auto before = model.coefficients();
    model.fit({});
    model.fit(std::vector<float>(BurgArModel::kOrder, 1.0F));
    model.fit(std::vector<float>(kWindow + 1, 1.0F));
    EXPECT_EQ(model.coefficients(), before);
}

} // namespace
