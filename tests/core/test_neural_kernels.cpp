#include "aura/core/neural_kernels.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace {

using aura::test::white_noise;

constexpr std::array<std::size_t, 6> kOutputSizes{16, 32, 48, 64, 128, 384};

TEST(NeuralKernels, PaddingRoundsUpToWholeLanes) {
    EXPECT_EQ(aura::core::padded_lanes(0), 0U);
    EXPECT_EQ(aura::core::padded_lanes(1), 16U);
    EXPECT_EQ(aura::core::padded_lanes(16), 16U);
    EXPECT_EQ(aura::core::padded_lanes(124), 128U);
}

TEST(NeuralKernels, MatrixVectorMatchesTheDefinition) {
    for (const std::size_t outputs : kOutputSizes) {
        for (const std::size_t inputs : {std::size_t{1}, std::size_t{37}}) {
            const auto weights = white_noise(inputs * outputs, 1);
            const auto bias = white_noise(outputs, 2);
            const auto x = white_noise(inputs, 3);
            std::vector<float> y(outputs);
            aura::core::matrix_vector(weights, bias, x, y);
            for (std::size_t o = 0; o < outputs; ++o) {
                double expected = static_cast<double>(bias[o]);
                for (std::size_t i = 0; i < inputs; ++i) {
                    expected +=
                        static_cast<double>(weights[i * outputs + o]) * static_cast<double>(x[i]);
                }
                ASSERT_NEAR(y[o], expected, 1.0e-5) << outputs << " " << inputs << " " << o;
            }
        }
    }
}

TEST(NeuralKernels, DepthwiseSumMatchesTheDefinition) {
    constexpr std::size_t kTaps = 9;
    for (const std::size_t channels : kOutputSizes) {
        const auto weights = white_noise(kTaps * channels, 4);
        const auto bias = white_noise(channels, 5);
        const auto x = white_noise(kTaps * channels, 6);
        std::vector<float> y(channels);
        aura::core::depthwise_sum(weights, bias, x.data(), y);
        for (std::size_t c = 0; c < channels; ++c) {
            double expected = static_cast<double>(bias[c]);
            for (std::size_t t = 0; t < kTaps; ++t) {
                expected += static_cast<double>(weights[t * channels + c]) *
                            static_cast<double>(x[t * channels + c]);
            }
            ASSERT_NEAR(y[c], expected, 1.0e-5) << channels << " " << c;
        }
    }
}

TEST(NeuralKernels, ActivationsMatchTheStandardLibrary) {
    std::vector<float> input(4096);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = (static_cast<float>(i) - 2048.0F) / 64.0F; // -32..32
    }
    auto rectified = input;
    auto squashed = input;
    auto bent = input;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        aura::core::relu(rectified);
        aura::core::sigmoid(squashed);
        aura::core::hyperbolic_tangent(bent);
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        ASSERT_EQ(rectified[i], std::max(input[i], 0.0F));
        ASSERT_NEAR(squashed[i], 1.0F / (1.0F + std::exp(-input[i])), 1.0e-6F) << input[i];
        ASSERT_NEAR(bent[i], std::tanh(input[i]), 1.0e-6F) << input[i];
    }
}

} // namespace
