#include "render_plan.hpp"

#include <array>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <vector>

namespace {

using aura::host::render_regions;
using aura::host::RenderPlan;
using aura::host::SourceAudio;

std::vector<float> play(const RenderPlan& plan, int64_t position, int frames) {
    std::vector<float> left(static_cast<std::size_t>(frames), 9.0F);
    std::vector<float> right = left;
    const std::array<float*, 2> outputs{left.data(), right.data()};
    render_regions(plan, position, outputs, frames);
    EXPECT_EQ(left, right); // The source is mono
    return left;
}

std::shared_ptr<const SourceAudio> ramp() {
    SourceAudio audio{48000.0, {std::vector<float>(10)}};
    std::iota(audio.channels[0].begin(), audio.channels[0].end(), 1.0F);
    return std::make_shared<const SourceAudio>(std::move(audio));
}

TEST(RenderPlan, PlaysRegionsAtTheirPlaceAndAddsOverlaps) {
    const RenderPlan plan{{{100, 4, 2, ramp()}, {103, 2, 0, ramp()}}};
    EXPECT_EQ(play(plan, 98, 8), (std::vector<float>{0, 0, 3, 4, 5, 7, 2, 0}));
    EXPECT_EQ(play(plan, 102, 2), (std::vector<float>{5, 7}));
    EXPECT_EQ(play(plan, -50, 3), (std::vector<float>(3, 0.0F)));
}

TEST(RenderPlan, NeverReadsBeyondTheSource) {
    const RenderPlan plan{{{0, 100, 8, ramp()},
                           {20, 100, -2, ramp()},
                           {50, 5, 500, ramp()},
                           {50, 5, 0, nullptr},
                           {50, 5, 0, std::make_shared<const SourceAudio>()}}};
    EXPECT_EQ(play(plan, 0, 4), (std::vector<float>{9, 10, 0, 0}));
    EXPECT_EQ(play(plan, 20, 4), (std::vector<float>{0, 0, 1, 2}));
    EXPECT_EQ(play(plan, 50, 5), (std::vector<float>(5, 0.0F)));
}

} // namespace
