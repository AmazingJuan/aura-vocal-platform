#include "aura/core/arena_storage.hpp"
#include "aura/core/sub_block_framer.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <span>
#include <vector>

namespace {

using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;
using aura::core::SubBlockFramer;

class SubBlockFramerRates : public testing::TestWithParam<double> {
  protected:
    void SetUp() override {
        spec.sample_rate_hz = GetParam();
        storage = ArenaStorage(framer.required_arena_bytes(spec));
        PreallocatedArena arena(storage.bytes());
        framer.prepare(spec, arena);
        ASSERT_FALSE(arena.exhausted());
    }

    aura::core::StreamSpec spec;
    SubBlockFramer framer;
    ArenaStorage storage{0};
};

TEST_P(SubBlockFramerRates, HopGridIsExactForAnyHostBlocking) {
    const auto rate = static_cast<std::size_t>(spec.sample_rate_hz);
    const std::vector<float> signal = aura::test::white_noise(rate, 3); // One second
    for (uint32_t seed = 0; seed < 25; ++seed) {
        framer.reset();
        std::vector<float> collected(signal.size());
        std::size_t collected_count = 0;
        std::size_t hop_index = 0;
        std::size_t grid_errors = 0;
        aura::test::feed_in_random_blocks(signal, seed, [&](std::span<const float> block) {
            const aura::test::ScopedRtAllocationTrap trap;
            framer.process(block, [&](std::span<const float> hop, int64_t start) {
                const std::size_t begin = hop_index * rate / SubBlockFramer::kHopsPerSecond;
                const std::size_t end = (hop_index + 1) * rate / SubBlockFramer::kHopsPerSecond;
                grid_errors += start != static_cast<int64_t>(begin) ? 1 : 0;
                grid_errors += hop.size() != end - begin ? 1U : 0U;
                grid_errors += hop.size() > framer.max_hop_samples() ? 1U : 0U;
                std::copy(hop.begin(), hop.end(),
                          collected.begin() + static_cast<std::ptrdiff_t>(collected_count));
                collected_count += hop.size();
                ++hop_index;
            });
        });
        ASSERT_EQ(grid_errors, 0U);
        ASSERT_EQ(hop_index, SubBlockFramer::kHopsPerSecond);
        ASSERT_EQ(collected, signal);
    }
}

INSTANTIATE_TEST_SUITE_P(AllSampleRates, SubBlockFramerRates,
                         testing::ValuesIn(aura::test::kAllSampleRatesHz));

TEST(SubBlockFramer, EmitsNothingWithoutStorage) {
    SubBlockFramer framer;
    PreallocatedArena empty({});
    framer.prepare({}, empty);
    const std::vector<float> block(100, 1.0F);
    int hops = 0;
    framer.process(block, [&](std::span<const float>, int64_t) { ++hops; });
    framer.process({}, [&](std::span<const float>, int64_t) { ++hops; });
    EXPECT_EQ(hops, 0);
    EXPECT_TRUE(empty.exhausted());
}

} // namespace
