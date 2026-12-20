#include "aura/core/arena_storage.hpp"
#include "aura/core/preallocated_arena.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>

namespace {

using aura::core::ArenaStorage;
using aura::core::kCacheLineBytes;
using aura::core::PreallocatedArena;

bool is_aligned(const void* ptr, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

TEST(PreallocatedArena, AlignsEveryBlockEvenFromMisalignedBacking) {
    ArenaStorage storage(4096);
    for (std::size_t offset = 0; offset < kCacheLineBytes; ++offset) {
        PreallocatedArena arena(storage.bytes().subspan(offset));
        for (std::size_t alignment = 1; alignment <= 256; alignment *= 2) {
            void* const block = arena.allocate_aligned(3, alignment);
            ASSERT_NE(block, nullptr);
            EXPECT_TRUE(is_aligned(block, alignment));
        }
    }
}

TEST(PreallocatedArena, BlocksAreZeroedDisjointAndReusableAfterReset) {
    ArenaStorage storage(1024);
    std::ranges::fill(storage.bytes(), std::byte{0xAB});
    PreallocatedArena arena(storage.bytes());
    for (int pass = 0; pass < 2; ++pass) {
        const auto first = arena.allocate_span<float>(10);
        const auto second = arena.allocate_span<double>(5);
        ASSERT_EQ(first.size(), 10U);
        ASSERT_EQ(second.size(), 5U);
        EXPECT_TRUE(std::ranges::all_of(first, [](float v) { return v == 0.0F; }));
        EXPECT_TRUE(std::ranges::all_of(second, [](double v) { return v == 0.0; }));
        EXPECT_GE(std::as_bytes(second).data(), std::as_bytes(first).data() + first.size_bytes());
        std::ranges::fill(first, 1.0F);
        std::ranges::fill(second, 1.0);
        arena.reset();
        EXPECT_EQ(arena.bytes_used(), 0U);
    }
}

TEST(PreallocatedArena, SpanBytesBudgetIsExact) {
    const std::size_t budget = PreallocatedArena::span_bytes<float>(17) +
                               PreallocatedArena::span_bytes<double>(3) +
                               PreallocatedArena::span_bytes<std::uint8_t>(64);
    ArenaStorage storage(budget);
    PreallocatedArena arena(storage.bytes());
    EXPECT_FALSE(arena.allocate_span<float>(17).empty());
    EXPECT_FALSE(arena.allocate_span<double>(3).empty());
    EXPECT_FALSE(arena.allocate_span<std::uint8_t>(64).empty());
    EXPECT_FALSE(arena.exhausted());
    EXPECT_EQ(arena.capacity_bytes(), budget);
    EXPECT_EQ(arena.allocate_aligned(1), nullptr);
    EXPECT_TRUE(arena.exhausted());
}

TEST(PreallocatedArena, RejectsInvalidRequestsWithoutOverflow) {
    ArenaStorage storage(256);
    PreallocatedArena arena(storage.bytes());
    constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();
    EXPECT_NE(arena.allocate_aligned(1, 1), nullptr);
    const std::size_t used = arena.bytes_used();
    EXPECT_EQ(arena.allocate_aligned(8, 0), nullptr);
    EXPECT_EQ(arena.allocate_aligned(8, 48), nullptr);
    EXPECT_EQ(arena.allocate_aligned(kHuge), nullptr);
    EXPECT_EQ(arena.allocate_aligned(kHuge - 32), nullptr);
    EXPECT_TRUE(arena.allocate_span<double>(kHuge / 4).empty());
    EXPECT_EQ(arena.bytes_used(), used);
    EXPECT_TRUE(arena.exhausted());
    EXPECT_NE(arena.allocate_aligned(8), nullptr) << "a rejected request must not poison the arena";
    EXPECT_TRUE(arena.exhausted()) << "but the failure stays visible to the owner";

    PreallocatedArena empty({});
    EXPECT_EQ(empty.allocate_aligned(1), nullptr);
}

TEST(PreallocatedArena, NeverTouchesTheHeap) {
    ArenaStorage storage(1024);
    PreallocatedArena arena(storage.bytes());
    std::size_t granted = 0;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        granted = arena.allocate_span<float>(128).size();
        arena.reset();
    }
    EXPECT_EQ(granted, 128U);
}

} // namespace
