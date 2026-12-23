#include "aura/core/arena_storage.hpp"
#include "aura/core/spsc_ring_buffer.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <numeric>
#include <thread>

namespace {

using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;
using aura::core::SpscRingBuffer;

TEST(SpscRingBuffer, RoundsCapacityUpAndUsesEverySlot) {
    using Ring = SpscRingBuffer<int>;
    ArenaStorage storage(Ring::required_arena_bytes(5));
    PreallocatedArena arena(storage.bytes());
    Ring ring;
    ring.prepare(5, arena);
    ASSERT_EQ(ring.capacity(), 8U);
    for (int i = 0; i < 8; ++i) {
        EXPECT_TRUE(ring.can_push());
        EXPECT_TRUE(ring.try_push(i));
    }
    EXPECT_FALSE(ring.can_push());
    EXPECT_FALSE(ring.try_push(8));
    int value = -1;
    for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(ring.try_pop(value));
        EXPECT_EQ(value, i);
    }
    EXPECT_FALSE(ring.try_pop(value));
}

TEST(SpscRingBuffer, BulkTransfersWrapAndTruncate) {
    std::array<int, 8> slots{};
    SpscRingBuffer<int> ring;
    ring.attach(slots);
    std::array<int, 20> source{};
    std::array<int, 20> received{};
    // Start at every phase so that each wrap position is covered.
    for (int phase = 0; phase < 16; ++phase) {
        std::iota(source.begin(), source.end(), phase * 100);
        EXPECT_EQ(ring.push(source), 8U);
        EXPECT_EQ(ring.pop(std::span(received).first(3)), 3U);
        EXPECT_EQ(ring.push(std::span(source).subspan(8)), 3U);
        EXPECT_EQ(ring.pop(std::span(received).subspan(3)), 8U);
        EXPECT_TRUE(std::equal(received.begin(), received.begin() + 11, source.begin()));
        EXPECT_TRUE(ring.try_push(0));
        EXPECT_EQ(ring.pop(received), 1U);
    }
    EXPECT_EQ(ring.push({}), 0U);
    EXPECT_EQ(ring.pop({}), 0U);
}

TEST(SpscRingBuffer, WithoutStorageItIsFullAndEmpty) {
    SpscRingBuffer<int> ring;
    int value = 0;
    EXPECT_FALSE(ring.try_push(1));
    EXPECT_FALSE(ring.try_pop(value));
    std::array<int, 3> not_a_power_of_two{};
    ring.attach(not_a_power_of_two);
    EXPECT_EQ(ring.capacity(), 0U);
}

// Same size as the analysis telemetry frame; every word carries the index to expose tearing.
struct alignas(64) Frame {
    std::array<uint64_t, 16> words{};
};
static_assert(sizeof(Frame) == 128);

TEST(SpscRingBufferStress, TenMillionFramesArriveInOrderAndUntorn) {
    constexpr uint64_t kCount = 10'000'000;
    using Ring = SpscRingBuffer<Frame>;
    ArenaStorage storage(Ring::required_arena_bytes(256));
    PreallocatedArena arena(storage.bytes());
    Ring ring;
    ring.prepare(256, arena);
    ASSERT_EQ(ring.capacity(), 256U);

    std::thread producer([&ring] {
        std::array<Frame, 37> batch;
        for (uint64_t next = 0; next < kCount;) {
            const std::size_t size =
                static_cast<std::size_t>(std::min<uint64_t>(1 + next % 37, kCount - next));
            for (std::size_t i = 0; i < size; ++i) {
                batch[i].words.fill(next + i);
            }
            std::size_t sent = 0;
            while (sent < size) {
                const std::size_t pushed = ring.push(std::span(batch).subspan(sent, size - sent));
                if (pushed == 0) {
                    std::this_thread::yield();
                }
                sent += pushed;
            }
            next += size;
        }
    });

    uint64_t expected = 0;
    uint64_t corrupt = 0;
    std::array<Frame, 29> batch;
    while (expected < kCount) {
        const std::size_t count = ring.pop(batch);
        if (count == 0) {
            std::this_thread::yield();
        }
        for (std::size_t i = 0; i < count; ++i, ++expected) {
            const auto& words = batch[i].words;
            corrupt +=
                std::ranges::all_of(words, [&](uint64_t w) { return w == expected; }) ? 0U : 1U;
        }
    }
    producer.join();
    EXPECT_EQ(corrupt, 0U);
    Frame leftover;
    EXPECT_FALSE(ring.try_pop(leftover));
}

TEST(SpscRingBuffer, TransfersNeverTouchTheHeap) {
    std::array<float, 64> slots{};
    SpscRingBuffer<float> ring;
    ring.attach(slots);
    std::array<float, 48> block{};
    std::size_t moved = 0;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        for (int i = 0; i < 100; ++i) {
            moved += ring.push(block);
            moved += ring.pop(block);
        }
    }
    EXPECT_EQ(moved, 2U * 100U * 48U);
}

} // namespace
