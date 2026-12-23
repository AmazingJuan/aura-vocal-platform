#include "aura/core/seq_lock.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

namespace {

using aura::core::SeqLock;

// Odd size, so the last payload word is only partly used.
struct Payload {
    std::array<uint32_t, 33> values{};
};

Payload filled(uint32_t value) {
    Payload payload;
    payload.values.fill(value);
    return payload;
}

TEST(SeqLock, ReturnsInitialThenLatestValue) {
    SeqLock<Payload> lock(filled(7));
    Payload seen;
    ASSERT_TRUE(lock.try_load(seen));
    EXPECT_EQ(seen.values, filled(7).values);
    lock.store(filled(8));
    lock.store(filled(9));
    ASSERT_TRUE(lock.try_load(seen));
    EXPECT_EQ(seen.values, filled(9).values);

    const SeqLock<int> defaulted;
    int value = -1;
    ASSERT_TRUE(defaulted.try_load(value));
    EXPECT_EQ(value, 0);
}

TEST(SeqLockStress, TenMillionWritesAreNeverSeenTornOrOutOfOrder) {
    constexpr uint32_t kWrites = 10'000'000;
    SeqLock<Payload> lock;
    std::atomic<bool> done{false};

    struct Outcome {
        uint64_t fresh = 0;
        uint64_t torn = 0;
        uint64_t backwards = 0;
        uint32_t last = 0;
    };
    std::array<Outcome, 2> outcomes;
    std::vector<std::thread> readers;
    for (Outcome& outcome : outcomes) {
        readers.emplace_back([&lock, &done, &outcome] {
            Outcome local;
            Payload cached;
            const auto poll = [&] {
                const uint32_t previous = cached.values[0];
                local.fresh += lock.try_load(cached) ? 1U : 0U;
                // Checked after failed loads too: those must leave the cached value intact.
                const uint32_t first = cached.values[0];
                local.torn +=
                    std::ranges::all_of(cached.values, [&](uint32_t v) { return v == first; }) ? 0U
                                                                                               : 1U;
                local.backwards += first < previous ? 1U : 0U;
                local.last = first;
            };
            while (!done.load(std::memory_order_acquire)) {
                poll();
            }
            poll(); // The writer is finished, so this load must succeed and be final
            outcome = local;
        });
    }
    for (uint32_t i = 1; i <= kWrites; ++i) {
        lock.store(filled(i));
    }
    done.store(true, std::memory_order_release);
    for (std::thread& reader : readers) {
        reader.join();
    }
    for (const Outcome& outcome : outcomes) {
        EXPECT_GT(outcome.fresh, 0U);
        EXPECT_EQ(outcome.torn, 0U);
        EXPECT_EQ(outcome.backwards, 0U);
        EXPECT_EQ(outcome.last, kWrites);
    }
}

TEST(SeqLock, NeverTouchesTheHeap) {
    SeqLock<Payload> lock;
    Payload seen;
    bool loaded = false;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        lock.store(filled(3));
        loaded = lock.try_load(seen);
    }
    EXPECT_TRUE(loaded);
    EXPECT_EQ(seen.values[32], 3U);
}

} // namespace
