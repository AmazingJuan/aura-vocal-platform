#include "support/rt_allocation_trap.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <thread>

namespace {

using aura::test::ScopedRtAllocationTrap;
using aura::test::TrapMode;

struct alignas(64) OverAligned {
    std::byte data[128];
};

// Escapes the pointer so the optimiser cannot elide a new/delete pair.
void* volatile g_sink = nullptr;

template <typename T> void allocate_and_free() {
    auto owned = std::make_unique<T>();
    g_sink = owned.get();
}

TEST(RtAllocationTrap, CountsHeapTrafficOnThisThread) {
    if (!aura::test::trap_counts_allocations()) {
        GTEST_SKIP() << "RTSan build: allocations are reported by RTSan itself";
    }
    std::size_t allocations = 0;
    std::size_t deallocations = 0;
    {
        const ScopedRtAllocationTrap trap{TrapMode::Count};
        allocate_and_free<int>();
        allocate_and_free<OverAligned>();
        allocations = trap.allocations();
        deallocations = trap.deallocations();
    }
    EXPECT_EQ(allocations, 2U);
    EXPECT_EQ(deallocations, 2U);
}

TEST(RtAllocationTrap, IgnoresOtherThreads) {
    std::size_t other_thread_allocations = 1;
    std::thread worker([&] {
        std::size_t seen = 0;
        {
            const ScopedRtAllocationTrap trap{TrapMode::Count};
            seen = trap.allocations();
        }
        other_thread_allocations = seen;
    });
    allocate_and_free<int>();
    worker.join();
    EXPECT_EQ(other_thread_allocations, 0U);
}

TEST(RtAllocationTrapDeathTest, AbortsOnAllocation) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // Chosen here because GoogleTest's regex engine on Windows has no alternation.
    const char* const expected_message =
        aura::test::trap_counts_allocations() ? "RT allocation trap" : "RealtimeSanitizer";
    EXPECT_DEATH(
        {
            const ScopedRtAllocationTrap trap;
            allocate_and_free<int>();
        },
        expected_message);
}

} // namespace
