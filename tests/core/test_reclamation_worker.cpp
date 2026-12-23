#include "aura/core/atomic_rcu_handle.hpp"
#include "aura/core/reclamation_worker.hpp"
#include "support/rt_allocation_trap.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <thread>
#include <vector>

namespace {

using aura::core::AtomicRcuHandle;
using aura::core::ReclamationWorker;
using aura::core::SpscRetireRing;
using aura::test::ScopedRtAllocationTrap;
using aura::test::TrapMode;

thread_local bool t_is_audio_thread = false;

struct Ledger {
    std::atomic<uint64_t> created{0};
    std::atomic<uint64_t> destroyed{0};
    std::atomic<uint64_t> destroyed_on_audio_thread{0};
};

// Owns heap memory, like a real RegionSnapshot, and records where it dies.
class Snapshot {
  public:
    Snapshot(Ledger& ledger, uint64_t revision) : ledger_(ledger), samples_(16, revision) {
        ledger_.created.fetch_add(1);
    }
    ~Snapshot() {
        ledger_.destroyed.fetch_add(1);
        ledger_.destroyed_on_audio_thread.fetch_add(t_is_audio_thread ? 1 : 0);
    }
    Snapshot(const Snapshot&) = delete;
    Snapshot& operator=(const Snapshot&) = delete;

    [[nodiscard]] uint64_t revision() const noexcept { return samples_.front(); }
    [[nodiscard]] bool intact() const noexcept { return samples_.front() == samples_.back(); }

  private:
    Ledger& ledger_;
    std::vector<uint64_t> samples_;
};

TEST(AtomicRcuHandle, CoalescesAndRetiresInsteadOfFreeing) {
    Ledger ledger;
    SpscRetireRing ring;
    {
        AtomicRcuHandle<Snapshot> handle(ring);
        EXPECT_EQ(handle.acquire(), nullptr);
        EXPECT_EQ(handle.current_generation(), 0U);

        handle.publish(std::make_shared<const Snapshot>(ledger, 1));
        EXPECT_EQ(handle.publish(std::make_shared<const Snapshot>(ledger, 2)), 2U);
        EXPECT_EQ(ledger.destroyed.load(), 1U) << "the publisher frees what was never adopted";

        ASSERT_NE(handle.acquire(), nullptr);
        EXPECT_EQ(handle.acquire()->revision(), 2U);
        EXPECT_EQ(handle.current_generation(), 2U);

        handle.publish(std::make_shared<const Snapshot>(ledger, 3));
        EXPECT_EQ(handle.acquire()->revision(), 3U);
        EXPECT_EQ(ledger.destroyed.load(), 1U) << "revision 2 must be queued, not freed";
        EXPECT_EQ(ring.drain(), 1U);
        EXPECT_EQ(ledger.destroyed.load(), 2U);
    }
    EXPECT_EQ(ledger.destroyed.load(), ledger.created.load());
}

TEST(AtomicRcuHandle, KeepsCurrentSnapshotWhileRetireRingIsFull) {
    Ledger ledger;
    SpscRetireRing ring;
    AtomicRcuHandle<Snapshot> handle(ring);
    uint64_t revision = 0;
    for (std::size_t i = 0; i <= SpscRetireRing::kCapacity; ++i) {
        handle.publish(std::make_shared<const Snapshot>(ledger, ++revision));
        ASSERT_EQ(handle.acquire()->revision(), revision);
    }
    ASSERT_FALSE(ring.can_retire());
    handle.publish(std::make_shared<const Snapshot>(ledger, revision + 1));
    EXPECT_EQ(handle.acquire()->revision(), revision);
    EXPECT_EQ(ledger.destroyed.load(), 0U);
    EXPECT_EQ(ring.drain(), SpscRetireRing::kCapacity);
    EXPECT_EQ(handle.acquire()->revision(), revision + 1);
}

TEST(AtomicRcuHandle, SharedSnapshotOutlivesReclamation) {
    Ledger ledger;
    SpscRetireRing ring;
    AtomicRcuHandle<Snapshot> handle(ring);
    auto undo_entry = std::make_shared<const Snapshot>(ledger, 1);
    handle.publish(undo_entry);
    EXPECT_NE(handle.acquire(), nullptr);
    handle.publish(std::make_shared<const Snapshot>(ledger, 2));
    EXPECT_NE(handle.acquire(), nullptr);
    EXPECT_EQ(ring.drain(), 1U);
    EXPECT_EQ(undo_entry.use_count(), 1);
    EXPECT_TRUE(undo_entry->intact());
    EXPECT_EQ(ledger.destroyed.load(), 0U);
}

TEST(ReclamationWorker, UnregisterAndDestructionDrainEverything) {
    Ledger ledger;
    SpscRetireRing first;
    SpscRetireRing second;
    AtomicRcuHandle<Snapshot> first_handle(first);
    AtomicRcuHandle<Snapshot> second_handle(second);
    const auto retire_one = [&](AtomicRcuHandle<Snapshot>& handle) {
        for (uint64_t i = 0; i < 2; ++i) {
            handle.publish(std::make_shared<const Snapshot>(ledger, i));
            EXPECT_NE(handle.acquire(), nullptr);
        }
    };
    {
        ReclamationWorker worker;
        worker.register_ring(first);
        worker.register_ring(second);
        retire_one(first_handle);
        worker.unregister_ring(first);
        EXPECT_GE(worker.reclaimed_count(), 1U);
        EXPECT_GE(ledger.destroyed.load(), 1U);
        retire_one(second_handle);
    }
    EXPECT_EQ(ledger.destroyed.load(), 2U);
}

// Ten million simulated callbacks against a publisher that replaces the snapshot continuously.
TEST(ReclamationWorkerStress, AudioThreadNeverAllocatesOrFrees) {
    constexpr uint64_t kCallbacks = 10'000'000;
    Ledger ledger;
    uint64_t corrupt = 0;
    uint64_t backwards = 0;
    uint64_t adopted = 0;
    std::size_t audio_allocations = 0;
    std::size_t audio_deallocations = 0;
    uint64_t reclaimed = 0;
    {
        SpscRetireRing ring;
        ReclamationWorker worker;
        worker.register_ring(ring);
        AtomicRcuHandle<Snapshot> handle(ring);
        handle.publish(std::make_shared<const Snapshot>(ledger, 1));
        std::atomic<bool> done{false};

        std::thread audio([&] {
            t_is_audio_thread = true;
            const ScopedRtAllocationTrap trap{TrapMode::Count};
            uint64_t last_revision = 0;
            for (uint64_t i = 0; i < kCallbacks; ++i) {
                const Snapshot* const snapshot = handle.acquire();
                const uint64_t revision = snapshot->revision();
                corrupt += snapshot->intact() ? 0U : 1U;
                backwards += revision < last_revision ? 1 : 0;
                adopted += revision != last_revision ? 1 : 0;
                last_revision = revision;
            }
            audio_allocations = trap.allocations();
            audio_deallocations = trap.deallocations();
            done.store(true, std::memory_order_release);
        });
        for (uint64_t revision = 2; !done.load(std::memory_order_acquire); ++revision) {
            handle.publish(std::make_shared<const Snapshot>(ledger, revision));
        }
        audio.join();
        worker.unregister_ring(ring);
        reclaimed = worker.reclaimed_count();
    }
    EXPECT_EQ(corrupt, 0U);
    EXPECT_EQ(backwards, 0U);
    EXPECT_GT(adopted, 1U);
    EXPECT_EQ(reclaimed, adopted - 1) << "every replaced snapshot goes through the worker";
    EXPECT_EQ(audio_allocations, 0U);
    EXPECT_EQ(audio_deallocations, 0U);
    EXPECT_EQ(ledger.destroyed_on_audio_thread.load(), 0U);
    EXPECT_EQ(ledger.destroyed.load(), ledger.created.load()) << "no snapshot may leak";
}

} // namespace
