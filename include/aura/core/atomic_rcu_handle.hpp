#pragma once
#include "aura/core/spsc_retire_ring.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>

namespace aura::core {

// Hands immutable copy-on-write snapshots from one publishing thread to one real-time reader.
//
// The reader only ever sees raw references; the shared_ptr that keeps a snapshot alive sits in a
// heap node whose ownership moves publisher -> reader -> retire ring. The reader therefore never
// touches a reference count and can never run a destructor. Snapshots published faster than the
// reader polls are coalesced and freed by the publisher.
template <typename T> class AtomicRcuHandle {
  public:
    // `retire_ring` must belong to the reader's thread and outlive this handle.
    explicit AtomicRcuHandle(SpscRetireRing& retire_ring) noexcept : retire_ring_(retire_ring) {}
    // Off the real-time thread, once the reader has stopped.
    ~AtomicRcuHandle() {
        destroy_node(pending_.load(std::memory_order_acquire));
        destroy_node(current_);
    }
    AtomicRcuHandle(const AtomicRcuHandle&) = delete;
    AtomicRcuHandle& operator=(const AtomicRcuHandle&) = delete;

    // Publisher thread; allocates. Returns the generation assigned to the snapshot.
    uint64_t publish(std::shared_ptr<const T> snapshot) {
        const uint64_t generation = ++last_generation_;
        auto node = std::make_unique<Node>(Node{std::move(snapshot), generation});
        destroy_node(pending_.exchange(node.release(), std::memory_order_acq_rel));
        return generation;
    }

    // Real-time thread: adopts the newest snapshot, if any, and returns the one in force (nullptr
    // before the first). Valid until the next call. With a full retire ring the swap is postponed,
    // so the previous snapshot stays in force instead of leaking or being freed here.
    [[nodiscard]] const T* acquire() noexcept AURA_RT_SAFE {
        if (pending_.load(std::memory_order_relaxed) != nullptr &&
            (current_ == nullptr || retire_ring_.can_retire())) {
            Node* const retiring =
                std::exchange(current_, pending_.exchange(nullptr, std::memory_order_acquire));
            if (retiring != nullptr) {
                // Cannot fail: this thread is the only producer and has just seen a free slot.
                static_cast<void>(retire_ring_.try_retire({retiring, &destroy_node}));
            }
        }
        return current_ == nullptr ? nullptr : current_->snapshot.get();
    }

    // Real-time thread: generation of the snapshot in force, 0 before the first.
    [[nodiscard]] uint64_t current_generation() const noexcept AURA_RT_SAFE {
        return current_ == nullptr ? 0 : current_->generation;
    }

  private:
    struct Node {
        std::shared_ptr<const T> snapshot;
        uint64_t generation = 0;
    };
    static void destroy_node(void* node) noexcept {
        const std::unique_ptr<Node> owned(static_cast<Node*>(node));
    }

    SpscRetireRing& retire_ring_;
    uint64_t last_generation_ = 0; // Publisher only
    alignas(kCacheLineBytes) std::atomic<Node*> pending_{nullptr};
    alignas(kCacheLineBytes) Node* current_ = nullptr; // Reader only
};

} // namespace aura::core
