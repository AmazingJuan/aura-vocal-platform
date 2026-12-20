#pragma once
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <span>
#include <type_traits>

namespace aura::core {

// Wait-free single-producer / single-consumer FIFO. Every call finishes in a bounded number of
// steps; a full or empty ring is reported through the return value, never waited on.
// Cursors count monotonically and are masked on access, so all slots are usable.
template <typename T> class SpscRingBuffer {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(std::atomic<std::size_t>::is_always_lock_free);

  public:
    SpscRingBuffer() noexcept = default;
    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    // Capacity is rounded up to a power of two.
    [[nodiscard]] static constexpr std::size_t
    required_arena_bytes(std::size_t min_capacity) noexcept {
        return PreallocatedArena::span_bytes<T>(std::bit_ceil(min_capacity));
    }
    void prepare(std::size_t min_capacity, PreallocatedArena& arena) noexcept {
        attach(arena.allocate_span<T>(std::bit_ceil(min_capacity)));
    }
    // Uses caller-owned storage whose size is zero or a power of two.
    void attach(std::span<T> storage) noexcept {
        slots_ = std::has_single_bit(storage.size()) ? storage : std::span<T>{};
        reset();
    }
    // Discards all content. Neither side may be active.
    void reset() noexcept AURA_RT_SAFE {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        producer_tail_cache_ = 0;
        consumer_head_cache_ = 0;
    }

    [[nodiscard]] std::size_t capacity() const noexcept AURA_RT_SAFE { return slots_.size(); }

    // Producer: copies in as many leading elements as fit and returns that count.
    [[nodiscard]] std::size_t push(std::span<const T> source) noexcept AURA_RT_SAFE {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t count = std::min(source.size(), free_slots(head, source.size()));
        if (count == 0) {
            return 0;
        }
        const std::size_t start = head & (slots_.size() - 1);
        const std::size_t first = std::min(count, slots_.size() - start);
        std::copy_n(source.data(), first, slots_.data() + start);
        std::copy_n(source.data() + first, count - first, slots_.data());
        head_.store(head + count, std::memory_order_release);
        return count;
    }
    [[nodiscard]] bool try_push(const T& value) noexcept AURA_RT_SAFE {
        return push(std::span<const T>{&value, 1}) == 1;
    }
    // Producer: true if at least one push is guaranteed to succeed.
    [[nodiscard]] bool can_push() noexcept AURA_RT_SAFE {
        return free_slots(head_.load(std::memory_order_relaxed), 1) > 0;
    }

    // Consumer: moves out up to destination.size() elements in order and returns the count.
    [[nodiscard]] std::size_t pop(std::span<T> destination) noexcept AURA_RT_SAFE {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (consumer_head_cache_ - tail < destination.size()) {
            consumer_head_cache_ = head_.load(std::memory_order_acquire);
        }
        const std::size_t count = std::min(destination.size(), consumer_head_cache_ - tail);
        if (count == 0) {
            return 0;
        }
        const std::size_t start = tail & (slots_.size() - 1);
        const std::size_t first = std::min(count, slots_.size() - start);
        std::copy_n(slots_.data() + start, first, destination.data());
        std::copy_n(slots_.data(), count - first, destination.data() + first);
        tail_.store(tail + count, std::memory_order_release);
        return count;
    }
    [[nodiscard]] bool try_pop(T& value) noexcept AURA_RT_SAFE {
        return pop(std::span<T>{&value, 1}) == 1;
    }

  private:
    // Re-reads the consumer cursor only when the cached one cannot satisfy the request, which
    // keeps the shared cache line quiet in steady state.
    [[nodiscard]] std::size_t free_slots(std::size_t head,
                                         std::size_t wanted) noexcept AURA_RT_SAFE {
        if (slots_.size() - (head - producer_tail_cache_) < wanted) {
            producer_tail_cache_ = tail_.load(std::memory_order_acquire);
        }
        return slots_.size() - (head - producer_tail_cache_);
    }

    std::span<T> slots_;
    alignas(kCacheLineBytes) std::atomic<std::size_t> head_{0}; // Written by the producer
    std::size_t producer_tail_cache_ = 0;
    alignas(kCacheLineBytes) std::atomic<std::size_t> tail_{0}; // Written by the consumer
    std::size_t consumer_head_cache_ = 0;
};

} // namespace aura::core
