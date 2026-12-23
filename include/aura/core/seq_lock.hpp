#pragma once
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace aura::core {

// Single-writer, multi-reader latest-value register. Both sides are wait-free: the writer never
// waits for readers, and a reader gives up after two retries and keeps its cached value.
//
// The payload lives in atomic words, so a torn read is detected and discarded rather than being a
// data race. Publishing each word with release and reading it with acquire guarantees that a
// reader which saw any word of a newer write also sees that write's odd sequence number; no
// stand-alone fences are needed, which ThreadSanitizer could not model.
template <typename T> class SeqLock {
    static_assert(std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T>);
    static_assert(std::atomic<uint64_t>::is_always_lock_free);

  public:
    static constexpr int kMaxRetries = 2;

    SeqLock() noexcept : SeqLock(T{}) {}
    explicit SeqLock(const T& initial) noexcept { store(initial); }
    SeqLock(const SeqLock&) = delete;
    SeqLock& operator=(const SeqLock&) = delete;

    void store(const T& value) noexcept AURA_RT_SAFE {
        Words words{};
        std::memcpy(words.data(), static_cast<const void*>(&value), sizeof(T));
        const uint64_t sequence = sequence_.load(std::memory_order_relaxed);
        sequence_.store(sequence + 1, std::memory_order_relaxed); // Odd: write in progress
        for (std::size_t i = 0; i < kNumWords; ++i) {
            payload_[i].store(words[i], std::memory_order_release);
        }
        sequence_.store(sequence + 2, std::memory_order_release);
    }

    // Overwrites `cached` with the latest value and returns true, or returns false and leaves
    // `cached` untouched when the writer interfered with every attempt.
    [[nodiscard]] bool try_load(T& cached) const noexcept AURA_RT_SAFE {
        for (int attempt = 0; attempt <= kMaxRetries; ++attempt) {
            const uint64_t before = sequence_.load(std::memory_order_acquire);
            if ((before & 1U) != 0) {
                continue;
            }
            Words words;
            for (std::size_t i = 0; i < kNumWords; ++i) {
                words[i] = payload_[i].load(std::memory_order_acquire);
            }
            if (sequence_.load(std::memory_order_relaxed) == before) {
                std::memcpy(static_cast<void*>(&cached), words.data(), sizeof(T));
                return true;
            }
        }
        return false;
    }

  private:
    static constexpr std::size_t kNumWords = (sizeof(T) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
    using Words = std::array<uint64_t, kNumWords>;

    alignas(kCacheLineBytes) std::atomic<uint64_t> sequence_{0};
    std::array<std::atomic<uint64_t>, kNumWords> payload_{};
};

} // namespace aura::core
