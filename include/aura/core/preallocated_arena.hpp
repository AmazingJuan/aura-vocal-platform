#pragma once
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

namespace aura::core {

inline constexpr std::size_t kCacheLineBytes = 64;

// Linear bump allocator over caller-owned memory, used exclusively during prepare().
// Every block is zero-filled. Failure is sticky: after any rejected request exhausted()
// stays true until reset(), so an owner can validate a whole prepare() chain once.
class PreallocatedArena {
  public:
    explicit PreallocatedArena(std::span<std::byte> backing) noexcept;

    PreallocatedArena(const PreallocatedArena&) = delete;
    PreallocatedArena& operator=(const PreallocatedArena&) = delete;

    // Returns nullptr when the arena is full or `alignment` is not a power of two.
    [[nodiscard]] void* allocate_aligned(std::size_t bytes,
                                         std::size_t alignment = kCacheLineBytes) noexcept;

    // Cache-line aligned array of `count` zero-initialised elements; empty span on failure.
    template <typename T> [[nodiscard]] std::span<T> allocate_span(std::size_t count) noexcept {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                      "the arena never runs constructors or destructors");
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            exhausted_ = true;
            return {};
        }
        constexpr std::size_t kAlignment =
            alignof(T) > kCacheLineBytes ? alignof(T) : kCacheLineBytes;
        auto* const data = static_cast<T*>(allocate_aligned(count * sizeof(T), kAlignment));
        return data == nullptr ? std::span<T>{} : std::span<T>{data, count};
    }

    // Arena bytes consumed by allocate_span<T>(count) when the backing is cache-line aligned.
    // required_arena_bytes() implementations sum this so that budgets are exact.
    template <typename T>
    [[nodiscard]] static constexpr std::size_t span_bytes(std::size_t count) noexcept {
        static_assert(alignof(T) <= kCacheLineBytes);
        return (count * sizeof(T) + kCacheLineBytes - 1) / kCacheLineBytes * kCacheLineBytes;
    }

    // Rewinds to empty. Previously returned pointers must no longer be used.
    void reset() noexcept;

    [[nodiscard]] std::size_t bytes_used() const noexcept { return used_bytes_; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return backing_.size(); }
    [[nodiscard]] bool exhausted() const noexcept { return exhausted_; }

  private:
    std::span<std::byte> backing_;
    std::size_t used_bytes_ = 0;
    bool exhausted_ = false;
};

} // namespace aura::core

namespace aura {
using core::PreallocatedArena;
} // namespace aura
