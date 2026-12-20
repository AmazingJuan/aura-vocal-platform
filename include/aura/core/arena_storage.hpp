#pragma once
#include "aura/core/preallocated_arena.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace aura::core {

// Cache-line aligned heap backing for a PreallocatedArena. Construct and destroy it on a
// non-real-time thread only.
class ArenaStorage {
  public:
    explicit ArenaStorage(std::size_t bytes)
        : lines_((bytes + kCacheLineBytes - 1) / kCacheLineBytes) {}

    [[nodiscard]] std::span<std::byte> bytes() noexcept {
        return std::as_writable_bytes(std::span<CacheLine>{lines_});
    }

  private:
    struct alignas(kCacheLineBytes) CacheLine {
        std::array<std::byte, kCacheLineBytes> data{};
    };
    std::vector<CacheLine> lines_;
};

} // namespace aura::core
