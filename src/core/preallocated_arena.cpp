#include "aura/core/preallocated_arena.hpp"

#include <bit>
#include <cstdint>
#include <cstring>

namespace aura::core {

PreallocatedArena::PreallocatedArena(std::span<std::byte> backing) noexcept : backing_(backing) {}

void* PreallocatedArena::allocate_aligned(std::size_t bytes, std::size_t alignment) noexcept {
    if (backing_.data() == nullptr || !std::has_single_bit(alignment)) {
        exhausted_ = true;
        return nullptr;
    }
    const std::size_t misalignment =
        static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(backing_.data() + used_bytes_)) &
        (alignment - 1);
    const std::size_t padding = misalignment == 0 ? 0 : alignment - misalignment;
    const std::size_t available = backing_.size() - used_bytes_;

    // Compared piecewise so that huge requests cannot wrap around.
    if (padding > available || bytes > available - padding) {
        exhausted_ = true;
        return nullptr;
    }
    std::byte* const block = backing_.data() + used_bytes_ + padding;
    std::memset(block, 0, bytes);
    used_bytes_ += padding + bytes;
    return block;
}

void PreallocatedArena::reset() noexcept {
    used_bytes_ = 0;
    exhausted_ = false;
}

} // namespace aura::core
