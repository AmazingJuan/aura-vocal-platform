#pragma once
#include "aura/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace aura::analysis {

// The last `size` values as one contiguous array, newest first. Each value is stored twice, so no
// window ever wraps around.
template <typename T> class NewestFirstHistory {
  public:
    [[nodiscard]] static constexpr std::size_t required_arena_bytes(std::size_t size) noexcept {
        return core::PreallocatedArena::span_bytes<T>(2 * size);
    }

    [[nodiscard]] bool prepare(std::size_t size, core::PreallocatedArena& arena) noexcept {
        storage_ = arena.allocate_span<T>(2 * size);
        size_ = storage_.size() / 2;
        position_ = 0;
        return !storage_.empty();
    }

    void reset() noexcept AURA_RT_SAFE {
        std::fill_n(storage_.data(), storage_.size(), T{});
        position_ = 0;
    }

    void push(T value) noexcept AURA_RT_SAFE {
        position_ = (position_ == 0 ? size_ : position_) - 1;
        storage_[position_] = value;
        storage_[position_ + size_] = value;
    }

    // data()[k] is the value pushed k calls before the latest one, for k < size.
    [[nodiscard]] const T* data() const noexcept AURA_RT_SAFE {
        return storage_.data() + position_;
    }

  private:
    std::span<T> storage_;
    std::size_t size_ = 0;
    std::size_t position_ = 0;
};

} // namespace aura::analysis
