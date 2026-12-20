#include "aura/core/real_fft.hpp"

#include <pffft/pffft.h>

namespace aura::core {

namespace {
constexpr std::size_t kMaxSize = std::size_t{1} << 26U; // PFFFT's own limit
} // namespace

void RealFft::SetupDeleter::operator()(PFFFT_Setup* setup) const noexcept {
    pffft_destroy_setup(setup);
}

bool RealFft::is_supported_size(std::size_t size) noexcept {
    if (size == 0 || size > kMaxSize || size % 32 != 0) {
        return false;
    }
    for (const std::size_t factor : {std::size_t{2}, std::size_t{3}, std::size_t{5}}) {
        while (size % factor == 0) {
            size /= factor;
        }
    }
    return size == 1;
}

std::size_t RealFft::required_arena_bytes(std::size_t size) noexcept {
    return PreallocatedArena::span_bytes<float>(size);
}

bool RealFft::prepare(std::size_t size, PreallocatedArena& arena) noexcept {
    setup_.reset();
    work_ = {};
    if (!is_supported_size(size)) {
        return false;
    }
    setup_.reset(pffft_new_setup(static_cast<int>(size), PFFFT_REAL));
    if (setup_ == nullptr) {
        return false;
    }
    work_ = arena.allocate_span<float>(size);
    return !work_.empty();
}

void RealFft::forward(std::span<const float> time,
                      std::span<float> spectrum) noexcept AURA_RT_SAFE {
    pffft_transform_ordered(setup_.get(), time.data(), spectrum.data(), work_.data(),
                            PFFFT_FORWARD);
}

void RealFft::inverse(std::span<const float> spectrum,
                      std::span<float> time) noexcept AURA_RT_SAFE {
    pffft_transform_ordered(setup_.get(), spectrum.data(), time.data(), work_.data(),
                            PFFFT_BACKWARD);
    const float scale = 1.0F / static_cast<float>(size());
    for (float& sample : time.first(size())) {
        sample *= scale;
    }
}

} // namespace aura::core
