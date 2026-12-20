#pragma once
#include "aura/core/neural_kernels.hpp"
#include "aura/core/preallocated_arena.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::analysis::detail {

[[nodiscard]] inline float decode_weight(uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline float decode_weight(uint16_t bits) noexcept {
    const int exponent = (bits >> 10) & 0x1F;
    const int mantissa = bits & 0x3FF;
    const float magnitude = exponent == 0
                                ? std::ldexp(static_cast<float>(mantissa), -24)
                                : std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
    return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// Arena bytes of an `inputs` x `outputs` matrix, or of a bias vector when inputs is 1.
[[nodiscard]] constexpr std::size_t weight_bytes(std::size_t inputs, std::size_t outputs) noexcept {
    return core::PreallocatedArena::span_bytes<float>(inputs * core::padded_lanes(outputs));
}

// Reads the tensors of an exported PyTorch model in manifest order and rearranges them into the
// padded [input][output] layout of neural_kernels.hpp.
template <typename Bits> class WeightReader {
  public:
    WeightReader(std::span<const Bits> values, core::PreallocatedArena& arena) noexcept
        : values_(values), arena_(arena) {}

    // PyTorch shape [outputs][channels][taps]; inputs are ordered [tap][channel]. With one tap
    // this is a dense matrix, with one channel a depthwise convolution.
    [[nodiscard]] std::span<const float> matrix(std::size_t outputs, std::size_t channels,
                                                std::size_t taps = 1) noexcept {
        const std::size_t stride = core::padded_lanes(outputs);
        const auto target = arena_.allocate_span<float>(channels * taps * stride);
        const auto source = take(outputs * channels * taps);
        if (target.empty() || source.empty()) {
            return {};
        }
        for (std::size_t o = 0; o < outputs; ++o) {
            for (std::size_t c = 0; c < channels; ++c) {
                for (std::size_t t = 0; t < taps; ++t) {
                    target[(t * channels + c) * stride + o] =
                        decode_weight(source[(o * channels + c) * taps + t]);
                }
            }
        }
        return target;
    }
    [[nodiscard]] std::span<const float> bias(std::size_t outputs) noexcept {
        return matrix(outputs, 1);
    }
    // Stacks `gates` blocks of `outputs` rows, each block padded on its own.
    [[nodiscard]] std::span<const float> gated_matrix(std::size_t gates, std::size_t outputs,
                                                      std::size_t inputs) noexcept {
        const std::size_t padded = core::padded_lanes(outputs);
        const auto target = arena_.allocate_span<float>(inputs * gates * padded);
        const auto source = take(gates * outputs * inputs);
        if (target.empty() || source.empty()) {
            return {};
        }
        for (std::size_t g = 0; g < gates; ++g) {
            for (std::size_t o = 0; o < outputs; ++o) {
                for (std::size_t i = 0; i < inputs; ++i) {
                    target[i * gates * padded + g * padded + o] =
                        decode_weight(source[(g * outputs + o) * inputs + i]);
                }
            }
        }
        return target;
    }

    // True if every weight was read exactly once.
    [[nodiscard]] bool is_complete() const noexcept { return is_valid_ && values_.empty(); }

  private:
    [[nodiscard]] std::span<const Bits> take(std::size_t count) noexcept {
        if (count > values_.size()) {
            is_valid_ = false;
            return {};
        }
        const auto taken = values_.first(count);
        values_ = values_.subspan(count);
        return taken;
    }

    std::span<const Bits> values_;
    core::PreallocatedArena& arena_;
    bool is_valid_ = true;
};

} // namespace aura::analysis::detail
