#pragma once
#include "aura/analysis/bleed_mask.hpp"
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <cstddef>
#include <span>

namespace aura::analysis {

// AuraBleedSidechain-RT: two causal separable convolutions, a GRU and a dense layer. Turns one
// BleedSpectrum frame into the band gains that keep the voice and remove the bleed.
class BleedNetwork {
  public:
    static constexpr std::size_t kBands = BleedBands::kBands;
    static constexpr double kMaxCutDb = 40.0;

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;
    // Both spans hold kBands values; the gains are natural logarithms in [-kMaxCutDb, 0] dB.
    void process(std::span<const float> features, std::span<float> log_gains) noexcept AURA_RT_SAFE;

  private:
    // Depthwise over time, then pointwise with ReLU.
    struct SeparableConv {
        std::span<const float> depthwise;
        std::span<const float> depthwise_bias;
        std::span<const float> pointwise;
        std::span<const float> pointwise_bias;
        std::span<float> history; // [tap][channel], newest last

        void process(std::span<const float> input, std::span<float> output) noexcept AURA_RT_SAFE;
    };
    void update_gru(std::span<const float> input) noexcept AURA_RT_SAFE;

    SeparableConv conv1_;
    SeparableConv conv2_;
    std::span<const float> input_weights_; // Reset, update and candidate gates
    std::span<const float> input_bias_;
    std::span<const float> state_weights_;
    std::span<const float> state_bias_;
    std::span<const float> output_weights_;
    std::span<const float> output_bias_;
    std::span<float> state_;
    std::span<float> from_input_;
    std::span<float> from_state_;
};

} // namespace aura::analysis
