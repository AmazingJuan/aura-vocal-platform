#pragma once
#include "aura/analysis/neural_pitch_prior.hpp"
#include "aura/analysis/pitch_verifier_spectrum.hpp"
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::analysis {

// AuraPitchVerifier-RT: a convolutional network over the pitch axis of the three newest
// PitchVerifierSpectrum frames.
class PitchVerifierNetwork {
  public:
    static constexpr std::size_t kPitchBins = PitchVerifierSpectrum::kPitchBins;
    static constexpr std::size_t kClasses = 4; // Silence, Unvoiced, Modal, VocalFryM0
    static constexpr std::size_t kContextFrames = 3;

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Every frame must be pushed; infer() may be skipped for frames whose answer is not needed.
    void push_features(std::span<const float> features) noexcept AURA_RT_SAFE;
    void infer() noexcept AURA_RT_SAFE;

    [[nodiscard]] std::span<const float> pitch_logits() const noexcept { return pitch_logits_; }
    [[nodiscard]] std::span<const float> class_logits() const noexcept { return class_logits_; }
    // Summary of the last inference; the caller fills in the sample position.
    [[nodiscard]] NeuralPitchPrior prior() const noexcept AURA_RT_SAFE;

  private:
    struct Layer {
        std::span<const float> weights;
        std::span<const float> bias;
    };
    struct Block {
        Layer depthwise; // Over neighbouring pitch positions
        Layer pointwise;
    };
    static constexpr std::size_t kBlocks = 6;

    Layer stem_;
    std::array<Block, kBlocks> blocks_;
    Layer pitch_;
    Layer classes_;
    std::span<float> context_; // [pitch bin][lag * 7 + harmonic], with two bins of zeros around
    std::span<float> current_; // [position][channel], with zeros around
    std::span<float> next_;
    std::span<float> pitch_logits_;
    std::array<float, kClasses> class_logits_{};
};

} // namespace aura::analysis
