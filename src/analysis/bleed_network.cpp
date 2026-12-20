#include "aura/analysis/bleed_network.hpp"

#include "analysis/detail/embedded_weights.hpp"
#include "analysis/detail/weight_reader.hpp"
#include "aura/core/neural_kernels.hpp"
#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <numbers>

namespace aura::analysis {

namespace {

using Arena = core::PreallocatedArena;
using detail::weight_bytes;

constexpr std::size_t kBands = BleedNetwork::kBands;
constexpr std::size_t kTaps1 = 5;
constexpr std::size_t kTaps2 = 3;
constexpr std::size_t kChannels = 64;
constexpr std::size_t kState = 124;
constexpr std::size_t kGates = 3;
constexpr std::size_t kPaddedState = core::padded_lanes(kState);
static_assert(core::padded_lanes(kBands) == kBands && core::padded_lanes(kChannels) == kChannels);

constexpr std::size_t conv_bytes(std::size_t inputs, std::size_t taps) noexcept {
    return weight_bytes(taps, inputs) + weight_bytes(1, inputs) + weight_bytes(inputs, kChannels) +
           weight_bytes(1, kChannels) + Arena::span_bytes<float>(taps * inputs);
}

} // namespace

std::size_t BleedNetwork::required_arena_bytes() noexcept {
    return conv_bytes(kBands, kTaps1) + conv_bytes(kChannels, kTaps2) +
           weight_bytes(kChannels, kGates * kPaddedState) +
           weight_bytes(kState, kGates * kPaddedState) +
           2 * weight_bytes(1, kGates * kPaddedState) + weight_bytes(kState, kBands) +
           weight_bytes(1, kBands) + Arena::span_bytes<float>(kPaddedState) +
           2 * Arena::span_bytes<float>(kGates * kPaddedState);
}

bool BleedNetwork::prepare(Arena& arena) noexcept {
    detail::WeightReader reader(detail::weights_of_AuraBleedSidechainRT(), arena);
    const auto read_conv = [&](std::size_t inputs, std::size_t taps) {
        SeparableConv conv;
        conv.depthwise = reader.matrix(inputs, 1, taps);
        conv.depthwise_bias = reader.bias(inputs);
        conv.pointwise = reader.matrix(kChannels, inputs);
        conv.pointwise_bias = reader.bias(kChannels);
        conv.history = arena.allocate_span<float>(taps * inputs);
        return conv;
    };
    conv1_ = read_conv(kBands, kTaps1);
    conv2_ = read_conv(kChannels, kTaps2);
    input_weights_ = reader.gated_matrix(kGates, kState, kChannels);
    state_weights_ = reader.gated_matrix(kGates, kState, kState);
    input_bias_ = reader.gated_matrix(kGates, kState, 1);
    state_bias_ = reader.gated_matrix(kGates, kState, 1);
    output_weights_ = reader.matrix(kBands, kState);
    output_bias_ = reader.bias(kBands);
    state_ = arena.allocate_span<float>(kPaddedState);
    from_input_ = arena.allocate_span<float>(kGates * kPaddedState);
    from_state_ = arena.allocate_span<float>(kGates * kPaddedState);
    core::initialize_simd_dispatch();
    return reader.is_complete() && !arena.exhausted();
}

void BleedNetwork::reset() noexcept AURA_RT_SAFE {
    std::ranges::fill(conv1_.history, 0.0F);
    std::ranges::fill(conv2_.history, 0.0F);
    std::ranges::fill(state_, 0.0F);
}

void BleedNetwork::SeparableConv::process(std::span<const float> input,
                                          std::span<float> output) noexcept AURA_RT_SAFE {
    const std::size_t channels = input.size();
    std::copy(history.begin() + static_cast<std::ptrdiff_t>(channels), history.end(),
              history.begin());
    std::ranges::copy(input, history.end() - static_cast<std::ptrdiff_t>(channels));
    std::array<float, kChannels> filtered; // Written in full below
    const auto depth = std::span{filtered}.first(channels);
    core::depthwise_sum(depthwise, depthwise_bias, history.data(), depth);
    core::matrix_vector(pointwise, pointwise_bias, depth, output);
    core::relu(output);
}

// The PyTorch GRU: r and z are sigmoid gates, and the reset gate scales W_h h + b_h.
void BleedNetwork::update_gru(std::span<const float> input) noexcept AURA_RT_SAFE {
    core::matrix_vector(input_weights_, input_bias_, input, from_input_);
    core::matrix_vector(state_weights_, state_bias_, state_.first(kState), from_state_);
    const auto gates = from_input_.first(2 * kPaddedState);
    for (std::size_t i = 0; i < gates.size(); ++i) {
        gates[i] += from_state_[i];
    }
    core::sigmoid(gates);
    const auto update = from_input_.subspan(kPaddedState, kPaddedState);
    const auto candidate = from_input_.subspan(2 * kPaddedState, kPaddedState);
    const auto recurrent = from_state_.subspan(2 * kPaddedState, kPaddedState);
    for (std::size_t i = 0; i < kPaddedState; ++i) {
        candidate[i] += gates[i] * recurrent[i];
    }
    core::hyperbolic_tangent(candidate);
    for (std::size_t i = 0; i < kPaddedState; ++i) {
        state_[i] = (1.0F - update[i]) * candidate[i] + update[i] * state_[i];
    }
}

void BleedNetwork::process(std::span<const float> features,
                           std::span<float> log_gains) noexcept AURA_RT_SAFE {
    std::array<float, kChannels> first;  // Written in full below
    std::array<float, kChannels> second; // Written in full below
    conv1_.process(features, first);
    conv2_.process(first, second);
    update_gru(second);
    core::matrix_vector(output_weights_, output_bias_, state_.first(kState), log_gains);
    core::sigmoid(log_gains);
    constexpr auto kScale = static_cast<float>(-kMaxCutDb * std::numbers::ln10 / 20.0);
    for (float& gain : log_gains) {
        gain *= kScale;
    }
}

} // namespace aura::analysis
