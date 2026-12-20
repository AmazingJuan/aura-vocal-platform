#include "aura/analysis/pitch_verifier_network.hpp"

#include "analysis/detail/embedded_weights.hpp"
#include "analysis/detail/weight_reader.hpp"
#include "aura/core/neural_kernels.hpp"
#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace aura::analysis {

namespace {

using Arena = core::PreallocatedArena;
using detail::weight_bytes;
using Network = PitchVerifierNetwork;

constexpr std::size_t kHarmonics = PitchVerifierSpectrum::kHarmonics.size();
constexpr std::size_t kInputs = kHarmonics * Network::kContextFrames;
constexpr std::size_t kStemTaps = 5;
constexpr std::size_t kStemPad = kStemTaps / 2;
constexpr std::size_t kStemChannels = 48;
constexpr std::size_t kStemPositions = Network::kPitchBins / 2;

struct BlockShape {
    std::size_t inputs;
    std::size_t outputs;
    std::size_t taps;
    std::size_t stride;
};
constexpr std::array<BlockShape, 6> kShapes{{{kStemChannels, 64, 5, 2},
                                             {64, 128, 5, 2},
                                             {128, 128, 9, 1},
                                             {128, 128, 9, 1},
                                             {128, 128, 9, 1},
                                             {128, 128, 9, 1}}};
constexpr std::size_t kChannels = 128;
constexpr std::size_t kPositions = kStemPositions / 4;
constexpr std::size_t kBinsPerPosition = Network::kPitchBins / kPositions;

// Rows of zeros on both sides of every feature map, enough for the widest kernel.
constexpr std::size_t kPadRows = 4;
constexpr std::size_t kContextSize = (Network::kPitchBins + 2 * kStemPad) * kInputs;
constexpr std::size_t kMapSize =
    std::max((kStemPositions + 2 * kPadRows) * kStemChannels,
             std::max((kStemPositions / 2 + 2 * kPadRows) * kShapes[0].outputs,
                      (kPositions + 2 * kPadRows) * kChannels));

} // namespace

std::size_t PitchVerifierNetwork::required_arena_bytes() noexcept {
    std::size_t bytes = weight_bytes(kStemTaps * kInputs, kStemChannels) +
                        weight_bytes(1, kStemChannels) + weight_bytes(kChannels, kBinsPerPosition) +
                        weight_bytes(1, kBinsPerPosition) + weight_bytes(kChannels, kClasses) +
                        weight_bytes(1, kClasses) + Arena::span_bytes<float>(kContextSize) +
                        2 * Arena::span_bytes<float>(kMapSize) +
                        Arena::span_bytes<float>(kPitchBins);
    for (const BlockShape& shape : kShapes) {
        bytes += weight_bytes(shape.taps, shape.inputs) + weight_bytes(1, shape.inputs) +
                 weight_bytes(shape.inputs, shape.outputs) + weight_bytes(1, shape.outputs);
    }
    return bytes;
}

bool PitchVerifierNetwork::prepare(Arena& arena) noexcept {
    detail::WeightReader reader(detail::weights_of_AuraPitchVerifierRT(), arena);
    const auto read_layer = [&](std::size_t outputs, std::size_t channels, std::size_t taps) {
        Layer layer;
        layer.weights = reader.matrix(outputs, channels, taps);
        layer.bias = reader.bias(outputs);
        return layer;
    };
    stem_ = read_layer(kStemChannels, kInputs, kStemTaps);
    for (std::size_t i = 0; i < kBlocks; ++i) {
        blocks_[i].depthwise = read_layer(kShapes[i].inputs, 1, kShapes[i].taps);
        blocks_[i].pointwise = read_layer(kShapes[i].outputs, kShapes[i].inputs, 1);
    }
    pitch_ = read_layer(kBinsPerPosition, kChannels, 1);
    classes_ = read_layer(kClasses, kChannels, 1);
    context_ = arena.allocate_span<float>(kContextSize);
    current_ = arena.allocate_span<float>(kMapSize);
    next_ = arena.allocate_span<float>(kMapSize);
    pitch_logits_ = arena.allocate_span<float>(kPitchBins);
    core::initialize_simd_dispatch();
    return reader.is_complete() && !arena.exhausted();
}

void PitchVerifierNetwork::reset() noexcept AURA_RT_SAFE {
    std::ranges::fill(context_, 0.0F);
    std::ranges::fill(pitch_logits_, 0.0F);
    class_logits_.fill(0.0F);
}

void PitchVerifierNetwork::push_features(std::span<const float> features) noexcept AURA_RT_SAFE {
    for (std::size_t p = 0; p < kPitchBins; ++p) {
        const auto row = context_.subspan((kStemPad + p) * kInputs, kInputs);
        std::copy_backward(row.begin(), row.end() - kHarmonics, row.end());
        for (std::size_t h = 0; h < kHarmonics; ++h) {
            row[h] = features[h * kPitchBins + p];
        }
    }
}

void PitchVerifierNetwork::infer() noexcept AURA_RT_SAFE {
    const auto map_row = [](std::span<float> map, std::size_t position, std::size_t channels) {
        return map.subspan((kPadRows + position) * channels, channels);
    };
    // Feature maps share their buffers, so the rows behind the last position need clearing.
    const auto clear_padding = [](std::span<float> map, std::size_t positions,
                                  std::size_t channels) {
        std::ranges::fill(map.first(kPadRows * channels), 0.0F);
        std::ranges::fill(map.subspan((kPadRows + positions) * channels, kPadRows * channels),
                          0.0F);
    };

    std::size_t positions = kStemPositions;
    for (std::size_t p = 0; p < positions; ++p) {
        const auto output = map_row(current_, p, kStemChannels);
        core::matrix_vector(stem_.weights, stem_.bias,
                            context_.subspan(2 * p * kInputs, kStemTaps * kInputs), output);
        core::relu(output);
    }
    clear_padding(current_, positions, kStemChannels);

    for (std::size_t i = 0; i < kBlocks; ++i) {
        const BlockShape& shape = kShapes[i];
        const Block& block = blocks_[i];
        positions /= shape.stride;
        for (std::size_t p = 0; p < positions; ++p) {
            std::array<float, kChannels> filtered; // Written in full below
            const auto depth = std::span{filtered}.first(shape.inputs);
            const std::size_t first_row = kPadRows + p * shape.stride - shape.taps / 2;
            core::depthwise_sum(block.depthwise.weights, block.depthwise.bias,
                                &current_[first_row * shape.inputs], depth);
            const auto output = map_row(next_, p, shape.outputs);
            core::matrix_vector(block.pointwise.weights, block.pointwise.bias, depth, output);
            core::relu(output);
            if (shape.stride == 1) { // Residual connection
                const auto input = map_row(current_, p, shape.inputs);
                for (std::size_t c = 0; c < output.size(); ++c) {
                    output[c] += input[c];
                }
            }
        }
        std::swap(current_, next_);
        clear_padding(current_, positions, shape.outputs);
    }

    std::array<float, kChannels> mean{};
    std::array<float, core::kNeuralLanes> padded{};
    for (std::size_t p = 0; p < kPositions; ++p) {
        const auto row = map_row(current_, p, kChannels);
        core::matrix_vector(pitch_.weights, pitch_.bias, row, padded);
        std::copy_n(padded.begin(), kBinsPerPosition, &pitch_logits_[p * kBinsPerPosition]);
        for (std::size_t c = 0; c < kChannels; ++c) {
            mean[c] += row[c] / static_cast<float>(kPositions);
        }
    }
    core::matrix_vector(classes_.weights, classes_.bias, mean, padded);
    std::copy_n(padded.begin(), kClasses, class_logits_.begin());
}

NeuralPitchPrior PitchVerifierNetwork::prior() const noexcept AURA_RT_SAFE {
    constexpr auto kBins = static_cast<int>(kPitchBins);
    constexpr auto kOctaveBins =
        static_cast<int>(1200.0 / PitchVerifierSpectrum::kCentsPerBin + 0.5);
    constexpr int kPeakHalfWidth = 2;
    const auto highest = std::ranges::max_element(pitch_logits_);
    const auto peak = static_cast<int>(highest - pitch_logits_.begin());
    float total = 0.0F;
    for (const float logit : pitch_logits_) {
        total += std::exp(logit - *highest);
    }
    // Probability around a bin, and the mean distance from it.
    const auto around = [&](int centre) {
        std::pair<float, float> mass_and_offset{0.0F, 0.0F};
        for (int offset = -kPeakHalfWidth; offset <= kPeakHalfWidth; ++offset) {
            const int bin = centre + offset;
            if (bin >= 0 && bin < kBins) {
                const float mass =
                    std::exp(pitch_logits_[static_cast<std::size_t>(bin)] - *highest);
                mass_and_offset.first += mass;
                mass_and_offset.second += mass * static_cast<float>(offset);
            }
        }
        return mass_and_offset;
    };
    const auto [mass, offset] = around(peak);
    const double position = static_cast<double>(peak) + static_cast<double>(offset / mass);

    const float strongest = std::ranges::max(class_logits_);
    std::array<float, kClasses> classes{};
    float class_total = 0.0F;
    for (std::size_t i = 0; i < kClasses; ++i) {
        classes[i] = std::exp(class_logits_[i] - strongest);
        class_total += classes[i];
    }
    return {.f0_prior_hz = static_cast<float>(
                PitchVerifierSpectrum::kMinPitchHz *
                std::exp2(position * PitchVerifierSpectrum::kCentsPerBin / 1200.0)),
            .voicing_prob = (classes[2] + classes[3]) / class_total,
            .octave_up_prob = around(peak + kOctaveBins).first / total,
            .octave_down_prob = around(peak - kOctaveBins).first / total};
}

} // namespace aura::analysis
