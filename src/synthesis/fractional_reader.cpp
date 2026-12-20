#include "aura/synthesis/fractional_reader.hpp"

#include "core/detail/kaiser.hpp"

namespace aura::synthesis {

namespace {
constexpr double kBeta = 8.0;
constexpr std::size_t kNewerTaps = FractionalReader::kTaps / 2 - 1; // On the newer side
} // namespace

std::size_t FractionalReader::required_arena_bytes() noexcept {
    return core::PreallocatedArena::span_bytes<float>((kPhases + 1) * kTaps);
}

bool FractionalReader::prepare(core::PreallocatedArena& arena) noexcept {
    table_ = arena.allocate_span<float>((kPhases + 1) * kTaps);
    if (table_.empty()) {
        return false;
    }
    for (std::size_t phase = 0; phase <= kPhases; ++phase) {
        std::array<double, kTaps> row{};
        double sum = 0.0;
        for (std::size_t k = 0; k < kTaps; ++k) {
            const double distance = static_cast<double>(phase) / kPhases +
                                    static_cast<double>(kNewerTaps) - static_cast<double>(k);
            row[k] = core::detail::sinc(distance) *
                     core::detail::kaiser(distance / (kTaps / 2.0), kBeta);
            sum += row[k];
        }
        for (std::size_t k = 0; k < kTaps; ++k) {
            table_[phase * kTaps + k] = static_cast<float>(row[k] / sum);
        }
    }
    return true;
}

FractionalReader::Weights
FractionalReader::weights_at(double age, std::size_t history_size) const noexcept AURA_RT_SAFE {
    Weights weights;
    if (!(age >= static_cast<double>(kNewerTaps)) ||
        age + kLookaheadSamples >= static_cast<double>(history_size)) {
        return weights;
    }
    const auto whole = static_cast<std::size_t>(age);
    const double position = (age - static_cast<double>(whole)) * static_cast<double>(kPhases);
    const auto phase = static_cast<std::size_t>(position);
    const auto blend = static_cast<float>(position - static_cast<double>(phase));
    const float* const row = table_.data() + phase * kTaps;
    for (std::size_t k = 0; k < kTaps; ++k) {
        weights.taps[k] = row[k] + blend * (row[k + kTaps] - row[k]);
    }
    weights.newest = whole - kNewerTaps;
    weights.is_inside = true;
    return weights;
}

} // namespace aura::synthesis
