#include "aura/analysis/burg_ar_model.hpp"

#include <algorithm>

namespace aura::analysis {

std::size_t BurgArModel::required_arena_bytes(std::size_t max_window) noexcept {
    return 2 * core::PreallocatedArena::span_bytes<double>(max_window);
}

bool BurgArModel::prepare(std::size_t max_window, core::PreallocatedArena& arena) noexcept {
    forward_ = arena.allocate_span<double>(max_window);
    backward_ = arena.allocate_span<double>(max_window);
    reset();
    return !forward_.empty() && !backward_.empty();
}

void BurgArModel::reset() noexcept AURA_RT_SAFE {
    coefficients_ = {1.0};
}

void BurgArModel::fit(std::span<const float> window) noexcept AURA_RT_SAFE {
    const std::size_t count = window.size();
    if (count <= kOrder || count > forward_.size() || count > backward_.size()) {
        return;
    }
    std::copy_n(window.data(), count, forward_.data());
    std::copy_n(window.data(), count, backward_.data());
    coefficients_ = {1.0};
    for (std::size_t order = 1; order <= kOrder; ++order) {
        double cross = 0.0;
        double energy = 1.0e-30; // Silence gives a zero reflection instead of 0 / 0
        for (std::size_t n = order; n < count; ++n) {
            cross += forward_[n] * backward_[n - 1];
            energy += forward_[n] * forward_[n] + backward_[n - 1] * backward_[n - 1];
        }
        const double reflection = -2.0 * cross / energy;

        std::array<double, kOrder + 1> updated = coefficients_;
        for (std::size_t k = 1; k <= order; ++k) {
            updated[k] += reflection * coefficients_[order - k];
        }
        coefficients_ = updated;

        // Downwards, because backward_[n] is rebuilt from the previous stage's backward_[n - 1].
        for (std::size_t n = count - 1; n >= order; --n) {
            const double forward = forward_[n];
            const double backward = backward_[n - 1];
            forward_[n] = forward + reflection * backward;
            backward_[n] = backward + reflection * forward;
        }
    }
}

double BurgArModel::residual(const float* newest_first) const noexcept AURA_RT_SAFE {
    double error = 0.0;
    for (std::size_t k = 0; k <= kOrder; ++k) {
        error += coefficients_[k] * static_cast<double>(newest_first[k]);
    }
    return error;
}

} // namespace aura::analysis
