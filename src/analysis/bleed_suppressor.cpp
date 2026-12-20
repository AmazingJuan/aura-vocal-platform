#include "aura/analysis/bleed_suppressor.hpp"

namespace aura::analysis {

std::size_t BleedSuppressor::required_arena_bytes() noexcept {
    return BleedSpectrum::required_arena_bytes() + BleedNetwork::required_arena_bytes() +
           BleedMaskFilter::required_arena_bytes();
}

bool BleedSuppressor::prepare(core::PreallocatedArena& arena) noexcept {
    const bool has_spectrum = spectrum_.prepare(arena);
    const bool has_network = network_.prepare(arena);
    const bool has_filter = filter_.prepare(arena);
    position_ = 0;
    is_enabled_ = false;
    is_running_ = false;
    return has_spectrum && has_network && has_filter;
}

void BleedSuppressor::reset() noexcept AURA_RT_SAFE {
    spectrum_.reset();
    network_.reset();
    filter_.reset();
    position_ = 0;
    is_running_ = false;
}

float BleedSuppressor::process(float sample) noexcept AURA_RT_SAFE {
    hop_[position_] = sample;
    const float output = filter_.process(sample);
    if (++position_ == hop_.size()) {
        position_ = 0;
        complete_hop();
    }
    return output;
}

void BleedSuppressor::complete_hop() noexcept AURA_RT_SAFE {
    if (!is_enabled_) {
        if (is_running_) {
            filter_.set_identity();
            is_running_ = false;
        }
        return;
    }
    if (!is_running_) {
        spectrum_.reset();
        network_.reset();
        is_running_ = true;
    }
    std::array<float, BleedBands::kBands> features;  // Written in full below
    std::array<float, BleedBands::kBands> log_gains; // Written in full below
    spectrum_.process(hop_, features);
    network_.process(features, log_gains);
    filter_.set_log_gains(log_gains);
}

} // namespace aura::analysis
