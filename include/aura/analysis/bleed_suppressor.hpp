#pragma once
#include "aura/analysis/bleed_mask.hpp"
#include "aura/analysis/bleed_network.hpp"
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <array>
#include <cstddef>

namespace aura::analysis {

// Removes drums and other bleed from the 16 kHz analysis sidechain without adding delay. It never
// sees the audio that the listener hears.
class BleedSuppressor {
  public:
    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept; // Starts disabled
    void reset() noexcept AURA_RT_SAFE;                                  // Keeps the enabled state

    // Takes effect at the next 2 ms hop, with a short crossfade. Disabled, samples pass unchanged
    // and the network does not run.
    void set_enabled(bool is_enabled) noexcept AURA_RT_SAFE { is_enabled_ = is_enabled; }
    [[nodiscard]] float process(float sample) noexcept AURA_RT_SAFE;

  private:
    void complete_hop() noexcept AURA_RT_SAFE;

    BleedSpectrum spectrum_;
    BleedNetwork network_;
    BleedMaskFilter filter_;
    std::array<float, BleedBands::kHop> hop_{};
    std::size_t position_ = 0;
    bool is_enabled_ = false;
    bool is_running_ = false;
};

} // namespace aura::analysis
