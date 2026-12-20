#pragma once
#include "aura/core/real_fft.hpp"
#include "aura/core/types.hpp"

#include <cstddef>
#include <span>

namespace aura::analysis {

// Shared definition of the bleed model's input and output on the 16 kHz sidechain: 8 ms frames
// every 2 ms, and 32 bands spaced on the ERB scale but never narrower than one FFT bin.
struct BleedBands {
    static constexpr std::size_t kWindow = 128;
    static constexpr std::size_t kHop = 32;
    static constexpr std::size_t kBins = kWindow / 2 + 1;
    static constexpr std::size_t kBands = 32;
    static constexpr double kPowerFloor = 1.0e-10;

    static void fill_window(std::span<float> window) noexcept; // Periodic Hann, kWindow values
    // Row-major [band][bin] triangles. Each bin's weights add up to 1, so the same matrix pools
    // power into bands and interpolates band gains back to bins.
    static void fill_weights(std::span<float> weights) noexcept;
};

// Turns the newest 8 ms into the network input: 0.1 * ln(band power + floor) + 1.
class BleedSpectrum {
  public:
    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;
    // `hop` holds BleedBands::kHop samples, `features` receives BleedBands::kBands values.
    void process(std::span<const float> hop, std::span<float> features) noexcept AURA_RT_SAFE;

  private:
    core::RealFft fft_;
    std::span<float> window_;
    std::span<float> weights_;
    std::span<float> history_;
    std::span<float> work_;
};

// Applies band gains as a minimum-phase FIR filter, which adds no block delay to the sidechain.
// Gains computed from one hop act on the next one.
class BleedMaskFilter {
  public:
    static constexpr std::size_t kTaps = 64;
    static constexpr std::size_t kFadeSamples = 16;

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;
    // Natural-log gains, one per band, for the hops that follow. Call between hops only.
    void set_log_gains(std::span<const float> log_gains) noexcept AURA_RT_SAFE;
    // Lets the following hops pass unchanged. Call between hops only.
    void set_identity() noexcept AURA_RT_SAFE;
    // Filters one sample; every BleedBands::kHop samples complete a hop.
    [[nodiscard]] float process(float sample) noexcept AURA_RT_SAFE;

  private:
    core::RealFft fft_;
    std::span<float> weights_;
    std::span<float> spectrum_;
    std::span<float> cepstrum_;
    std::span<float> taps_; // Time-reversed
    std::span<float> previous_taps_;
    std::span<float> history_;
    std::size_t position_ = 0; // Within the current hop
};

} // namespace aura::analysis
