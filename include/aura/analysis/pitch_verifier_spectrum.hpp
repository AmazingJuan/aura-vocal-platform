#pragma once
#include "aura/core/real_fft.hpp"
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::analysis {

// Input of the pitch verifier, computed on its worker every 8 ms: the log power spectrum of the
// newest 64 ms, read at multiples of 360 candidate pitches spaced 20 cents apart from 46 Hz.
class PitchVerifierSpectrum {
  public:
    static constexpr std::size_t kWindow = 1024;
    static constexpr std::size_t kHop = 128;
    static constexpr std::size_t kPitchBins = 360;
    static constexpr double kMinPitchHz = 46.0;
    static constexpr double kCentsPerBin = 20.0;
    static constexpr double kMaxFrequencyHz = 7500.0; // The decimator rolls off above
    static constexpr std::array<double, 7> kHarmonics{0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    static constexpr std::size_t kFeatures = kHarmonics.size() * kPitchBins;
    static constexpr double kPowerFloor = 1.0e-10;

    static void fill_window(std::span<float> window) noexcept; // Periodic Hann, kWindow values
    // FFT bin, with fraction, behind every [harmonic][pitch] feature; -1 above kMaxFrequencyHz.
    static void fill_positions(std::span<float> positions) noexcept;

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    [[nodiscard]] bool prepare(core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;
    // `hop` holds kHop samples. `features` receives kFeatures values of 0.1 * ln(power) + 1.
    void process(std::span<const float> hop, std::span<float> features) noexcept AURA_RT_SAFE;

  private:
    core::RealFft fft_;
    std::span<float> window_;
    std::span<float> positions_;
    std::span<float> history_;
    std::span<float> work_;
    std::span<float> log_power_;
};

} // namespace aura::analysis
