#pragma once
#include "aura/core/types.hpp"
#include "aura/synthesis/fractional_reader.hpp"
#include "aura/synthesis/pitch_mark_tracker.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace aura::synthesis {

struct GrainSettings {
    double pitch_ratio = 1.0;
    // Classic snap: grains are resampled by the pitch ratio, so the formants move along.
    bool is_resampling = false;
    bool needs_excitation = true;
    bool needs_direct = true;
};

// Pitch-synchronous overlap-add. Every grain copies one glottal cycle around an input mark to an
// output mark; the output marks are spaced by the wanted period. Both times count host samples of
// the low band.
class GrainScheduler {
  public:
    static constexpr double kMinRatio = 0.5;
    static constexpr double kMaxRatio = 2.0;
    static constexpr double kNeutralRatio = 1.0e-4;

    struct Output {
        double excitation = 0.0;
        double direct = 0.0;
    };

    [[nodiscard]] static std::size_t required_arena_bytes() noexcept;
    // `lookahead` is how much newer than the output time the newest low-band sample is.
    [[nodiscard]] bool prepare(double lookahead, core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE { count_ = 0; }

    // Covers `time` with unshifted grains, so the output starts out equal to the input.
    void start(double time, const PitchMarkTracker& marks) noexcept AURA_RT_SAFE;
    void move_next_mark(double shift) noexcept AURA_RT_SAFE { last_mark_ += shift; }

    [[nodiscard]] Output process(double time, double newest_time, const PitchMarkTracker& marks,
                                 const GrainSettings& settings, const FractionalReader& reader,
                                 std::span<const float> excitation,
                                 const float* direct) noexcept AURA_RT_SAFE;

    // True while every sounding grain sits where it was taken from.
    [[nodiscard]] bool is_aligned() const noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kMaxGrains = 12;
    static constexpr std::size_t kWindowSteps = 1024;

    struct Grain {
        double output_mark = 0.0;
        double input_mark = 0.0;
        double rise = 1.0; // Window length before and after the mark
        double fall = 1.0;
        double read_rate = 1.0;
    };

    void add(const Grain& grain) noexcept AURA_RT_SAFE;
    void schedule(double time, const PitchMarkTracker& marks,
                  const GrainSettings& settings) noexcept AURA_RT_SAFE;
    [[nodiscard]] double window(double position) const noexcept AURA_RT_SAFE;

    std::span<double> window_; // Falling half of a Hann window
    std::array<Grain, kMaxGrains> grains_{};
    std::size_t count_ = 0;
    double last_mark_ = 0.0;
    double lookahead_ = 0.0;
};

} // namespace aura::synthesis
