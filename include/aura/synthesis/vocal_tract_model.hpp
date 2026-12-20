#pragma once
#include "aura/core/real_fft.hpp"
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::synthesis {

// Pitch-adaptive linear prediction of the vocal tract, with a second, formant-shifted copy for the
// synthesis side. The analysis segment ends on a glottal mark and spans whole periods, so a steady
// voice yields the same model in every period.
class VocalTractModel {
  public:
    static constexpr std::size_t kMaxOrder = 48;
    // Formants that move down by a factor r need an all-pole model of order P / r (ADR-012).
    static constexpr std::size_t kMaxForwardOrder = 128;

    struct Segment {
        double end_age_samples = 0.0; // Age of the glottal mark that ends the segment
        double period_samples = 0.0;  // 0 when unvoiced
    };
    struct Frame {
        std::array<double, kMaxOrder> inverse{};        // a[1..P] of A(z) = 1 + sum a[k] z^-k
        std::array<double, kMaxForwardOrder> forward{}; // The same for the formant-shifted tract
        std::size_t forward_order = 0;
        double forward_gain = 1.0; // Keeps the loudness when formants move
    };

    [[nodiscard]] static std::size_t max_segment_samples(double sample_rate_hz,
                                                         double max_period) noexcept;
    [[nodiscard]] static std::size_t required_arena_bytes(double sample_rate_hz,
                                                          double max_period) noexcept;
    [[nodiscard]] bool prepare(double sample_rate_hz, double max_period,
                               core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    [[nodiscard]] std::size_t order() const noexcept AURA_RT_SAFE { return order_; }

    // Factor on all formant frequencies; 1 leaves them alone.
    void set_formant_ratio(double ratio) noexcept AURA_RT_SAFE;
    [[nodiscard]] bool is_warping() const noexcept AURA_RT_SAFE { return is_warping_; }

    // Call once per sample, with time counting up from 0. `low_band` is newest first.
    void advance(int64_t time, const float* low_band, const Segment& segment) noexcept AURA_RT_SAFE;
    // The model that was in force at `time`, at most 8 ms back.
    [[nodiscard]] const Frame& frame_at(int64_t time) const noexcept AURA_RT_SAFE;

  private:
    static constexpr std::size_t kFrames = 16;
    static constexpr int kStepsPerFit = 5;

    void fit(const float* low_band, const Segment& segment) noexcept AURA_RT_SAFE;
    void apply_window(const float* samples, double offset, double length,
                      std::size_t count) noexcept AURA_RT_SAFE;
    void warp_target() noexcept AURA_RT_SAFE;
    void update_warp_curve() noexcept AURA_RT_SAFE;
    void smooth() noexcept AURA_RT_SAFE;

    core::RealFft fft_;
    std::span<double> segment_;
    std::span<float> spectrum_;
    std::span<float> warped_;
    std::span<double> warp_curve_;
    std::span<Frame> frames_;
    // Reflection coefficients: any mixture of stable models is stable in this form.
    std::array<double, kMaxOrder> target_{};
    std::array<double, kMaxOrder> state_{};
    std::array<double, kMaxForwardOrder> warped_target_{};
    std::array<double, kMaxForwardOrder> warped_state_{};
    double sample_rate_hz_ = 0.0;
    double decay_ = 0.0;  // Of the memory, per hop
    double energy_ = 0.0; // Of the latest segment
    double remembered_energy_ = 0.0;
    double formant_ratio_ = 1.0;
    double curve_ratio_ = 0.0; // Formant ratio that warp_curve_ was made for
    int64_t hop_ = 1;
    std::size_t order_ = 0;
    std::size_t forward_order_ = 0;
    std::size_t max_segment_ = 0;
    int steps_until_fit_ = 0;
    bool is_warping_ = false;
};

} // namespace aura::synthesis
