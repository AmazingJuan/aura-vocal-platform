#pragma once
#include "aura/analysis/burg_ar_model.hpp"
#include "aura/analysis/latency_profile.hpp"
#include "aura/core/newest_first_history.hpp"
#include "aura/core/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace aura::analysis {

struct GlottalEpoch {
    double time_samples = 0.0; // Closure instant on the 16 kHz input timeline, sub-sample
    double amplitude = 0.0;    // Height of the residual pulse
};

// Glottal closure detector. A zero-frequency filter finds one coarse instant per pitch period; its
// distance to the closure depends on pitch and voice quality, so the closure itself is taken from
// the AR(10) residual pulse nearby (ADR-008).
class ZffEpochDetector {
  public:
    // Up to this pitch closures are located within +-1.5 samples. Above it the residual pulse of a
    // period can be weaker than its neighbours' formant ringing, and a wrong one may be picked.
    static constexpr double kMaxAccurateF0Hz = 280.0;

    [[nodiscard]] static std::size_t required_arena_bytes(LatencyProfile profile) noexcept;
    [[nodiscard]] bool prepare(LatencyProfile profile, core::PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // `period_samples` is the current pitch period, or 0 when unvoiced, which yields no epochs.
    [[nodiscard]] std::optional<GlottalEpoch> process(float sample,
                                                      double period_samples) noexcept AURA_RT_SAFE;

    // AR(10) prediction residual, newest first; holds PhonationClassifier::required_history().
    [[nodiscard]] const double* residual() const noexcept AURA_RT_SAFE { return residual_.data(); }

  private:
    struct Resonator {
        double y1 = 0.0;
        double y2 = 0.0;
    };
    struct Trend {
        core::NewestFirstHistory<double> history;
        double sum = 0.0;
    };
    struct Search {
        bool active = false;
        double last_candidate = 0.0; // Search ends once this instant has been examined
        double best_time = 0.0;
        double best_amplitude = 0.0;
        double reference_amplitude = 0.0;
    };

    void adapt(double period_samples) noexcept AURA_RT_SAFE;
    [[nodiscard]] double zero_frequency_filter(double sample) noexcept AURA_RT_SAFE;
    void begin_search(double crossing_time, double period_samples) noexcept AURA_RT_SAFE;
    // Keeps the residual value from `age` samples ago if it is the highest peak of this search.
    void examine(std::size_t age) noexcept AURA_RT_SAFE;
    [[nodiscard]] std::optional<GlottalEpoch> finish_search() noexcept AURA_RT_SAFE;

    core::NewestFirstHistory<float> input_;
    core::NewestFirstHistory<double> residual_;
    std::array<Resonator, 2> resonators_{};
    std::array<Trend, 2> trends_{};
    BurgArModel model_;
    Search search_;
    std::size_t max_period_ = 0;
    std::size_t trend_window_ = 0;
    std::size_t until_adapt_ = 0;
    double pole_radius_ = 0.0;
    double previous_input_ = 0.0;
    double previous_filtered_ = 0.0;
    double last_time_ = 0.0; // Residual peak of the previous epoch, uncompensated
    bool has_last_ = false;
    int64_t now_ = -1;
};

} // namespace aura::analysis
