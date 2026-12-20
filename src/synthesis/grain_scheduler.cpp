#include "aura/synthesis/grain_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::synthesis {

namespace {

constexpr double kFallPeriods = 1.2; // The open phase after the closure outlasts the rise
constexpr double kMinWindowSum = 0.2;
constexpr double kMaxRealignment = 0.01; // Of a period, 17 cents

} // namespace

std::size_t GrainScheduler::required_arena_bytes() noexcept {
    return core::PreallocatedArena::span_bytes<double>(kWindowSteps + 2);
}

bool GrainScheduler::prepare(double lookahead, core::PreallocatedArena& arena) noexcept {
    window_ = arena.allocate_span<double>(kWindowSteps + 2);
    for (std::size_t i = 0; i < window_.size(); ++i) {
        const double position = std::min(1.0, static_cast<double>(i) / kWindowSteps);
        window_[i] = 0.5 + 0.5 * std::cos(std::numbers::pi * position);
    }
    lookahead_ = lookahead - FractionalReader::kLookaheadSamples;
    reset();
    return !window_.empty() && lookahead_ > 0.0;
}

double GrainScheduler::window(double position) const noexcept AURA_RT_SAFE {
    const double steps = position * static_cast<double>(kWindowSteps);
    const auto index = static_cast<std::size_t>(steps);
    const double blend = steps - static_cast<double>(index);
    return window_[index] + blend * (window_[index + 1] - window_[index]);
}

void GrainScheduler::add(const Grain& grain) noexcept AURA_RT_SAFE {
    if (count_ == kMaxGrains) { // Out of reach for ratios within the limits; drop the oldest
        std::copy(grains_.begin() + 1, grains_.end(), grains_.begin());
        --count_;
    }
    grains_[count_++] = grain;
    last_mark_ = grain.output_mark;
}

void GrainScheduler::start(double time, const PitchMarkTracker& marks) noexcept AURA_RT_SAFE {
    reset();
    const double period = marks.period();
    const double newest = marks.mark_at_or_before(time + period);
    for (int age = 2; age >= 0; --age) {
        const double mark = newest - age * period;
        add({mark, mark, period, kFallPeriods * period, 1.0});
    }
}

void GrainScheduler::schedule(double time, const PitchMarkTracker& marks,
                              const GrainSettings& settings) noexcept AURA_RT_SAFE {
    const double ratio = std::clamp(settings.pitch_ratio, kMinRatio, kMaxRatio);
    const double period = marks.period();
    const double spacing = period / ratio;
    const double rise = settings.is_resampling ? spacing : std::min(period, spacing);
    Grain grain;
    grain.rise = rise;
    grain.fall = settings.is_resampling ? spacing : kFallPeriods * rise;
    grain.read_rate = settings.is_resampling ? ratio : 1.0;
    // A resampled grain reads ahead of the output at one of its ends.
    const double reach = lookahead_ - std::abs(grain.read_rate - 1.0) * spacing;
    for (std::size_t i = 0; i < kMaxGrains; ++i) {
        grain.output_mark = last_mark_ + spacing;
        if (time < grain.output_mark - rise) {
            return;
        }
        grain.input_mark =
            marks.mark_at_or_before(grain.output_mark + std::min(reach, 0.5 * period));
        if (std::abs(ratio - 1.0) < kNeutralRatio) {
            // Slide back onto the input, towards the nearer of the two marks around.
            const double offset = grain.output_mark - grain.input_mark;
            const double goal =
                offset > 0.5 * period ? grain.input_mark + period : grain.input_mark;
            const double limit = kMaxRealignment * period;
            const double distance = goal - grain.output_mark;
            if (std::abs(distance) <= limit) {
                grain.output_mark = goal;
                grain.input_mark = goal;
                grain.read_rate = 1.0;
            } else {
                grain.output_mark += std::copysign(limit, distance);
            }
        }
        add(grain);
    }
}

GrainScheduler::Output GrainScheduler::process(double time, double newest_time,
                                               const PitchMarkTracker& marks,
                                               const GrainSettings& settings,
                                               const FractionalReader& reader,
                                               std::span<const float> excitation,
                                               const float* direct) noexcept AURA_RT_SAFE {
    schedule(time, marks, settings);
    Output output;
    double window_sum = 0.0;
    std::size_t kept = 0;
    for (std::size_t i = 0; i < count_; ++i) {
        const Grain grain = grains_[i];
        const double offset = time - grain.output_mark;
        if (offset >= grain.fall) {
            continue;
        }
        grains_[kept++] = grain;
        if (offset <= -grain.rise) {
            continue;
        }
        const double weight = window(offset < 0.0 ? -offset / grain.rise : offset / grain.fall);
        const double position = grain.input_mark + offset * grain.read_rate;
        const auto taps = reader.weights_at(newest_time - position, excitation.size());
        if (settings.needs_excitation) {
            output.excitation +=
                weight * static_cast<double>(FractionalReader::read(excitation.data(), taps));
        }
        if (settings.needs_direct) {
            output.direct += weight * static_cast<double>(FractionalReader::read(direct, taps));
        }
        window_sum += weight;
    }
    count_ = kept;
    const double scale = 1.0 / std::max(window_sum, kMinWindowSum);
    output.excitation *= scale;
    output.direct *= scale;
    return output;
}

bool GrainScheduler::is_aligned() const noexcept AURA_RT_SAFE {
    return std::all_of(grains_.begin(), grains_.begin() + static_cast<std::ptrdiff_t>(count_),
                       [](const Grain& grain) {
                           return grain.output_mark == grain.input_mark && grain.read_rate == 1.0;
                       });
}

} // namespace aura::synthesis
