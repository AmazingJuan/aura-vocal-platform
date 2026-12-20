#include "lf_vocal_synth.hpp"

#include "lf_pulse.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

namespace aura::research {

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

bool in_range(double value, double low, double high) noexcept {
    return value >= low && value <= high; // False for NaN
}

bool is_valid(const LfVocalSpec& spec) noexcept {
    const double max_formant_hz = 0.45 * spec.sample_rate_hz;
    for (std::size_t i = 0; i < kNumFormants; ++i) {
        if (!in_range(spec.formant_start_hz[i], 50.0, max_formant_hz) ||
            !in_range(spec.formant_end_hz[i], 50.0, max_formant_hz) ||
            !in_range(spec.bandwidth_hz[i], 10.0, 2000.0)) {
            return false;
        }
    }
    return in_range(spec.sample_rate_hz, 16000.0, 192000.0) &&
           in_range(spec.duration_sec, 1.0e-3, 600.0) && in_range(spec.f0_hz, 20.0, 2500.0) &&
           in_range(spec.glide_st_per_sec, -120.0, 120.0) &&
           in_range(std::abs(spec.glide_st_per_sec) * spec.duration_sec, 0.0, 48.0) &&
           in_range(spec.vibrato_rate_hz, 0.0, 20.0) &&
           in_range(spec.vibrato_depth_cents, 0.0, 400.0) &&
           in_range(spec.rd, LfPulse::kMinRd, LfPulse::kMaxRd) &&
           in_range(spec.period_doubling, 0.0, 0.45) &&
           in_range(spec.amplitude_alternation, 0.0, 0.95) &&
           in_range(spec.voicing_level, 0.0, 1.0) && in_range(spec.aspiration_level, 0.0, 1.0);
}

double f0_at(const LfVocalSpec& spec, double time_sec) noexcept {
    const double cents =
        100.0 * spec.glide_st_per_sec * time_sec +
        spec.vibrato_depth_cents * std::sin(kTwoPi * spec.vibrato_rate_hz * time_sec);
    return spec.f0_hz * std::exp2(cents / 1200.0);
}

// Cycles completed between two nearby instants, by Simpson's rule. Over one sample its error is
// below double rounding for every modulation rate this model allows.
double cycles_between(const LfVocalSpec& spec, double from_sec, double to_sec) noexcept {
    return (to_sec - from_sec) / 6.0 *
           (f0_at(spec, from_sec) + 4.0 * f0_at(spec, 0.5 * (from_sec + to_sec)) +
            f0_at(spec, to_sec));
}

struct Cycle {
    double start = 0.0; // In nominal cycles since t = 0
    double length = 1.0;
    double amplitude = 1.0;
};

Cycle cycle_at_index(const LfVocalSpec& spec, int64_t index) noexcept {
    const bool is_second = index % 2 != 0;
    const double nominal = static_cast<double>(index);
    return is_second ? Cycle{nominal + spec.period_doubling, 1.0 - spec.period_doubling,
                             1.0 - spec.amplitude_alternation}
                     : Cycle{nominal, 1.0 + spec.period_doubling, 1.0};
}

// Instant inside [from_sec, from_sec + step_sec] at which `cycles` more cycles have elapsed.
double solve_elapsed(const LfVocalSpec& spec, double from_sec, double cycles) noexcept {
    double elapsed_sec = cycles / f0_at(spec, from_sec);
    for (int i = 0; i < 8; ++i) {
        const double now = from_sec + elapsed_sec;
        elapsed_sec -= (cycles_between(spec, from_sec, now) - cycles) / f0_at(spec, now);
    }
    return from_sec + elapsed_sec;
}

void add_voicing(const LfVocalSpec& spec, LfVocal& vocal) {
    const LfPulse pulse(spec.rd);
    const double step_sec = 1.0 / spec.sample_rate_hz;
    int64_t index = 0;
    Cycle cycle = cycle_at_index(spec, index);
    double phase = 0.0;
    bool closure_pending = true;
    for (std::size_t n = 0; n < vocal.excitation.size(); ++n) {
        const double time_sec = static_cast<double>(n) / spec.sample_rate_hz;
        while (phase >= cycle.start + cycle.length) {
            cycle = cycle_at_index(spec, ++index);
            closure_pending = true;
        }
        vocal.f0_hz[n] = f0_at(spec, time_sec);
        vocal.excitation[n] = spec.voicing_level * cycle.amplitude *
                              pulse.evaluate((phase - cycle.start) / cycle.length);

        // At up to 2.5 kHz and 16 kHz sampling a cycle still spans several samples, so a sample
        // interval holds at most one closure.
        const double next_phase = phase + cycles_between(spec, time_sec, time_sec + step_sec);
        double closure = cycle.start + pulse.closure_phase() * cycle.length;
        double amplitude = cycle.amplitude;
        if (!closure_pending) {
            const Cycle following = cycle_at_index(spec, index + 1);
            closure = following.start + pulse.closure_phase() * following.length;
            amplitude = following.amplitude;
        }
        if (closure >= phase && closure < next_phase) {
            vocal.gci_time_sec.push_back(solve_elapsed(spec, time_sec, closure - phase));
            vocal.gci_amplitude.push_back(spec.voicing_level * amplitude);
            closure_pending = false;
        }
        phase = next_phase;
    }
}

void add_aspiration(const LfVocalSpec& spec, LfVocal& vocal) {
    // Raw generator bits rather than a std distribution, whose output differs between libraries.
    std::mt19937 rng(spec.seed);
    for (double& sample : vocal.excitation) {
        const double uniform = static_cast<double>(rng()) * 0x1.0p-31 - 1.0;
        sample += spec.aspiration_level * uniform;
    }
}

void apply_tract(const LfVocalSpec& spec, LfVocal& vocal, std::vector<double>& output) {
    struct State {
        double y1 = 0.0;
        double y2 = 0.0;
    };
    std::array<State, kNumFormants> states;
    std::array<double, kNumFormants> radius{};
    for (std::size_t i = 0; i < kNumFormants; ++i) {
        radius[i] = std::exp(-std::numbers::pi * spec.bandwidth_hz[i] / spec.sample_rate_hz);
    }
    const double count = static_cast<double>(output.size());
    for (std::size_t n = 0; n < output.size(); ++n) {
        const double progress = static_cast<double>(n) / count;
        double sample = vocal.excitation[n];
        for (std::size_t i = 0; i < kNumFormants; ++i) {
            const double frequency_hz =
                std::lerp(spec.formant_start_hz[i], spec.formant_end_hz[i], progress);
            vocal.formants_hz[n * kNumFormants + i] = frequency_hz;
            const double b1 =
                2.0 * radius[i] * std::cos(kTwoPi * frequency_hz / spec.sample_rate_hz);
            const double b2 = -radius[i] * radius[i];
            const double y = (1.0 - b1 - b2) * sample + b1 * states[i].y1 + b2 * states[i].y2;
            states[i] = {y, states[i].y1};
            sample = y;
        }
        output[n] = sample;
    }
}

} // namespace

std::optional<LfVocal> synthesize_lf_vocal(const LfVocalSpec& spec) {
    if (!is_valid(spec)) {
        return std::nullopt;
    }
    const auto count =
        static_cast<std::size_t>(std::llround(spec.duration_sec * spec.sample_rate_hz));
    LfVocal vocal;
    vocal.audio.resize(count);
    vocal.excitation.resize(count);
    vocal.f0_hz.resize(count);
    vocal.formants_hz.resize(count * kNumFormants);
    if (spec.voicing_level > 0.0) {
        add_voicing(spec, vocal);
    }
    if (spec.aspiration_level > 0.0) {
        add_aspiration(spec, vocal);
    }
    std::vector<double> output(count);
    apply_tract(spec, vocal, output);

    double peak = 0.0;
    for (const double sample : output) {
        peak = std::max(peak, std::abs(sample));
    }
    const double gain = peak > 0.0 ? 0.5 / peak : 0.0;
    std::ranges::transform(output, vocal.audio.begin(),
                           [gain](double sample) { return static_cast<float>(gain * sample); });
    return vocal;
}

} // namespace aura::research
