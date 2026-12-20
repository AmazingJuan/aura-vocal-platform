#pragma once
#include "aura/core/arena_storage.hpp"
#include "aura/core/real_fft.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <gtest/gtest.h>
#include <numbers>
#include <span>
#include <vector>

namespace aura::test {

struct VowelFormants {
    const char* name;
    std::array<double, 4> formants_hz;
};
inline constexpr std::array kTestVowels{VowelFormants{"a", {700.0, 1220.0, 2600.0, 3500.0}},
                                        VowelFormants{"i", {290.0, 2250.0, 3000.0, 3600.0}},
                                        VowelFormants{"u", {320.0, 800.0, 2400.0, 3400.0}}};

// Steady vowel as a sum of harmonics below 0.45 fs. Unlike a sampled LF pulse it has no aliases
// (ADR-011). The source falls by 6 dB per octave, as an LF flow derivative does.
inline std::vector<float> harmonic_vowel(double sample_rate_hz, double f0_hz,
                                         const VowelFormants& vowel, double duration_sec) {
    constexpr std::array kBandwidthsHz{80.0, 90.0, 120.0, 180.0};
    std::vector<double> sum(static_cast<std::size_t>(duration_sec * sample_rate_hz));
    const double highest_hz = std::min(0.45 * sample_rate_hz, 20000.0);
    for (int h = 1; h * f0_hz < highest_hz; ++h) {
        const std::complex<double> s(0.0, h * f0_hz);
        std::complex<double> response(1.0 / h);
        for (std::size_t k = 0; k < kBandwidthsHz.size(); ++k) {
            const std::complex<double> pole(-0.5 * kBandwidthsHz[k], vowel.formants_hz[k]);
            response *= std::norm(pole) / ((s - pole) * (s - std::conj(pole)));
        }
        // A rotating phasor, renewed often enough to keep rounding errors out of the result
        constexpr std::size_t kRenewal = 256;
        const double step = 2.0 * std::numbers::pi * h * f0_hz / sample_rate_hz;
        const std::complex<double> turn = std::polar(1.0, step);
        std::complex<double> phasor;
        for (std::size_t n = 0; n < sum.size(); ++n) {
            phasor = n % kRenewal == 0 ? response * std::polar(1.0, step * static_cast<double>(n))
                                       : phasor * turn;
            sum[n] += phasor.real();
        }
    }
    double peak = 0.0;
    for (const double value : sum) {
        peak = std::max(peak, std::abs(value));
    }
    std::vector<float> audio(sum.size());
    std::ranges::transform(sum, audio.begin(),
                           [&](double value) { return static_cast<float>(0.5 * value / peak); });
    return audio;
}

// Power spectrum of the last 0.5 s (2 Hz bins) under a 4-term Blackman-Harris window.
inline std::vector<double> power_spectrum(std::span<const float> audio, double sample_rate_hz) {
    const auto size = static_cast<std::size_t>(sample_rate_hz / 2.0);
    core::ArenaStorage storage(core::RealFft::required_arena_bytes(size) +
                               core::PreallocatedArena::span_bytes<float>(size));
    core::PreallocatedArena arena(storage.bytes());
    core::RealFft fft;
    EXPECT_TRUE(fft.prepare(size, arena)) << "choose a rate with a supported half-second size";
    const auto buffer = arena.allocate_span<float>(size);
    for (std::size_t n = 0; n < size; ++n) {
        const double x =
            2.0 * std::numbers::pi * static_cast<double>(n) / static_cast<double>(size);
        const double window = 0.35875 - 0.48829 * std::cos(x) + 0.14128 * std::cos(2.0 * x) -
                              0.01168 * std::cos(3.0 * x);
        buffer[n] =
            static_cast<float>(window * static_cast<double>(audio[audio.size() - size + n]));
    }
    fft.forward(buffer, buffer);
    std::vector<double> power(size / 2);
    for (std::size_t bin = 1; bin < power.size(); ++bin) {
        const auto re = static_cast<double>(buffer[2 * bin]);
        const auto im = static_cast<double>(buffer[2 * bin + 1]);
        power[bin] = re * re + im * im;
    }
    return power;
}

// Energy away from the harmonics of f0 relative to all energy, up to `limit_hz`. Bins within 10 Hz
// of a harmonic belong to it: slower modulation than that goes unseen.
inline double thd_n_db(std::span<const float> audio, double sample_rate_hz, double f0_hz,
                       double limit_hz) {
    const std::vector<double> power = power_spectrum(audio, sample_rate_hz);
    double total = 0.0;
    double noise = 0.0;
    for (std::size_t bin = 6; bin < static_cast<std::size_t>(limit_hz / 2.0); ++bin) {
        const double hz = 2.0 * static_cast<double>(bin);
        total += power[bin];
        if (std::abs(hz - f0_hz * std::max(1.0, std::round(hz / f0_hz))) > 10.0) {
            noise += power[bin];
        }
    }
    return 10.0 * std::log10(noise / total);
}

// Frequency of the strongest harmonic within a range.
inline double strongest_hz(std::span<const float> audio, double sample_rate_hz, double low_hz,
                           double high_hz) {
    const std::vector<double> power = power_spectrum(audio, sample_rate_hz);
    const auto first = power.begin() + static_cast<std::ptrdiff_t>(low_hz / 2.0);
    const auto last = power.begin() + static_cast<std::ptrdiff_t>(high_hz / 2.0);
    return 2.0 * static_cast<double>(std::max_element(first, last) - power.begin());
}

} // namespace aura::test
