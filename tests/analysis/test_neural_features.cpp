#include "aura/analysis/bleed_mask.hpp"
#include "aura/analysis/pitch_verifier_spectrum.hpp"
#include "aura/core/arena_storage.hpp"
#include "support/rt_allocation_trap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <numbers>
#include <span>
#include <vector>

namespace {

using aura::analysis::BleedBands;
using aura::analysis::BleedMaskFilter;
using aura::analysis::BleedSpectrum;
using aura::analysis::PitchVerifierSpectrum;

constexpr double kRateHz = 16000.0;

std::vector<float> sine(double hz, std::size_t count) {
    std::vector<float> samples(count);
    for (std::size_t n = 0; n < count; ++n) {
        samples[n] = static_cast<float>(
            0.5 * std::sin(2.0 * std::numbers::pi * hz * static_cast<double>(n) / kRateHz));
    }
    return samples;
}

double rms(std::span<const float> samples) {
    double sum = 0.0;
    for (const float x : samples) {
        sum += static_cast<double>(x) * static_cast<double>(x);
    }
    return std::sqrt(sum / static_cast<double>(samples.size()));
}

template <typename Processor> class Prepared {
  public:
    Prepared() : storage_(Processor::required_arena_bytes()) {
        aura::core::PreallocatedArena arena(storage_.bytes());
        EXPECT_TRUE(processor.prepare(arena));
        EXPECT_LT(arena.capacity_bytes() - arena.bytes_used(), aura::core::kCacheLineBytes);
    }

  private:
    aura::core::ArenaStorage storage_;

  public:
    Processor processor;
};

// Constant gains are set before every hop, as the network would do.
std::vector<float> filter(std::span<const float> input, std::span<const float> log_gains) {
    Prepared<BleedMaskFilter> mask;
    std::vector<float> output(input.size());
    for (std::size_t n = 0; n < input.size(); ++n) {
        if (n % BleedBands::kHop == 0) {
            mask.processor.set_log_gains(log_gains);
        }
        output[n] = mask.processor.process(input[n]);
    }
    return output;
}

TEST(BleedBandsTest, EveryBinIsSharedOutExactlyAndEveryBandIsUsed) {
    std::array<float, BleedBands::kBands * BleedBands::kBins> weights{};
    BleedBands::fill_weights(weights);
    for (std::size_t k = 0; k < BleedBands::kBins; ++k) {
        float total = 0.0F;
        for (std::size_t b = 0; b < BleedBands::kBands; ++b) {
            total += weights[b * BleedBands::kBins + k];
        }
        EXPECT_NEAR(total, 1.0F, 1.0e-6F) << k;
    }
    for (std::size_t b = 0; b < BleedBands::kBands; ++b) {
        const auto row = std::span{weights}.subspan(b * BleedBands::kBins, BleedBands::kBins);
        EXPECT_GT(std::ranges::max(row), 0.5F) << b;
    }
}

TEST(BleedSpectrumTest, ToneRaisesItsOwnBand) {
    Prepared<BleedSpectrum> spectrum;
    const auto audio = sine(1000.0, 10 * BleedBands::kHop);
    std::array<float, BleedBands::kBands> features{};
    for (std::size_t n = 0; n < audio.size(); n += BleedBands::kHop) {
        spectrum.processor.process(std::span{audio}.subspan(n, BleedBands::kHop), features);
    }
    EXPECT_EQ(std::ranges::max_element(features) - features.begin(), 7); // 125 Hz per band here
}

TEST(BleedMaskFilterTest, UnityGainIsTransparent) {
    const auto input = sine(440.0, 1600);
    const std::array<float, BleedBands::kBands> unity{};
    const auto output = filter(input, unity);
    for (std::size_t n = 0; n < input.size(); ++n) {
        ASSERT_NEAR(output[n], input[n], 1.0e-6F) << n;
    }
}

TEST(BleedMaskFilterTest, GainsShapeTheirOwnFrequencyRange) {
    std::array<float, BleedBands::kBands> gains{}; // -20 dB above roughly 2 kHz
    std::fill(gains.begin() + 16, gains.end(), -2.3026F);
    const auto level = [&](double hz) {
        const auto input = sine(hz, 3200);
        const auto output = filter(input, gains);
        return 20.0 *
               std::log10(rms(std::span{output}.last(1600)) / rms(std::span{input}.last(1600)));
    };
    EXPECT_NEAR(level(500.0), 0.0, 0.5);
    EXPECT_NEAR(level(4000.0), -20.0, 1.0); // 64 taps smooth such a steep edge
}

TEST(PitchVerifierSpectrumTest, FundamentalRowPeaksAtTheSungPitch) {
    Prepared<PitchVerifierSpectrum> spectrum;
    const double pitch_hz = 440.0;
    const auto audio = sine(pitch_hz, 2 * PitchVerifierSpectrum::kWindow);
    std::vector<float> features(PitchVerifierSpectrum::kFeatures);
    for (std::size_t n = 0; n < audio.size(); n += PitchVerifierSpectrum::kHop) {
        spectrum.processor.process(std::span{audio}.subspan(n, PitchVerifierSpectrum::kHop),
                                   features);
    }
    const auto row = std::span{features}.subspan(PitchVerifierSpectrum::kPitchBins,
                                                 PitchVerifierSpectrum::kPitchBins);
    const auto peak = static_cast<double>(std::ranges::max_element(row) - row.begin());
    const double expected = 1200.0 * std::log2(pitch_hz / PitchVerifierSpectrum::kMinPitchHz) /
                            PitchVerifierSpectrum::kCentsPerBin;
    EXPECT_NEAR(peak, expected, 1.0);
    EXPECT_TRUE(std::ranges::all_of(features, [](float x) { return std::isfinite(x); }));
}

TEST(NeuralFeaturesTest, SilenceIsFiniteAndNothingAllocates) {
    Prepared<BleedSpectrum> bleed;
    Prepared<BleedMaskFilter> mask;
    Prepared<PitchVerifierSpectrum> verifier;
    const std::array<float, PitchVerifierSpectrum::kHop> silence{};
    std::array<float, BleedBands::kBands> bands{};
    std::array<float, BleedBands::kHop> output{};
    std::vector<float> features(PitchVerifierSpectrum::kFeatures);
    {
        const aura::test::ScopedRtAllocationTrap trap;
        const auto hop = std::span{silence}.first(BleedBands::kHop);
        bleed.processor.process(hop, bands);
        mask.processor.set_log_gains(bands);
        std::ranges::transform(hop, output.begin(),
                               [&](float x) { return mask.processor.process(x); });
        verifier.processor.process(silence, features);
        bleed.processor.reset();
        mask.processor.reset();
        verifier.processor.reset();
    }
    EXPECT_TRUE(std::ranges::all_of(bands, [](float x) { return std::isfinite(x); }));
    EXPECT_TRUE(std::ranges::all_of(features, [](float x) { return std::isfinite(x); }));
    EXPECT_TRUE(std::ranges::all_of(output, [](float x) { return x == 0.0F; }));
}

} // namespace
