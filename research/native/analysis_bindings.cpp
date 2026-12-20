#include "analysis_bindings.hpp"

#include "aura/analysis/bleed_mask.hpp"
#include "aura/analysis/nsdf_pitch_detector.hpp"
#include "aura/analysis/pitch_verifier_spectrum.hpp"
#include "aura/core/arena_storage.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using aura::analysis::BleedBands;
using aura::analysis::BleedMaskFilter;
using aura::analysis::BleedSpectrum;
using aura::analysis::LatencyProfile;
using aura::analysis::NsdfPitchDetector;
using aura::analysis::PitchVerifierSpectrum;

template <std::size_t Dims>
using FloatInput = nb::ndarray<const float, nb::ndim<Dims>, nb::c_contig, nb::device::cpu>;
template <typename T, std::size_t Dims> using Array = nb::ndarray<nb::numpy, T, nb::ndim<Dims>>;

constexpr std::size_t kPitchHop = 8; // 0.5 ms

template <typename T, std::size_t Dims>
Array<T, Dims> to_numpy(std::vector<T> values, const std::size_t (&shape)[Dims]) {
    auto owned = std::make_unique<std::vector<T>>(std::move(values));
    T* const data = owned->data();
    nb::capsule owner(owned.get(), [](void* p) noexcept {
        std::unique_ptr<std::vector<T>>(static_cast<std::vector<T>*>(p));
    });
    static_cast<void>(owned.release());
    return Array<T, Dims>(data, Dims, shape, owner);
}

template <typename Processor> struct Ready {
    Ready() : storage(Processor::required_arena_bytes()) {
        aura::core::PreallocatedArena arena(storage.bytes());
        if (!processor.prepare(arena)) {
            throw std::runtime_error("arena budget is wrong");
        }
    }
    aura::core::ArenaStorage storage;
    Processor processor;
};

// One feature row per complete hop.
template <typename Spectrum>
std::vector<float> all_features(const FloatInput<1>& audio, std::size_t hop, std::size_t width) {
    Ready<Spectrum> spectrum;
    const std::size_t hops = audio.size() / hop;
    std::vector<float> features(hops * width);
    for (std::size_t t = 0; t < hops; ++t) {
        spectrum.processor.process({audio.data() + t * hop, hop}, {&features[t * width], width});
    }
    return features;
}

Array<float, 2> bleed_features(const FloatInput<1>& audio) {
    const std::size_t hops = audio.size() / BleedBands::kHop;
    return to_numpy<float, 2>(
        all_features<BleedSpectrum>(audio, BleedBands::kHop, BleedBands::kBands),
        {hops, BleedBands::kBands});
}

Array<float, 3> verifier_features(const FloatInput<1>& audio) {
    const std::size_t hops = audio.size() / PitchVerifierSpectrum::kHop;
    return to_numpy<float, 3>(
        all_features<PitchVerifierSpectrum>(audio, PitchVerifierSpectrum::kHop,
                                            PitchVerifierSpectrum::kFeatures),
        {hops, PitchVerifierSpectrum::kHarmonics.size(), PitchVerifierSpectrum::kPitchBins});
}

Array<float, 1> apply_bleed_mask(const FloatInput<1>& audio, const FloatInput<2>& log_gains) {
    const std::size_t hops = audio.size() / BleedBands::kHop;
    if (log_gains.shape(0) != hops || log_gains.shape(1) != BleedBands::kBands) {
        throw std::invalid_argument("log_gains must have one row of 32 bands per 32-sample hop");
    }
    Ready<BleedMaskFilter> filter;
    std::vector<float> output(hops * BleedBands::kHop);
    for (std::size_t t = 0; t < hops; ++t) {
        const std::size_t start = t * BleedBands::kHop;
        filter.processor.process({audio.data() + start, BleedBands::kHop},
                                 {&output[start], BleedBands::kHop});
        filter.processor.set_log_gains(
            {log_gains.data() + t * BleedBands::kBands, BleedBands::kBands});
    }
    return to_numpy<float, 1>(std::move(output), {hops * BleedBands::kHop});
}

std::pair<Array<double, 1>, Array<double, 1>> track_pitch(const FloatInput<1>& audio,
                                                          LatencyProfile profile) {
    aura::core::ArenaStorage storage(NsdfPitchDetector::required_arena_bytes(profile));
    aura::core::PreallocatedArena arena(storage.bytes());
    NsdfPitchDetector detector;
    if (!detector.prepare(profile, arena)) {
        throw std::runtime_error("arena budget is wrong");
    }
    const std::size_t hops = audio.size() / kPitchHop;
    std::vector<double> f0_hz(hops);
    std::vector<double> delay_sec(hops);
    for (std::size_t t = 0; t < hops; ++t) {
        for (std::size_t n = 0; n < kPitchHop; ++n) {
            detector.push(audio.data()[t * kPitchHop + n]);
        }
        const auto estimate = detector.estimate();
        f0_hz[t] = estimate.f0_hz;
        delay_sec[t] = estimate.delay_samples / 16000.0;
    }
    return {to_numpy<double, 1>(std::move(f0_hz), {hops}),
            to_numpy<double, 1>(std::move(delay_sec), {hops})};
}

} // namespace

void register_analysis_bindings(nb::module_& m) {
    nb::enum_<LatencyProfile>(m, "LatencyProfile")
        .value("LiveHighMid", LatencyProfile::LiveHighMid)
        .value("LiveUniversal", LatencyProfile::LiveUniversal)
        .value("LiveDeepBass", LatencyProfile::LiveDeepBass);

    m.def("bleed_window", [] {
        std::vector<float> window(BleedBands::kWindow);
        BleedBands::fill_window(window);
        return to_numpy<float, 1>(std::move(window), {BleedBands::kWindow});
    });
    m.def("bleed_weights", [] {
        std::vector<float> weights(BleedBands::kBands * BleedBands::kBins);
        BleedBands::fill_weights(weights);
        return to_numpy<float, 2>(std::move(weights), {BleedBands::kBands, BleedBands::kBins});
    });
    m.def("verifier_window", [] {
        std::vector<float> window(PitchVerifierSpectrum::kWindow);
        PitchVerifierSpectrum::fill_window(window);
        return to_numpy<float, 1>(std::move(window), {PitchVerifierSpectrum::kWindow});
    });
    m.def("verifier_positions", [] {
        std::vector<float> positions(PitchVerifierSpectrum::kFeatures);
        PitchVerifierSpectrum::fill_positions(positions);
        return to_numpy<float, 2>(std::move(positions), {PitchVerifierSpectrum::kHarmonics.size(),
                                                         PitchVerifierSpectrum::kPitchBins});
    });
    // All of the following take 16 kHz sidechain audio.
    m.def("bleed_features", &bleed_features, nb::arg("audio").noconvert());
    m.def("verifier_features", &verifier_features, nb::arg("audio").noconvert());
    m.def("apply_bleed_mask", &apply_bleed_mask, nb::arg("audio").noconvert(),
          nb::arg("log_gains").noconvert());
    m.def("track_pitch", &track_pitch, nb::arg("audio").noconvert(),
          "profile"_a = LatencyProfile::LiveUniversal,
          "F0 in Hz (0 = unvoiced) and the age of each estimate in seconds, every 0.5 ms.");
}
