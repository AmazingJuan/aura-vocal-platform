#include "analysis_bindings.hpp"

#include "aura/analysis/bleed_mask.hpp"
#include "aura/analysis/bleed_network.hpp"
#include "aura/analysis/nsdf_pitch_detector.hpp"
#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/analysis/pitch_verifier_channel.hpp"
#include "aura/analysis/pitch_verifier_network.hpp"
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
        for (std::size_t n = start; n < start + BleedBands::kHop; ++n) {
            output[n] = filter.processor.process(audio.data()[n]);
        }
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

Array<float, 2> bleed_log_gains(const FloatInput<2>& features) {
    constexpr std::size_t kBands = BleedBands::kBands;
    if (features.shape(1) != kBands) {
        throw std::invalid_argument("features must have 32 bands");
    }
    Ready<aura::analysis::BleedNetwork> network;
    const std::size_t hops = features.shape(0);
    std::vector<float> gains(hops * kBands);
    for (std::size_t t = 0; t < hops; ++t) {
        network.processor.process({features.data() + t * kBands, kBands},
                                  {&gains[t * kBands], kBands});
    }
    return to_numpy<float, 2>(std::move(gains), {hops, kBands});
}

std::pair<Array<float, 2>, Array<float, 2>> verifier_logits(const FloatInput<3>& features) {
    using aura::analysis::PitchVerifierNetwork;
    constexpr std::size_t kFeatures = PitchVerifierSpectrum::kFeatures;
    if (features.shape(1) * features.shape(2) != kFeatures) {
        throw std::invalid_argument("features must be shaped [hops, 7, 360]");
    }
    Ready<PitchVerifierNetwork> network;
    const std::size_t hops = features.shape(0);
    std::vector<float> pitch;
    std::vector<float> classes;
    for (std::size_t t = 0; t < hops; ++t) {
        network.processor.push_features({features.data() + t * kFeatures, kFeatures});
        network.processor.infer();
        const auto bins = network.processor.pitch_logits();
        pitch.insert(pitch.end(), bins.begin(), bins.end());
        const auto states = network.processor.class_logits();
        classes.insert(classes.end(), states.begin(), states.end());
    }
    return {to_numpy<float, 2>(std::move(pitch), {hops, PitchVerifierNetwork::kPitchBins}),
            to_numpy<float, 2>(std::move(classes), {hops, PitchVerifierNetwork::kClasses})};
}

std::pair<Array<double, 1>, Array<double, 1>> track_voice(const FloatInput<1>& audio,
                                                          double sample_rate_hz,
                                                          LatencyProfile profile, bool bleed_filter,
                                                          bool verifier) {
    using aura::analysis::PitchEpochFrame;
    aura::core::StreamSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    aura::analysis::PitchEpochTracker tracker;
    aura::core::ArenaStorage storage(tracker.required_arena_bytes(spec, profile));
    aura::core::PreallocatedArena arena(storage.bytes());
    if (!tracker.prepare(spec, profile, arena)) {
        throw std::runtime_error("arena budget is wrong");
    }
    Ready<aura::analysis::PitchVerifierChannel> channel;
    tracker.set_bleed_filter_enabled(bleed_filter);
    tracker.connect_verifier(verifier ? &channel.processor : nullptr);

    // The verifier answers after every 2 ms of audio, like a worker that keeps up.
    const auto block = static_cast<std::size_t>(sample_rate_hz / 500.0);
    std::vector<double> f0_hz;
    std::vector<double> time_sec;
    for (std::size_t n = 0; n < audio.size(); n += block) {
        tracker.process({audio.data() + n, std::min(block, audio.size() - n)},
                        [&](const PitchEpochFrame& frame) {
                            f0_hz.push_back(frame.pitch.f0_hz);
                            time_sec.push_back(frame.time_sec -
                                               frame.pitch.delay_samples / 16000.0);
                        });
        if (verifier) {
            channel.processor.run_pending();
        }
    }
    const std::size_t frames = f0_hz.size();
    return {to_numpy<double, 1>(std::move(f0_hz), {frames}),
            to_numpy<double, 1>(std::move(time_sec), {frames})};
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
    m.def("bleed_log_gains", &bleed_log_gains, nb::arg("features").noconvert(),
          "Runs AuraBleedSidechain-RT on the rows of bleed_features().");
    m.def("verifier_logits", &verifier_logits, nb::arg("features").noconvert(),
          "Runs AuraPitchVerifier-RT on verifier_features(): pitch logits and class logits.");
    m.def("track_voice", &track_voice, nb::arg("audio").noconvert(), "sample_rate_hz"_a,
          "profile"_a = LatencyProfile::LiveUniversal, "bleed_filter"_a = false,
          "verifier"_a = false,
          "Whole tracker on host-rate audio: F0 in Hz (0 = unvoiced) and the instant in seconds "
          "that each estimate describes, every 0.5 ms.");
    m.def("track_pitch", &track_pitch, nb::arg("audio").noconvert(),
          "profile"_a = LatencyProfile::LiveUniversal,
          "F0 in Hz (0 = unvoiced) and the age of each estimate in seconds, every 0.5 ms.");
}
