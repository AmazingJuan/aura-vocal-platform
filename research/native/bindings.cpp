#include "analysis_bindings.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/core/output_circuit_breaker.hpp"
#include "aura/core/real_fft.hpp"
#include "aura/core/sidechain_decimator.hpp"
#include "aura/core/simd_kernels.hpp"
#include "aura/core/sub_block_framer.hpp"
#include "aura/core/version.hpp"
#include "lf_vocal_synth.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using FloatInput = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T, std::size_t Dims> using Array = nb::ndarray<nb::numpy, T, nb::ndim<Dims>>;

std::span<const float> view(const FloatInput& array) {
    return {array.data(), array.size()};
}

// Moves a vector into a NumPy array that owns it.
template <typename T> Array<T, 1> to_numpy(std::vector<T> values) {
    auto owned = std::make_unique<std::vector<T>>(std::move(values));
    T* const data = owned->data();
    const std::size_t size = owned->size();
    nb::capsule owner(owned.get(), [](void* p) noexcept {
        std::unique_ptr<std::vector<T>>(static_cast<std::vector<T>*>(p));
    });
    static_cast<void>(owned.release());
    return Array<T, 1>(data, {size}, owner);
}

aura::core::StreamSpec stream_spec(double sample_rate_hz) {
    if (!(sample_rate_hz >= aura::core::kMinSampleRateHz &&
          sample_rate_hz <= aura::core::kMaxSampleRateHz)) {
        throw std::invalid_argument("sample_rate_hz must lie in [44100, 192000]");
    }
    aura::core::StreamSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    return spec;
}

// Gives a two-phase processor its own arena for the lifetime of the Python object.
template <typename Processor> class Prepared {
  public:
    explicit Prepared(double sample_rate_hz)
        : storage_(Processor{}.required_arena_bytes(stream_spec(sample_rate_hz))) {
        aura::core::PreallocatedArena arena(storage_.bytes());
        processor_.prepare(stream_spec(sample_rate_hz), arena);
    }
    Processor& operator*() noexcept { return processor_; }
    Processor* operator->() noexcept { return &processor_; }

  private:
    aura::core::ArenaStorage storage_;
    Processor processor_;
};

class PyFramer {
  public:
    explicit PyFramer(double sample_rate_hz) : framer_(sample_rate_hz) {}
    std::vector<std::pair<int64_t, Array<float, 1>>> process(const FloatInput& block) {
        std::vector<std::pair<int64_t, Array<float, 1>>> hops;
        framer_->process(view(block), [&](std::span<const float> hop, int64_t start) {
            hops.emplace_back(start, to_numpy(std::vector<float>(hop.begin(), hop.end())));
        });
        return hops;
    }
    void reset() { framer_->reset(); }

  private:
    Prepared<aura::core::SubBlockFramer> framer_;
};

class PyDecimator {
  public:
    explicit PyDecimator(double sample_rate_hz) : decimator_(sample_rate_hz) {}
    Array<float, 1> process(const FloatInput& block) {
        std::vector<float> output(decimator_->max_output_frames(block.size()));
        output.resize(decimator_->process(view(block), output));
        return to_numpy(std::move(output));
    }
    void reset() { decimator_->reset(); }

  private:
    Prepared<aura::core::SidechainDecimator> decimator_;
};

class PyBreaker {
  public:
    explicit PyBreaker(double sample_rate_hz) : breaker_(sample_rate_hz) {}
    std::pair<Array<float, 1>, aura::core::BreakerVerdict> process(const FloatInput& block) {
        std::vector<float> samples(block.data(), block.data() + block.size());
        float* const channel = samples.data();
        const auto verdict =
            breaker_->process({&channel, 1}, static_cast<uint32_t>(samples.size()));
        return {to_numpy(std::move(samples)), verdict};
    }
    void reset() { breaker_->reset(); }

  private:
    Prepared<aura::core::OutputCircuitBreaker> breaker_;
};

class PyRealFft {
  public:
    explicit PyRealFft(std::size_t size)
        : storage_(aura::core::RealFft::is_supported_size(size)
                       ? 3 * aura::core::RealFft::required_arena_bytes(size)
                       : 0) {
        aura::core::PreallocatedArena arena(storage_.bytes());
        if (!fft_.prepare(size, arena)) {
            throw std::invalid_argument("size must be a multiple of 32 with factors 2, 3 and 5");
        }
        input_ = arena.allocate_span<float>(size);
        output_ = arena.allocate_span<float>(size);
    }
    Array<float, 1> forward(const FloatInput& time) {
        load(time);
        fft_.forward(input_, output_);
        return to_numpy(std::vector<float>(output_.begin(), output_.end()));
    }
    Array<float, 1> inverse(const FloatInput& spectrum) {
        load(spectrum);
        fft_.inverse(input_, output_);
        return to_numpy(std::vector<float>(output_.begin(), output_.end()));
    }
    [[nodiscard]] std::size_t size() const { return fft_.size(); }

  private:
    void load(const FloatInput& source) {
        if (source.size() != input_.size()) {
            throw std::invalid_argument("array length must equal the FFT size");
        }
        std::ranges::copy(view(source), input_.begin());
    }
    aura::core::ArenaStorage storage_;
    aura::core::RealFft fft_;
    std::span<float> input_;
    std::span<float> output_;
};

using aura::research::LfVocal;
using aura::research::LfVocalSpec;

LfVocal synthesize(const LfVocalSpec& spec) {
    auto vocal = aura::research::synthesize_lf_vocal(spec);
    if (!vocal) {
        throw std::invalid_argument("LfVocalSpec parameter out of range");
    }
    return *std::move(vocal);
}

// Read-only view that keeps the LfVocal alive.
template <typename T>
nb::ndarray<nb::numpy, const T, nb::ndim<1>> field(nb::handle owner, const std::vector<T>& data) {
    return {data.data(), {data.size()}, owner};
}

} // namespace

NB_MODULE(aura_py, m) {
    m.doc() = "Python bridge to the AURA C++ core and the LF vocal synthesizer (ADR-001).";
    m.def("version", [] { return std::string(aura::core::version_string()); });
    m.def("active_simd_target", [] {
        aura::core::initialize_simd_dispatch();
        return std::string(aura::core::active_simd_target());
    });

    nb::enum_<aura::core::BreakerVerdict>(m, "BreakerVerdict")
        .value("Clean", aura::core::BreakerVerdict::Clean)
        .value("Clamped", aura::core::BreakerVerdict::Clamped)
        .value("StateResetRequired", aura::core::BreakerVerdict::StateResetRequired);

    nb::class_<PyRealFft>(m, "RealFft")
        .def(nb::init<std::size_t>(), "size"_a)
        .def_prop_ro("size", &PyRealFft::size)
        .def("forward", &PyRealFft::forward, nb::arg("time").noconvert())
        .def("inverse", &PyRealFft::inverse, nb::arg("spectrum").noconvert());
    nb::class_<PyFramer>(m, "SubBlockFramer")
        .def(nb::init<double>(), "sample_rate_hz"_a)
        .def("process", &PyFramer::process, nb::arg("block").noconvert())
        .def("reset", &PyFramer::reset);
    nb::class_<PyDecimator>(m, "SidechainDecimator")
        .def(nb::init<double>(), "sample_rate_hz"_a)
        .def_ro_static("OUTPUT_RATE_HZ", &aura::core::SidechainDecimator::kOutputRateHz)
        .def_ro_static("GROUP_DELAY_MS", &aura::core::SidechainDecimator::kGroupDelayMs)
        .def("process", &PyDecimator::process, nb::arg("block").noconvert())
        .def("reset", &PyDecimator::reset);
    nb::class_<PyBreaker>(m, "OutputCircuitBreaker")
        .def(nb::init<double>(), "sample_rate_hz"_a)
        .def("process", &PyBreaker::process, nb::arg("block").noconvert())
        .def("reset", &PyBreaker::reset);

    nb::class_<LfVocalSpec>(m, "LfVocalSpec")
        .def(nb::init<>())
        .def_rw("sample_rate_hz", &LfVocalSpec::sample_rate_hz)
        .def_rw("duration_sec", &LfVocalSpec::duration_sec)
        .def_rw("f0_hz", &LfVocalSpec::f0_hz)
        .def_rw("glide_st_per_sec", &LfVocalSpec::glide_st_per_sec)
        .def_rw("vibrato_rate_hz", &LfVocalSpec::vibrato_rate_hz)
        .def_rw("vibrato_depth_cents", &LfVocalSpec::vibrato_depth_cents)
        .def_rw("rd", &LfVocalSpec::rd)
        .def_rw("period_doubling", &LfVocalSpec::period_doubling)
        .def_rw("amplitude_alternation", &LfVocalSpec::amplitude_alternation)
        .def_rw("voicing_level", &LfVocalSpec::voicing_level)
        .def_rw("aspiration_level", &LfVocalSpec::aspiration_level)
        .def_rw("formant_start_hz", &LfVocalSpec::formant_start_hz)
        .def_rw("formant_end_hz", &LfVocalSpec::formant_end_hz)
        .def_rw("bandwidth_hz", &LfVocalSpec::bandwidth_hz)
        .def_rw("seed", &LfVocalSpec::seed);
    nb::class_<LfVocal>(m, "LfVocal")
        .def_prop_ro("audio",
                     [](nb::handle_t<LfVocal> h) { return field(h, nb::cast<LfVocal&>(h).audio); })
        .def_prop_ro(
            "excitation",
            [](nb::handle_t<LfVocal> h) { return field(h, nb::cast<LfVocal&>(h).excitation); })
        .def_prop_ro("f0_hz",
                     [](nb::handle_t<LfVocal> h) { return field(h, nb::cast<LfVocal&>(h).f0_hz); })
        .def_prop_ro(
            "gci_time_sec",
            [](nb::handle_t<LfVocal> h) { return field(h, nb::cast<LfVocal&>(h).gci_time_sec); })
        .def_prop_ro(
            "gci_amplitude",
            [](nb::handle_t<LfVocal> h) { return field(h, nb::cast<LfVocal&>(h).gci_amplitude); })
        .def_prop_ro("formants_hz", [](nb::handle_t<LfVocal> h) {
            const std::vector<double>& data = nb::cast<LfVocal&>(h).formants_hz;
            return nb::ndarray<nb::numpy, const double, nb::ndim<2>>(
                data.data(),
                {data.size() / aura::research::kNumFormants, aura::research::kNumFormants}, h);
        });
    m.def("synthesize_lf_vocal", &synthesize, "spec"_a);
    register_analysis_bindings(m);
}
