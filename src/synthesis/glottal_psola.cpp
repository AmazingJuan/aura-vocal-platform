#include "aura/synthesis/glottal_psola.hpp"

#include "aura/core/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace aura::synthesis {

namespace {

constexpr double kStudioLatencyMs = 7.5;
constexpr double kPitchFloorMargin = 0.9;
constexpr double kHistoryPeriods = 3.5; // Two for the tract model, the rest for late grains
constexpr double kMinConfidence = 0.55; // Risk R-02
constexpr double kRegainedConfidence = 0.60;
constexpr double kFadeSec = 0.005;
constexpr double kBurstFadeSec = 0.001;
constexpr double kParameterSmoothingSec = 0.010;
constexpr double kTiltDbPerOctave = 3.0; // Extra level above the corner per octave of shift
constexpr double kTiltCornerHz = 2000.0;
constexpr double kNeutralFormants = 1.0e-4;
constexpr float kMaxInput = 8.0F; // +18 dBFS
constexpr double kMaxOutput = 64.0;

double max_period_for(const core::StreamSpec& spec, analysis::LatencyProfile profile) noexcept {
    return spec.sample_rate_hz / (kPitchFloorMargin * analysis::min_f0_hz(profile));
}

std::size_t history_for(const core::StreamSpec& spec, analysis::LatencyProfile profile) noexcept {
    const double max_period = max_period_for(spec, profile);
    return static_cast<std::size_t>(kHistoryPeriods * max_period) +
           VocalTractModel::max_segment_samples(spec.sample_rate_hz, max_period) +
           GlottalPsola::latency_samples_for(spec, profile);
}

// A higher voice closes its glottis faster: a shelf adds brightness with the pitch shift.
double tilt_gain_for(double pitch_ratio) noexcept {
    const double ratio =
        std::clamp(pitch_ratio, GrainScheduler::kMinRatio, GrainScheduler::kMaxRatio);
    return std::pow(10.0, kTiltDbPerOctave * std::log2(ratio) / 20.0);
}

} // namespace

std::size_t GlottalPsola::latency_samples_for(const core::StreamSpec& spec,
                                              analysis::LatencyProfile profile) noexcept {
    const double latency_ms = spec.profile == core::EngineQualityProfile::RealTimeStudioHQ
                                  ? kStudioLatencyMs
                                  : analysis::algorithmic_latency_ms(profile);
    return static_cast<std::size_t>(1.0e-3 * latency_ms * spec.sample_rate_hz);
}

std::size_t GlottalPsola::required_arena_bytes(const core::StreamSpec& spec,
                                               analysis::LatencyProfile profile) const noexcept {
    const std::size_t history = history_for(spec, profile);
    const std::size_t input = std::max(2 * LowBandFilter::delay_samples(spec.sample_rate_hz),
                                       latency_samples_for(spec, profile)) +
                              1;
    return LowBandFilter::required_arena_bytes(spec.sample_rate_hz) +
           FractionalReader::required_arena_bytes() +
           VocalTractModel::required_arena_bytes(spec.sample_rate_hz,
                                                 max_period_for(spec, profile)) +
           GrainScheduler::required_arena_bytes() +
           core::NewestFirstHistory<float>::required_arena_bytes(input) +
           2 * core::NewestFirstHistory<float>::required_arena_bytes(history) +
           core::NewestFirstHistory<double>::required_arena_bytes(VocalTractModel::kMaxOrder) +
           core::NewestFirstHistory<double>::required_arena_bytes(
               VocalTractModel::kMaxForwardOrder) +
           core::PreallocatedArena::span_bytes<SynthesisFrame>(kFrameQueue);
}

bool GlottalPsola::prepare(const core::StreamSpec& spec, analysis::LatencyProfile profile,
                           core::PreallocatedArena& arena) noexcept {
    core::initialize_simd_dispatch();
    sample_rate_hz_ = spec.sample_rate_hz;
    latency_ = latency_samples_for(spec, profile);
    low_delay_ = LowBandFilter::delay_samples(sample_rate_hz_);
    lookahead_ = latency_ - low_delay_;
    history_size_ = history_for(spec, profile);
    const double max_period = max_period_for(spec, profile);
    marks_.prepare(sample_rate_hz_, max_period);
    tilt_pole_ = std::exp(-2.0 * std::numbers::pi * kTiltCornerHz / sample_rate_hz_);
    parameter_smoothing_ = 1.0 - std::exp(-1.0 / (kParameterSmoothingSec * sample_rate_hz_));
    fade_step_ = 1.0 / (kFadeSec * sample_rate_hz_);
    burst_fade_step_ = 1.0 / (kBurstFadeSec * sample_rate_hz_);

    const bool has_modules = low_band_filter_.prepare(sample_rate_hz_, arena) &&
                             reader_.prepare(arena) &&
                             tract_.prepare(sample_rate_hz_, max_period, arena) &&
                             grains_.prepare(static_cast<double>(lookahead_), arena);
    const bool has_histories = input_.prepare(std::max(2 * low_delay_, latency_) + 1, arena) &&
                               low_band_.prepare(history_size_, arena) &&
                               excitation_.prepare(history_size_, arena) &&
                               analysis_state_.prepare(VocalTractModel::kMaxOrder, arena) &&
                               synthesis_state_.prepare(VocalTractModel::kMaxForwardOrder, arena);
    queue_ = arena.allocate_span<SynthesisFrame>(kFrameQueue);
    is_ready_ = has_modules && has_histories && !queue_.empty();
    reset();
    return is_ready_;
}

void GlottalPsola::reset() noexcept AURA_RT_SAFE {
    if (!is_ready_) {
        return;
    }
    tract_.reset();
    marks_.reset();
    grains_.reset();
    input_.reset();
    low_band_.reset();
    excitation_.reset();
    analysis_state_.reset();
    synthesis_state_.reset();
    frame_ = {};
    queue_head_ = 0;
    queue_count_ = 0;
    time_ = 0;
    wet_ = 0.0;
    direct_ = 0.0;
    tilt_gain_ = 1.0;
    tilt_goal_ = 1.0;
    tilt_state_ = 0.0;
    is_running_ = false;
    is_reliable_ = false;
}

void GlottalPsola::set_parameters(const SynthesisParameters& parameters) noexcept AURA_RT_SAFE {
    parameters_ = parameters;
    const double shift_st = std::clamp(parameters.formant_shift_st, -12.0, 12.0);
    const double throat = std::clamp(parameters.throat_length_pct, 70.0, 140.0) / 100.0;
    const double ratio = std::exp2(shift_st / 12.0) / throat;
    const bool is_shifted = std::isfinite(ratio) && std::abs(ratio - 1.0) >= kNeutralFormants;
    formant_ratio_ = is_shifted ? ratio : 1.0;
    tract_.set_formant_ratio(formant_ratio_);
}

void GlottalPsola::push_frame(const SynthesisFrame& frame) noexcept AURA_RT_SAFE {
    if (!is_ready_) {
        return;
    }
    if (queue_count_ == kFrameQueue) {
        queue_head_ = (queue_head_ + 1) % kFrameQueue;
        --queue_count_;
    }
    SynthesisFrame& slot = queue_[(queue_head_ + queue_count_) % kFrameQueue];
    slot = frame;
    if (!std::isfinite(slot.pitch_ratio)) {
        slot.pitch_ratio = 1.0;
    }
    ++queue_count_;
}

void GlottalPsola::process(std::span<const float> input,
                           std::span<float> output) noexcept AURA_RT_SAFE {
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = is_ready_ ? process_sample(input[i]) : 0.0F;
    }
}

void GlottalPsola::apply_due_frames() noexcept AURA_RT_SAFE {
    // The decimator delivers a hop up to one host sample after the time it is stamped with.
    while (queue_count_ > 0 &&
           static_cast<double>(time_) >=
               std::floor(queue_[queue_head_].time_sec * sample_rate_hz_) + 2.0) {
        const double previous_ratio = frame_.pitch_ratio;
        frame_ = queue_[queue_head_];
        if (frame_.pitch_ratio != previous_ratio) {
            tilt_goal_ = tilt_gain_for(frame_.pitch_ratio);
        }
        queue_head_ = (queue_head_ + 1) % kFrameQueue;
        --queue_count_;
        const bool is_voiced =
            frame_.f0_hz > 0.0 && (frame_.phonation == core::PhonationState::ModalVoice ||
                                   frame_.phonation == core::PhonationState::VocalFryM0);
        is_reliable_ =
            is_voiced && frame_.confidence >= (is_reliable_ ? kMinConfidence : kRegainedConfidence);
        if (!is_voiced) {
            frame_.f0_hz = 0.0;
            continue; // Grains that still fade out keep their marks
        }
        marks_.set_period(sample_rate_hz_ / frame_.f0_hz, is_reliable_);
        if (frame_.epoch_time_sec.has_value()) {
            grains_.move_next_mark(marks_.observe_epoch(*frame_.epoch_time_sec * sample_rate_hz_));
        }
    }
    if (frame_.f0_hz <= 0.0 && !is_running_ && marks_.is_active()) {
        marks_.reset();
    }
}

bool GlottalPsola::is_shift_wanted() const noexcept AURA_RT_SAFE {
    if (frame_.f0_hz <= 0.0) {
        return false;
    }
    const bool is_neutral =
        std::abs(frame_.pitch_ratio - 1.0) < GrainScheduler::kNeutralRatio &&
        (formant_ratio_ == 1.0 || parameters_.character == CharacterMode::ClassicGlottalSnap);
    return !is_neutral || (is_running_ && !grains_.is_aligned());
}

// Grains at their own input marks and a filter memory holding the input make the first output
// samples equal to the delayed input.
void GlottalPsola::start_grains() noexcept AURA_RT_SAFE {
    is_running_ = true;
    grains_.start(static_cast<double>(time_) - static_cast<double>(latency_), marks_);
    const float* const past = low_band_.data() + lookahead_ + 1;
    for (std::size_t k = VocalTractModel::kMaxForwardOrder; k-- > 0;) {
        synthesis_state_.push(static_cast<double>(past[k]));
    }
    tilt_state_ = static_cast<double>(past[0]);
    tilt_gain_ = 1.0;
    direct_ =
        parameters_.character == CharacterMode::ClassicGlottalSnap || !is_reliable_ ? 1.0 : 0.0;
}

double GlottalPsola::synthesize() noexcept AURA_RT_SAFE {
    const bool is_classic = parameters_.character == CharacterMode::ClassicGlottalSnap;
    const double direct_goal = is_classic || !is_reliable_ ? 1.0 : 0.0;
    const GrainScheduler::Output grain =
        grains_.process(static_cast<double>(time_) - static_cast<double>(latency_),
                        static_cast<double>(time_) - static_cast<double>(low_delay_), marks_,
                        {frame_.pitch_ratio, is_classic, true, direct_ > 0.0 || direct_goal > 0.0},
                        reader_, {excitation_.data(), history_size_}, low_band_.data());

    const VocalTractModel::Frame& model = tract_.frame_at(time_ - static_cast<int64_t>(lookahead_));
    const double voice =
        model.forward_gain * grain.excitation -
        core::dot_product_f64(model.forward.data(), synthesis_state_.data(), model.forward_order);
    synthesis_state_.push(voice);

    tilt_gain_ += parameter_smoothing_ * (tilt_goal_ - tilt_gain_);
    tilt_state_ = voice + tilt_pole_ * (tilt_state_ - voice);
    const double tilted = voice + (tilt_gain_ - 1.0) * (voice - tilt_state_);

    direct_ += std::clamp(direct_goal - direct_, -fade_step_, fade_step_);
    return tilted + direct_ * (grain.direct - tilted);
}

float GlottalPsola::process_sample(float input) noexcept AURA_RT_SAFE {
    input_.push(std::isfinite(input) ? std::clamp(input, -kMaxInput, kMaxInput) : 0.0F);
    apply_due_frames();
    const float low = low_band_filter_.process(input_.data());
    low_band_.push(low);

    const double low_time = static_cast<double>(time_) - static_cast<double>(low_delay_);
    marks_.advance(low_time, low_band_.data(), history_size_, reader_);
    VocalTractModel::Segment segment;
    if (marks_.is_active()) {
        segment.period_samples = marks_.period();
        segment.end_age_samples = low_time - marks_.mark_at_or_before(low_time);
    }
    tract_.advance(time_, low_band_.data(), segment);
    const double residual =
        static_cast<double>(low) + core::dot_product_f64(tract_.frame_at(time_).inverse.data(),
                                                         analysis_state_.data(), tract_.order());
    excitation_.push(static_cast<float>(residual));
    analysis_state_.push(static_cast<double>(low));

    const float dry = input_.data()[latency_];
    const bool is_wanted = is_shift_wanted() && marks_.is_active();
    if (is_wanted && !is_running_) {
        start_grains();
    }
    float output = dry;
    if (is_running_) {
        const double shifted = synthesize();
        const double step = !is_wanted && frame_.phonation == core::PhonationState::Plosive
                                ? burst_fade_step_
                                : fade_step_;
        wet_ = std::clamp(wet_ + (is_wanted ? step : -step), 0.0, 1.0);
        const double change = shifted - static_cast<double>(low_band_.data()[lookahead_]);
        output = static_cast<float>(static_cast<double>(dry) + wet_ * change);
        if (wet_ <= 0.0 || !(std::abs(shifted) < kMaxOutput)) {
            is_running_ = false;
            wet_ = 0.0;
            output = dry;
            grains_.reset();
        }
    }
    ++time_;
    return output;
}

} // namespace aura::synthesis
