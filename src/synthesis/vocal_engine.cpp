#include "aura/synthesis/vocal_engine.hpp"

#include "aura/core/scoped_flush_denormals.hpp"

#include <algorithm>
#include <cmath>

namespace aura::synthesis {

namespace {

constexpr double kHopSec = static_cast<double>(analysis::PitchEpochTracker::kHopSamples) /
                           static_cast<double>(core::SidechainDecimator::kOutputRateHz);
constexpr double kMixRampSec = 0.010;

bool is_supported(const core::StreamSpec& spec) noexcept {
    return spec.sample_rate_hz >= core::kMinSampleRateHz &&
           spec.sample_rate_hz <= core::kMaxSampleRateHz && spec.num_channels >= 1 &&
           spec.num_channels <= RealTimeVocalEngine::kMaxChannels;
}

} // namespace

std::size_t
RealTimeVocalEngine::required_arena_bytes(const core::StreamSpec& spec,
                                          analysis::LatencyProfile profile) const noexcept {
    if (!is_supported(spec)) {
        return 0;
    }
    const std::size_t latency = GlottalPsola::latency_samples_for(spec, profile);
    const std::size_t per_channel =
        voices_[0].required_arena_bytes(spec, profile) +
        core::NewestFirstHistory<float>::required_arena_bytes(latency + 1) +
        core::PreallocatedArena::span_bytes<float>(kChunkFrames);
    return tracker_.required_arena_bytes(spec, profile) + breaker_.required_arena_bytes(spec) +
           spec.num_channels * per_channel +
           core::PreallocatedArena::span_bytes<float>(kChunkFrames);
}

bool RealTimeVocalEngine::prepare(const core::StreamSpec& spec, analysis::LatencyProfile profile,
                                  core::PreallocatedArena& arena) noexcept {
    is_ready_ = false;
    if (!is_supported(spec)) {
        return false;
    }
    channels_ = spec.num_channels;
    bool is_complete = tracker_.prepare(spec, profile, arena);
    for (uint32_t c = 0; c < channels_; ++c) {
        is_complete = voices_[c].prepare(spec, profile, arena) && is_complete;
        is_complete = dry_[c].prepare(voices_[c].latency_samples() + 1, arena) && is_complete;
        input_[c] = arena.allocate_span<float>(kChunkFrames);
    }
    breaker_.prepare(spec, arena);
    mono_ = arena.allocate_span<float>(kChunkFrames);
    retune_.prepare(kHopSec);
    // The synthesizer works on sound this old, so the vibrato has to be known for that moment.
    tracker_.set_vibrato_delay_sec(static_cast<double>(latency_samples()) / spec.sample_rate_hz);
    mix_step_ = static_cast<float>(1.0 / (kMixRampSec * spec.sample_rate_hz));
    is_ready_ = is_complete && !arena.exhausted();
    reset();
    return is_ready_;
}

void RealTimeVocalEngine::reset() noexcept AURA_RT_SAFE {
    if (!is_ready_) {
        return;
    }
    tracker_.reset();
    retune_.reset();
    breaker_.reset();
    for (uint32_t c = 0; c < channels_; ++c) {
        voices_[c].reset();
        dry_[c].reset();
    }
    telemetry_ = {};
    is_fresh_ = true;
}

void RealTimeVocalEngine::set_parameters(const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    tracker_.set_bleed_filter_enabled(parameters.sidechain_bleed_filter);
    const CharacterMode character =
        parameters.preserve_formants ? parameters.character : CharacterMode::ClassicGlottalSnap;
    for (uint32_t c = 0; c < channels_; ++c) {
        voices_[c].set_parameters({character, static_cast<double>(parameters.formant_shift_st),
                                   static_cast<double>(parameters.throat_length_pct)});
    }
    mix_goal_ = std::isfinite(parameters.dry_wet_mix)
                    ? std::clamp(parameters.dry_wet_mix, 0.0F, 1.0F)
                    : 1.0F;
    if (is_fresh_) {
        mix_ = mix_goal_;
        is_fresh_ = false;
    }
}

void RealTimeVocalEngine::analyze(std::size_t count,
                                  const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    if (channels_ == 1) {
        std::copy_n(input_[0].data(), count, mono_.data());
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            mono_[i] = 0.5F * (input_[0][i] + input_[1][i]);
        }
    }
    tracker_.process(mono_.first(count), [&](const analysis::PitchEpochFrame& frame) {
        const bool is_voiced = frame.pitch.f0_hz > 0.0;
        const double shift_cents =
            retune_.update({frame.vibrato, frame.phonation.state, is_voiced}, parameters);
        const SynthesisFrame hop{
            frame.time_sec,         frame.pitch.f0_hz,
            frame.pitch.confidence, frame.phonation.state,
            frame.epoch_time_sec,   shift_cents == 0.0 ? 1.0 : std::exp2(shift_cents / 1200.0)};
        for (uint32_t c = 0; c < channels_; ++c) {
            voices_[c].push_frame(hop);
        }
        telemetry_ = {frame.vibrato.carrier_cents + frame.vibrato.vibrato_cents,
                      retune_.target_cents(), shift_cents, is_voiced};
    });
}

void RealTimeVocalEngine::process_chunk(const core::AudioBlockView& block, std::size_t first,
                                        std::size_t count,
                                        const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    for (uint32_t c = 0; c < channels_; ++c) {
        std::transform(block.inputs[c] + first, block.inputs[c] + first + count, input_[c].data(),
                       [](float x) { return std::isfinite(x) ? x : 0.0F; });
    }
    analyze(count, parameters);

    std::array<float*, kMaxChannels> outputs{};
    const float first_mix = mix_;
    for (uint32_t c = 0; c < channels_; ++c) {
        outputs[c] = block.outputs[c] + first;
        voices_[c].process(input_[c].first(count), {outputs[c], count});
        mix_ = first_mix;
        for (std::size_t i = 0; i < count; ++i) {
            dry_[c].push(input_[c][i]);
            mix_ += std::clamp(mix_goal_ - mix_, -mix_step_, mix_step_);
            if (mix_ < 1.0F) {
                const float dry = dry_[c].data()[latency_samples()];
                outputs[c][i] = dry + mix_ * (outputs[c][i] - dry);
            }
        }
    }
    if (breaker_.process({outputs.data(), channels_}, static_cast<uint32_t>(count)) ==
        core::BreakerVerdict::StateResetRequired) {
        tracker_.reset();
        retune_.reset();
        for (uint32_t c = 0; c < channels_; ++c) {
            voices_[c].reset();
        }
    }
}

void RealTimeVocalEngine::process(const core::AudioBlockView& block,
                                  const RetuneParameters& parameters) noexcept AURA_RT_SAFE {
    if (!is_ready_ || block.num_channels != channels_) {
        for (uint32_t c = 0; c < block.num_channels; ++c) {
            std::fill_n(block.outputs[c], block.num_frames, 0.0F);
        }
        return;
    }
    if (block.num_frames == 0) {
        return;
    }
    const core::ScopedFlushDenormals no_denormals;
    set_parameters(parameters);
    for (std::size_t first = 0; first < block.num_frames; first += kChunkFrames) {
        process_chunk(block, first, std::min<std::size_t>(kChunkFrames, block.num_frames - first),
                      parameters);
    }
}

} // namespace aura::synthesis
