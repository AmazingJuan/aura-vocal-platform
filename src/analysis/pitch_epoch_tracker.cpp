#include "aura/analysis/pitch_epoch_tracker.hpp"

#include <cmath>

namespace aura::analysis {

namespace {

constexpr double kRateHz = core::SidechainDecimator::kOutputRateHz;
constexpr double kGroupDelaySec = 1.0e-3 * core::SidechainDecimator::kGroupDelayMs;
constexpr float kMaxInput = 8.0F; // +18 dBFS

// One bad host sample must not poison the recursive filters.
float sanitize(float sample) noexcept {
    return std::isfinite(sample) ? std::clamp(sample, -kMaxInput, kMaxInput) : 0.0F;
}

} // namespace

std::size_t PitchEpochTracker::required_arena_bytes(const core::StreamSpec& spec,
                                                    LatencyProfile profile) const noexcept {
    // The sidechain never holds more samples than the host input it came from.
    return decimator_.required_arena_bytes(spec) +
           NsdfPitchDetector::required_arena_bytes(profile) +
           ZffEpochDetector::required_arena_bytes(profile) +
           2 * core::PreallocatedArena::span_bytes<float>(kChunkFrames);
}

bool PitchEpochTracker::prepare(const core::StreamSpec& spec, LatencyProfile profile,
                                core::PreallocatedArena& arena) noexcept {
    decimator_.prepare(spec, arena);
    const bool has_pitch = pitch_detector_.prepare(profile, arena);
    const bool has_epochs = epoch_detector_.prepare(profile, arena);
    sanitized_ = arena.allocate_span<float>(kChunkFrames);
    sidechain_ = arena.allocate_span<float>(kChunkFrames);
    is_ready_ = has_pitch && has_epochs && !arena.exhausted();
    frame_ = {};
    samples_seen_ = 0;
    return is_ready_;
}

void PitchEpochTracker::reset() noexcept AURA_RT_SAFE {
    if (!is_ready_) {
        return;
    }
    decimator_.reset();
    pitch_detector_.reset();
    epoch_detector_.reset();
    frame_ = {};
    samples_seen_ = 0;
}

std::size_t PitchEpochTracker::decimate(std::span<const float> input) noexcept AURA_RT_SAFE {
    for (std::size_t i = 0; i < input.size(); ++i) {
        sanitized_[i] = sanitize(input[i]);
    }
    return decimator_.process(sanitized_.first(input.size()), sidechain_);
}

bool PitchEpochTracker::advance(float sample) noexcept AURA_RT_SAFE {
    pitch_detector_.push(sample);
    const auto epoch = epoch_detector_.process(sample, frame_.pitch.period_samples);
    if (epoch.has_value()) {
        frame_.epoch_time_sec = epoch->time_samples / kRateHz - kGroupDelaySec;
        frame_.epoch_amplitude = epoch->amplitude;
    }
    const auto index = static_cast<double>(samples_seen_++);
    if (static_cast<std::size_t>(samples_seen_) % kHopSamples != 0) {
        return false;
    }
    frame_.time_sec = index / kRateHz;
    frame_.pitch = pitch_detector_.estimate();
    return true;
}

} // namespace aura::analysis
