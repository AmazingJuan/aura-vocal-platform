#include "aura/analysis/pitch_epoch_tracker.hpp"

#include <cmath>

namespace aura::analysis {

namespace {

constexpr double kRateHz = core::SidechainDecimator::kOutputRateHz;
constexpr double kGroupDelaySec = 1.0e-3 * core::SidechainDecimator::kGroupDelayMs;
constexpr double kHopSec = static_cast<double>(PitchEpochTracker::kHopSamples) / kRateHz;
constexpr int kMaxGapHops = 40;   // A pause beyond 20 ms starts a new note
constexpr float kMaxInput = 8.0F; // +18 dBFS

// One bad host sample must not poison the recursive filters.
float sanitize(float sample) noexcept {
    return std::isfinite(sample) ? std::clamp(sample, -kMaxInput, kMaxInput) : 0.0F;
}

} // namespace

std::size_t PitchEpochTracker::required_arena_bytes(const core::StreamSpec& spec,
                                                    LatencyProfile profile) const noexcept {
    // The sidechain never holds more samples than the host input it came from.
    return decimator_.required_arena_bytes(spec) + BleedSuppressor::required_arena_bytes() +
           NsdfPitchDetector::required_arena_bytes(profile) +
           ZffEpochDetector::required_arena_bytes(profile) +
           2 * core::PreallocatedArena::span_bytes<float>(kChunkFrames);
}

bool PitchEpochTracker::prepare(const core::StreamSpec& spec, LatencyProfile profile,
                                core::PreallocatedArena& arena) noexcept {
    decimator_.prepare(spec, arena);
    const bool has_suppressor = suppressor_.prepare(arena);
    const bool has_pitch = pitch_detector_.prepare(profile, arena);
    const bool has_epochs = epoch_detector_.prepare(profile, arena);
    sanitized_ = arena.allocate_span<float>(kChunkFrames);
    sidechain_ = arena.allocate_span<float>(kChunkFrames);
    is_ready_ = has_suppressor && has_pitch && has_epochs && !arena.exhausted();
    vibrato_filter_.prepare(kHopSec);
    clear_state();
    return is_ready_;
}

void PitchEpochTracker::reset() noexcept AURA_RT_SAFE {
    if (!is_ready_) {
        return;
    }
    decimator_.reset();
    suppressor_.reset();
    pitch_detector_.reset();
    epoch_detector_.reset();
    vibrato_filter_.reset();
    clear_state();
}

void PitchEpochTracker::connect_verifier(PitchVerifierChannel* verifier) noexcept {
    verifier_ = verifier;
    if (is_ready_) {
        reset(); // Both count samples from the same instant
    }
}

void PitchEpochTracker::clear_state() noexcept AURA_RT_SAFE {
    if (verifier_ != nullptr) {
        verifier_->restart();
    }
    classifier_.reset();
    frame_ = {};
    samples_seen_ = 0;
    hop_energy_ = 0.0;
    unvoiced_hops_ = 0;
}

std::size_t PitchEpochTracker::decimate(std::span<const float> input) noexcept AURA_RT_SAFE {
    for (std::size_t i = 0; i < input.size(); ++i) {
        sanitized_[i] = sanitize(input[i]);
    }
    return decimator_.process(sanitized_.first(input.size()), sidechain_);
}

bool PitchEpochTracker::advance(float sample) noexcept AURA_RT_SAFE {
    if (verifier_ != nullptr) {
        verifier_->push(sample); // Trained on the unfiltered signal
    }
    sample = suppressor_.process(sample);
    pitch_detector_.push(sample);
    const auto epoch = epoch_detector_.process(sample, frame_.pitch.period_samples);
    if (epoch.has_value()) {
        frame_.epoch_time_sec = epoch->time_samples / kRateHz - kGroupDelaySec;
        frame_.epoch_amplitude = epoch->amplitude;
    }
    hop_energy_ += static_cast<double>(sample) * static_cast<double>(sample);
    ++samples_seen_;
    if (static_cast<std::size_t>(samples_seen_) % kHopSamples != 0) {
        return false;
    }
    complete_hop();
    return true;
}

void PitchEpochTracker::complete_hop() noexcept AURA_RT_SAFE {
    frame_.time_sec = static_cast<double>(samples_seen_ - 1) / kRateHz;
    PitchHint hint;
    if (verifier_ != nullptr) {
        const NeuralPitchPrior& prior = verifier_->latest();
        hint.weight = prior_weight(prior, samples_seen_);
        hint.period_samples =
            hint.weight > 0.0 ? kRateHz / static_cast<double>(prior.f0_prior_hz) : 0.0;
    }
    frame_.pitch = pitch_detector_.estimate(hint);
    frame_.phonation = classifier_.classify(hop_energy_ / static_cast<double>(kHopSamples),
                                            epoch_detector_.residual(), frame_.pitch);
    hop_energy_ = 0.0;
    if (frame_.pitch.f0_hz <= 0.0) {
        if (++unvoiced_hops_ > kMaxGapHops) {
            vibrato_filter_.reset();
        }
        return;
    }
    unvoiced_hops_ = 0;
    frame_.vibrato = vibrato_filter_.update(1200.0 * std::log2(frame_.pitch.f0_hz / 440.0),
                                            frame_.pitch.confidence,
                                            frame_.pitch.delay_samples / kRateHz + kGroupDelaySec);
}

} // namespace aura::analysis
