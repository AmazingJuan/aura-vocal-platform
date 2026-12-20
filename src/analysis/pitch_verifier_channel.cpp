#include "aura/analysis/pitch_verifier_channel.hpp"

namespace aura::analysis {

std::size_t PitchVerifierChannel::required_arena_bytes() noexcept {
    return core::SpscRingBuffer<Hop>::required_arena_bytes(kQueuedHops) +
           PitchVerifierSpectrum::required_arena_bytes() +
           PitchVerifierNetwork::required_arena_bytes() +
           core::PreallocatedArena::span_bytes<float>(PitchVerifierSpectrum::kFeatures);
}

bool PitchVerifierChannel::prepare(core::PreallocatedArena& arena) noexcept {
    queue_.prepare(kQueuedHops, arena);
    const bool has_spectrum = spectrum_.prepare(arena);
    const bool has_network = network_.prepare(arena);
    features_ = arena.allocate_span<float>(PitchVerifierSpectrum::kFeatures);
    expected_sample_pos_ = 0;
    heard_stream_ = filling_.stream;
    restart();
    return has_spectrum && has_network && !arena.exhausted();
}

void PitchVerifierChannel::push(float sample) noexcept AURA_RT_SAFE {
    filling_.samples[filled_] = sample;
    if (++filled_ == kHop) {
        static_cast<void>(queue_.try_push(filling_));
        filling_.first_sample_pos += static_cast<int64_t>(kHop);
        filled_ = 0;
    }
}

void PitchVerifierChannel::restart() noexcept AURA_RT_SAFE {
    filling_.first_sample_pos = 0;
    ++filling_.stream;
    filled_ = 0;
}

const NeuralPitchPrior& PitchVerifierChannel::latest() noexcept AURA_RT_SAFE {
    static_cast<void>(answer_.try_load(cached_)); // On interference the previous answer stays
    return cached_.stream == filling_.stream ? cached_.prior : none_;
}

void PitchVerifierChannel::run_pending() noexcept {
    bool has_news = false;
    while (queue_.try_pop(hearing_)) {
        if (hearing_.stream != heard_stream_ || hearing_.first_sample_pos != expected_sample_pos_) {
            spectrum_.reset();
            network_.reset();
        }
        heard_stream_ = hearing_.stream;
        expected_sample_pos_ = hearing_.first_sample_pos + static_cast<int64_t>(kHop);
        spectrum_.process(hearing_.samples, features_);
        network_.push_features(features_);
        has_news = true;
    }
    if (!has_news) {
        return;
    }
    network_.infer();
    Answer answer{.prior = network_.prior(), .stream = heard_stream_};
    answer.prior.reference_sample_pos =
        expected_sample_pos_ - static_cast<int64_t>(PitchVerifierSpectrum::kWindow / 2);
    answer_.store(answer);
}

} // namespace aura::analysis
