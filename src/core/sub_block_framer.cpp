#include "aura/core/sub_block_framer.hpp"

#include <cmath>

namespace aura::core {

namespace {
uint32_t integer_rate_hz(const StreamSpec& spec) noexcept {
    return static_cast<uint32_t>(std::lround(spec.sample_rate_hz));
}
std::size_t longest_hop_samples(uint32_t sample_rate_hz) noexcept {
    return (sample_rate_hz + SubBlockFramer::kHopsPerSecond - 1) / SubBlockFramer::kHopsPerSecond;
}
} // namespace

std::size_t SubBlockFramer::required_arena_bytes(const StreamSpec& spec) const noexcept {
    return PreallocatedArena::span_bytes<float>(longest_hop_samples(integer_rate_hz(spec)));
}

void SubBlockFramer::prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept {
    sample_rate_hz_ = integer_rate_hz(spec);
    pending_ = arena.allocate_span<float>(longest_hop_samples(sample_rate_hz_));
    reset();
}

void SubBlockFramer::reset() noexcept AURA_RT_SAFE {
    phase_ = 0;
    pending_count_ = 0;
    hop_start_sample_ = 0;
    hop_samples_ = 0;
    if (!pending_.empty()) {
        schedule_hop_length();
    }
}

void SubBlockFramer::schedule_hop_length() noexcept AURA_RT_SAFE {
    phase_ += sample_rate_hz_;
    hop_samples_ = phase_ / kHopsPerSecond;
    phase_ %= kHopsPerSecond;
}

} // namespace aura::core
