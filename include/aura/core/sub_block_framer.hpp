#pragma once
#include "aura/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace aura::core {

// Regroups arbitrary host blocks into hops of 0.5 ms of physical time. Hop k covers samples
// [floor(k * fs / 2000), floor((k + 1) * fs / 2000)): where 0.5 ms is not a whole number of
// samples (22.05 at 44.1 kHz) neighbouring hops differ by one sample and the grid never drifts.
class SubBlockFramer {
  public:
    static constexpr uint32_t kHopsPerSecond = 2000;

    [[nodiscard]] std::size_t required_arena_bytes(const StreamSpec& spec) const noexcept;
    void prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    // Longest hop this stream can produce.
    [[nodiscard]] uint32_t max_hop_samples() const noexcept AURA_RT_SAFE {
        return static_cast<uint32_t>(pending_.size());
    }

    // Calls on_hop(std::span<const float> hop, int64_t first_sample_index) for each completed hop.
    // Samples of an unfinished hop are kept for the next call.
    template <typename OnHop>
    void process(std::span<const float> input, OnHop&& on_hop) noexcept AURA_RT_SAFE {
        while (!input.empty() && hop_samples_ > 0) {
            const std::size_t count =
                std::min<std::size_t>(input.size(), hop_samples_ - pending_count_);
            std::copy_n(input.data(), count, pending_.data() + pending_count_);
            pending_count_ += static_cast<uint32_t>(count);
            input = input.subspan(count);
            if (pending_count_ == hop_samples_) {
                on_hop(std::span<const float>{pending_.data(), hop_samples_}, hop_start_sample_);
                begin_next_hop();
            }
        }
    }

  private:
    void begin_next_hop() noexcept AURA_RT_SAFE {
        hop_start_sample_ += hop_samples_;
        pending_count_ = 0;
        schedule_hop_length();
    }
    void schedule_hop_length() noexcept AURA_RT_SAFE;

    std::span<float> pending_;
    uint32_t sample_rate_hz_ = 0;
    uint32_t phase_ = 0; // Fractional hop boundary in units of 1 / kHopsPerSecond samples
    uint32_t hop_samples_ = 0;
    uint32_t pending_count_ = 0;
    int64_t hop_start_sample_ = 0;
};

} // namespace aura::core
