#include "render_plan.hpp"

#include <algorithm>
#include <cstddef>

namespace aura::host {

void render_regions(const RenderPlan& plan, int64_t song_position, std::span<float* const> outputs,
                    int num_frames) noexcept {
    for (float* const output : outputs) {
        std::fill_n(output, num_frames, 0.0F);
    }
    for (const RenderPlan::Region& region : plan.regions) {
        if (region.audio == nullptr || region.audio->channels.empty()) {
            continue;
        }
        const std::vector<std::vector<float>>& channels = region.audio->channels;
        const auto available = static_cast<int64_t>(channels[0].size());
        // Positions within the region whose source samples exist
        const int64_t first = std::max<int64_t>(0, -region.source_start);
        const int64_t last = std::min(region.length, available - region.source_start);
        const int64_t from = std::max(song_position, region.song_start + first);
        const int64_t to = std::min(song_position + num_frames, region.song_start + last);
        for (std::size_t c = 0; c < outputs.size() && from < to; ++c) {
            const std::vector<float>& source = channels[std::min(c, channels.size() - 1)];
            const float* const input =
                source.data() + (from - region.song_start + region.source_start);
            float* const output = outputs[c] + (from - song_position);
            for (int64_t n = 0; n < to - from; ++n) {
                output[n] += input[n];
            }
        }
    }
}

} // namespace aura::host
