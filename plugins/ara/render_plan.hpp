#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace aura::host {

// Samples of one ARA audio source, copied once the host grants access to them.
struct SourceAudio {
    double sample_rate_hz = 0.0;
    std::vector<std::vector<float>> channels;
};

// What one playback renderer plays. Immutable once published, so the audio thread needs no lock
// while the host edits the document.
struct RenderPlan {
    struct Region {
        int64_t song_start = 0;
        int64_t length = 0;
        int64_t source_start = 0;
        std::shared_ptr<const SourceAudio> audio;
    };
    std::vector<Region> regions;
};

// Overwrites `outputs` with the sum of all regions at `song_position`.
void render_regions(const RenderPlan& plan, int64_t song_position, std::span<float* const> outputs,
                    int num_frames) noexcept;

} // namespace aura::host
