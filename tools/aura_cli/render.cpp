#include "render.hpp"

#include "aura/analysis/pitch_verifier_channel.hpp"
#include "aura/analysis/pitch_verifier_worker.hpp"
#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/vocal_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace aura::cli {

namespace {

// The plugin's verifier thread answers every few milliseconds. Answering after blocks of that
// length gives the engine answers as old as in the plugin, and the same output on every run.
std::size_t block_frames(double sample_rate_hz) {
    constexpr double kPollingSec = 1.0e-3 * analysis::PitchVerifierWorker::kPollingPeriodMs;
    return static_cast<std::size_t>(std::ceil(kPollingSec * sample_rate_hz));
}

bool render_voice(const Options& options, double sample_rate_hz,
                  std::span<std::vector<float>> channels) {
    const std::size_t block_size = block_frames(sample_rate_hz);
    const core::StreamSpec spec{sample_rate_hz, static_cast<uint32_t>(block_size),
                                static_cast<uint32_t>(channels.size()), options.quality};
    RealTimeVocalEngine engine;
    core::ArenaStorage storage(engine.required_arena_bytes(spec, options.range));
    core::PreallocatedArena arena(storage.bytes());
    if (!engine.prepare(spec, options.range, arena)) {
        return false;
    }
    analysis::PitchVerifierChannel verifier;
    core::ArenaStorage verifier_storage(analysis::PitchVerifierChannel::required_arena_bytes());
    core::PreallocatedArena verifier_arena(verifier_storage.bytes());
    const bool has_verifier = options.uses_verifier && verifier.prepare(verifier_arena);
    if (has_verifier) {
        engine.connect_verifier(&verifier);
    }
    const std::size_t latency = engine.latency_samples();
    const std::size_t frames = channels[0].size();
    for (std::vector<float>& channel : channels) {
        channel.resize(frames + latency);
    }
    for (std::size_t first = 0; first < frames + latency; first += block_size) {
        std::array<float*, RealTimeVocalEngine::kMaxChannels> block{};
        for (std::size_t c = 0; c < channels.size(); ++c) {
            block[c] = channels[c].data() + first;
        }
        const std::size_t count = std::min(block_size, frames + latency - first);
        engine.process({block.data(), block.data(), spec.num_channels, static_cast<uint32_t>(count),
                        static_cast<int64_t>(first)},
                       options.parameters);
        if (has_verifier) {
            verifier.run_pending();
        }
    }
    for (std::vector<float>& channel : channels) {
        channel.erase(channel.begin(), channel.begin() + static_cast<std::ptrdiff_t>(latency));
    }
    return true;
}

} // namespace

std::string render(const Options& options, WavAudio& audio) {
    const std::size_t step = audio.channels.size() == 2 ? 2 : 1;
    for (std::size_t c = 0; c < audio.channels.size(); c += step) {
        if (!render_voice(options, audio.sample_rate_hz,
                          std::span(audio.channels).subspan(c, step))) {
            return "unsupported sample rate; use 44.1 to 192 kHz";
        }
    }
    return {};
}

} // namespace aura::cli
