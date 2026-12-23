#pragma once
#include "options.hpp"
#include "wav_file.hpp"

#include <string>

namespace aura::cli {

// Corrects `audio` in place. The latency is removed, so the result lines up with the input. Stereo
// shares one analysis; with more channels, each is a voice of its own. Returns an empty string on
// success, or what went wrong.
[[nodiscard]] std::string render(const Options& options, WavAudio& audio);

} // namespace aura::cli
