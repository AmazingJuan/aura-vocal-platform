#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace aura::cli {

enum class WavFormat : uint8_t { Pcm16, Pcm24, Pcm32, Float32 };

struct WavAudio {
    uint32_t sample_rate_hz = 0;
    WavFormat format = WavFormat::Pcm24;
    std::vector<std::vector<float>> channels; // All of the same length
};

// Both return an empty string on success, or what went wrong. The file is not trusted: every size
// in it is checked against the bytes that are there.
[[nodiscard]] std::string read_wav(const std::filesystem::path& path, WavAudio& audio);
// Integer formats clip at full scale.
[[nodiscard]] std::string write_wav(const std::filesystem::path& path, const WavAudio& audio);

} // namespace aura::cli
