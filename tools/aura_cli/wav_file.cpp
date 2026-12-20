#include "wav_file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <string_view>

namespace aura::cli {

namespace {

using Bytes = std::vector<unsigned char>;

constexpr uint32_t kPcmTag = 1;
constexpr uint32_t kFloatTag = 3;
constexpr uint32_t kExtensibleTag = 0xFFFE;
constexpr std::size_t kMaxChannels = 64;

uint32_t little_endian(std::span<const unsigned char> bytes, std::size_t at, std::size_t count) {
    uint32_t value = 0;
    for (std::size_t k = 0; k < count; ++k) {
        value |= static_cast<uint32_t>(bytes[at + k]) << (8 * k);
    }
    return value;
}

void append(Bytes& bytes, uint32_t value, std::size_t count) {
    for (std::size_t k = 0; k < count; ++k) {
        bytes.push_back(static_cast<unsigned char>(value >> (8 * k) & 0xFFU));
    }
}

void append(Bytes& bytes, std::string_view text) {
    bytes.insert(bytes.end(), text.begin(), text.end());
}

bool has_tag(std::span<const unsigned char> bytes, std::size_t at, std::string_view tag) {
    return std::equal(tag.begin(), tag.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at),
                      [](char a, unsigned char b) { return static_cast<unsigned char>(a) == b; });
}

std::size_t sample_bytes(WavFormat format) {
    switch (format) {
    case WavFormat::Pcm16:
        return 2;
    case WavFormat::Pcm24:
        return 3;
    case WavFormat::Pcm32:
    case WavFormat::Float32:
        break;
    }
    return 4;
}

float decode(std::span<const unsigned char> bytes, std::size_t at, WavFormat format) {
    const std::size_t width = sample_bytes(format);
    const uint32_t raw = little_endian(bytes, at, width);
    if (format == WavFormat::Float32) {
        return std::bit_cast<float>(raw);
    }
    // Left-aligned, so that the sign bit is where int32_t has it
    const auto value = static_cast<int32_t>(raw << (32 - 8 * width));
    return static_cast<float>(static_cast<double>(value) / 2147483648.0);
}

uint32_t encode(float sample, WavFormat format) {
    if (format == WavFormat::Float32) {
        return std::bit_cast<uint32_t>(sample);
    }
    const double scale = std::exp2(8.0 * static_cast<double>(sample_bytes(format)) - 1.0);
    const double value = std::isfinite(sample) ? static_cast<double>(sample) : 0.0;
    const double rounded = std::clamp(std::round(value * scale), -scale, scale - 1.0);
    return static_cast<uint32_t>(static_cast<int32_t>(rounded));
}

bool find_format(uint32_t tag, uint32_t bits, WavFormat& format) {
    if (tag == kFloatTag && bits == 32) {
        format = WavFormat::Float32;
    } else if (tag == kPcmTag && bits == 16) {
        format = WavFormat::Pcm16;
    } else if (tag == kPcmTag && bits == 24) {
        format = WavFormat::Pcm24;
    } else if (tag == kPcmTag && bits == 32) {
        format = WavFormat::Pcm32;
    } else {
        return false;
    }
    return true;
}

} // namespace

std::string read_wav(const std::filesystem::path& path, WavAudio& audio) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return "cannot open the file";
    }
    const std::string content{std::istreambuf_iterator<char>(file), {}};
    const Bytes bytes(content.begin(), content.end());
    if (bytes.size() < 12 || !has_tag(bytes, 0, "RIFF") || !has_tag(bytes, 8, "WAVE")) {
        return "not a WAV file";
    }
    std::size_t channels = 0;
    for (std::size_t at = 12; bytes.size() - at >= 8;) {
        const std::size_t start = at + 8;
        // Streamed files leave the size of the last chunk open
        const std::size_t size =
            std::min<std::size_t>(little_endian(bytes, at + 4, 4), bytes.size() - start);
        if (has_tag(bytes, at, "fmt ") && size >= 16) {
            uint32_t tag = little_endian(bytes, start, 2);
            if (tag == kExtensibleTag && size >= 26) {
                tag = little_endian(bytes, start + 24, 2);
            }
            channels = little_endian(bytes, start + 2, 2);
            audio.sample_rate_hz = little_endian(bytes, start + 4, 4);
            if (channels == 0 || channels > kMaxChannels ||
                !find_format(tag, little_endian(bytes, start + 14, 2), audio.format)) {
                return "unsupported format; use 16, 24 or 32 bit PCM, or 32 bit float";
            }
        } else if (has_tag(bytes, at, "data")) {
            if (channels == 0) {
                return "the audio comes before its format";
            }
            const std::size_t width = sample_bytes(audio.format);
            const std::size_t frames = size / (width * channels);
            audio.channels.assign(channels, std::vector<float>(frames));
            for (std::size_t n = 0; n < frames * channels; ++n) {
                audio.channels[n % channels][n / channels] =
                    decode(bytes, start + n * width, audio.format);
            }
            return {};
        }
        const std::size_t advance = size + size % 2;
        if (advance > bytes.size() - start) {
            break;
        }
        at = start + advance;
    }
    return "the file holds no audio";
}

std::string write_wav(const std::filesystem::path& path, const WavAudio& audio) {
    const std::size_t channels = audio.channels.size();
    const std::size_t frames = channels == 0 ? 0 : audio.channels[0].size();
    const std::size_t width = sample_bytes(audio.format);
    const std::size_t data_bytes = frames * channels * width;
    if (channels == 0 || channels > kMaxChannels ||
        data_bytes > std::numeric_limits<uint32_t>::max() - 64) {
        return "the audio does not fit into a WAV file";
    }
    const auto frame_bytes = static_cast<uint32_t>(channels * width);
    Bytes bytes;
    bytes.reserve(data_bytes + 45);
    append(bytes, "RIFF");
    append(bytes, static_cast<uint32_t>(36 + data_bytes + data_bytes % 2), 4);
    append(bytes, "WAVEfmt ");
    append(bytes, 16, 4);
    append(bytes, audio.format == WavFormat::Float32 ? kFloatTag : kPcmTag, 2);
    append(bytes, static_cast<uint32_t>(channels), 2);
    append(bytes, audio.sample_rate_hz, 4);
    append(bytes, audio.sample_rate_hz * frame_bytes, 4);
    append(bytes, frame_bytes, 2);
    append(bytes, static_cast<uint32_t>(8 * width), 2);
    append(bytes, "data");
    append(bytes, static_cast<uint32_t>(data_bytes), 4);
    for (std::size_t n = 0; n < frames; ++n) {
        for (const std::vector<float>& channel : audio.channels) {
            append(bytes, encode(channel[n], audio.format), width);
        }
    }
    if (data_bytes % 2 != 0) {
        bytes.push_back(0);
    }
    std::ofstream file(path, std::ios::binary);
    std::ranges::copy(bytes, std::ostreambuf_iterator<char>(file));
    file.flush();
    return file ? std::string{} : "cannot write the file";
}

} // namespace aura::cli
