#include "options.hpp"
#include "render.hpp"
#include "support/harmonic_vowel.hpp"
#include "wav_file.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using aura::cli::Options;
using aura::cli::WavAudio;
using aura::cli::WavFormat;

class WavFile : public testing::Test {
  protected:
    void TearDown() override { std::filesystem::remove(path_); }
    std::string content() const {
        std::ifstream file(path_, std::ios::binary);
        return {std::istreambuf_iterator<char>(file), {}};
    }
    void write(const std::string& bytes) const {
        std::ofstream(path_, std::ios::binary)
            .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    std::filesystem::path path_ =
        std::filesystem::temp_directory_path() /
        (std::string("aura_") + testing::UnitTest::GetInstance()->current_test_info()->name() +
         ".wav");
};

WavAudio example(WavFormat format) {
    return {48000, format, {{0.0F, 0.5F, -1.0F}, {0.25F, -0.125F, 0.75F}}};
}

TEST_F(WavFile, EveryFormatSurvivesTheRoundTrip) {
    for (const auto format :
         {WavFormat::Pcm16, WavFormat::Pcm24, WavFormat::Pcm32, WavFormat::Float32}) {
        const WavAudio written = example(format);
        ASSERT_EQ(aura::cli::write_wav(path_, written), "");
        WavAudio read;
        ASSERT_EQ(aura::cli::read_wav(path_, read), "");
        EXPECT_EQ(read.sample_rate_hz, written.sample_rate_hz);
        EXPECT_EQ(read.format, format);
        EXPECT_EQ(read.channels, written.channels);
    }
}

TEST_F(WavFile, IntegerFormatsClipInsteadOfWrapping) {
    ASSERT_EQ(aura::cli::write_wav(path_, {48000, WavFormat::Pcm32, {{3.0F, -3.0F, NAN}}}), "");
    WavAudio read;
    ASSERT_EQ(aura::cli::read_wav(path_, read), "");
    EXPECT_NEAR(read.channels[0][0], 1.0F, 1.0e-6F);
    EXPECT_EQ(read.channels[0][1], -1.0F);
    EXPECT_EQ(read.channels[0][2], 0.0F);
}

// Truncated and damaged files are refused or read in part, never read out of bounds (ASan job).
TEST_F(WavFile, DamagedFilesAreHarmless) {
    ASSERT_EQ(aura::cli::write_wav(path_, example(WavFormat::Pcm24)), "");
    const std::string good = content();
    WavAudio audio;
    for (std::size_t size = 0; size < good.size(); ++size) {
        write(good.substr(0, size));
        EXPECT_EQ(aura::cli::read_wav(path_, audio).empty(), size >= 44) << size;
    }
    std::mt19937 rng(1);
    for (int round = 0; round < 500; ++round) {
        std::string bad = good;
        for (int k = 0; k < 4; ++k) {
            bad[rng() % bad.size()] = static_cast<char>(rng() % 256);
        }
        write(bad);
        (void)aura::cli::read_wav(path_, audio);
    }
    EXPECT_NE(aura::cli::read_wav(path_.string() + ".missing", audio), "");
}

std::string parse(const std::vector<std::string_view>& arguments, Options& options) {
    return aura::cli::parse_options(arguments, options);
}

TEST(CliOptions, ReadsEverySetting) {
    Options options;
    EXPECT_EQ(parse({"in.wav",         "out.wav",
                     "--key",          "f#",
                     "--scale",        "minor-pentatonic",
                     "--retune-ms",    "0",
                     "--mix",          "50",
                     "--character",    "snap",
                     "--range",        "bass",
                     "--quality",      "live",
                     "--note",         "57",
                     "--bleed-filter", "--formant",
                     "-2.5",           "--no-verifier"},
                    options),
              "");
    EXPECT_FALSE(options.uses_verifier);
    EXPECT_EQ(options.input, "in.wav");
    EXPECT_EQ(options.output, "out.wav");
    EXPECT_EQ(options.parameters.scale.root_key, 6);
    EXPECT_EQ(options.parameters.scale.active_degrees_mask, 0x4A9U);
    EXPECT_EQ(options.parameters.retune_speed_ms, 0.0F);
    EXPECT_EQ(options.parameters.dry_wet_mix, 0.5F);
    EXPECT_EQ(options.parameters.formant_shift_st, -2.5F);
    EXPECT_EQ(options.parameters.character, aura::CharacterMode::ClassicGlottalSnap);
    EXPECT_EQ(options.range, aura::analysis::LatencyProfile::LiveDeepBass);
    EXPECT_EQ(options.quality, aura::core::EngineQualityProfile::RealTimeLiveStage);
    EXPECT_TRUE(options.parameters.sidechain_bleed_filter);
    EXPECT_TRUE(options.parameters.midi_target_override);
    EXPECT_EQ(options.parameters.midi_target_cents, -1200.0F);
}

TEST(CliOptions, ReportsMistakes) {
    // Vectors own their elements; the arrays behind nested initializer lists may already be gone
    for (const auto& arguments :
         std::vector<std::vector<std::string_view>>{{},
                                                    {"in.wav"},
                                                    {"a", "b", "c"},
                                                    {"a", "b", "--key"},
                                                    {"a", "b", "--key", "H"},
                                                    {"a", "b", "--retune-ms", "401"},
                                                    {"a", "b", "--retune-ms", "nan"},
                                                    {"a", "b", "--retune-ms", "5x"},
                                                    {"a", "b", "--nonsense", "1"}}) {
        Options options;
        EXPECT_NE(parse(arguments, options), "");
    }
}

TEST(CliRender, OutputLinesUpWithTheInput) {
    const auto voice = aura::test::harmonic_vowel(44100.0, 215.0, aura::test::kTestVowels[0], 0.3);
    Options options;
    EXPECT_TRUE(options.uses_verifier);               // Renders as the plugin plays
    options.parameters.scale.active_degrees_mask = 0; // Nothing to correct: the input itself
    for (const bool uses_verifier : {true, false}) {
        options.uses_verifier = uses_verifier;
        for (const std::size_t channels : {1U, 2U, 3U}) {
            WavAudio audio{44100, WavFormat::Float32, {channels, voice}};
            ASSERT_EQ(aura::cli::render(options, audio), "");
            EXPECT_EQ(audio.channels, std::vector(channels, voice));
        }
    }
    WavAudio slow{8000, WavFormat::Float32, {voice}};
    EXPECT_NE(aura::cli::render(options, slow), "");
}

} // namespace
