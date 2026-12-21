#include "options.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace aura::cli {

namespace {

// "Major Pentatonic" and "major-pentatonic" are the same name.
std::string normalized(std::string_view text) {
    std::string result(text);
    std::ranges::transform(result, result.begin(), [](char c) {
        return c == ' ' || c == '_'
                   ? '-'
                   : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return result;
}

struct Number {
    std::string_view name;
    float RetuneParameters::*field;
    double lowest;
    double highest;
    double scale; // From the unit of the option to that of the field
    std::string_view help;
};
constexpr std::array kNumbers{
    Number{"--retune-ms", &RetuneParameters::retune_speed_ms, 0, 400, 1, "0 snaps, 400 is slow"},
    Number{"--scoop", &RetuneParameters::transition_scoop_pct, 0, 100, 1, "% of glides kept"},
    Number{"--humanize", &RetuneParameters::humanize_pct, 0, 100, 1, "% freedom of long notes"},
    Number{"--vibrato", &RetuneParameters::vibrato_depth_pct, 0, 200, 1, "% of the sung vibrato"},
    Number{"--formant", &RetuneParameters::formant_shift_st, -12, 12, 1, "semitones"},
    Number{"--throat", &RetuneParameters::throat_length_pct, 70, 140, 1, "% length"},
    Number{"--mix", &RetuneParameters::dry_wet_mix, 0, 100, 0.01, "% processed"}};

struct Flag {
    std::string_view name;
    bool RetuneParameters::*field;
    bool value;
    std::string_view help;
};
constexpr std::array kFlags{
    Flag{"--free-formants", &RetuneParameters::preserve_formants, false, "formants follow pitch"},
    Flag{"--tune-fry", &RetuneParameters::protect_vocal_fry, false, "correct vocal fry as well"},
    Flag{"--bleed-filter", &RetuneParameters::sidechain_bleed_filter, true,
         "for microphones that also hear a band"}};

constexpr std::array<std::string_view, 3> kCharacters{"organic", "snap", "pop"};
constexpr std::array<std::string_view, 3> kRanges{"high", "universal", "bass"};
constexpr std::array<std::string_view, 2> kQualities{"live", "studio"};

std::string_view option_name(std::string_view name) {
    return name;
}
std::string_view option_name(const synthesis::ScalePreset& preset) {
    return preset.name;
}

template <typename Table> bool find(const Table& table, std::string_view text, std::size_t& index) {
    const std::string wanted = normalized(text);
    for (std::size_t k = 0; k < table.size(); ++k) {
        if (normalized(option_name(table[k])) == wanted) {
            index = k;
            return true;
        }
    }
    return false;
}

template <typename Table> std::string list(const Table& table) {
    std::string text;
    for (const auto& entry : table) {
        text += (text.empty() ? "" : ", ") + normalized(option_name(entry));
    }
    return text;
}

bool read_number(std::string_view text, double lowest, double highest, double& value) {
    const std::string copy(text);
    char* end = nullptr;
    value = std::strtod(copy.c_str(), &end);
    return !copy.empty() && end == copy.c_str() + copy.size() && value >= lowest &&
           value <= highest;
}

std::string set_value(std::string_view name, std::string_view value, Options& options) {
    const std::string bad = "invalid value for " + std::string(name) + ": " + std::string(value);
    double number = 0.0;
    std::size_t index = 0;
    const auto entry = std::ranges::find(kNumbers, name, &Number::name);
    if (entry != kNumbers.end()) {
        if (!read_number(value, entry->lowest, entry->highest, number)) {
            return bad;
        }
        options.parameters.*(entry->field) = static_cast<float>(number * entry->scale);
    } else if (name == "--key") {
        if (!find(synthesis::kKeyNames, value, index)) {
            return bad;
        }
        options.parameters.scale.root_key = static_cast<uint8_t>(index);
    } else if (name == "--scale") {
        if (!find(synthesis::kScalePresets, value, index)) {
            return bad;
        }
        options.parameters.scale.active_degrees_mask =
            synthesis::kScalePresets[index].active_degrees_mask;
    } else if (name == "--a4") {
        if (!read_number(value, 400.0, 480.0, number)) {
            return bad;
        }
        options.parameters.scale.concert_a4_hz = static_cast<float>(number);
    } else if (name == "--note") {
        if (!read_number(value, 0.0, 127.0, number)) {
            return bad;
        }
        options.parameters.midi_target_override = true;
        options.parameters.midi_target_cents = static_cast<float>(100.0 * (number - 69.0));
    } else if (name == "--character") {
        if (!find(kCharacters, value, index)) {
            return bad;
        }
        options.parameters.character = static_cast<CharacterMode>(index);
    } else if (name == "--range") {
        if (!find(kRanges, value, index)) {
            return bad;
        }
        options.range = static_cast<analysis::LatencyProfile>(index);
    } else if (name == "--quality") {
        if (!find(kQualities, value, index)) {
            return bad;
        }
        options.quality = static_cast<core::EngineQualityProfile>(index);
    } else {
        return "unknown option: " + std::string(name);
    }
    return {};
}

} // namespace

std::string usage() {
    std::string text = "Usage: aura_cli input.wav output.wav [options]\n\n"
                       "  --key X          " +
                       list(synthesis::kKeyNames) + "\n  --scale X        " +
                       list(synthesis::kScalePresets) + "\n  --character X    " +
                       list(kCharacters) + "\n  --range X        " + list(kRanges) +
                       "\n  --quality X      " + list(kQualities) +
                       "\n  --a4 HZ          400..480, default 440\n"
                       "  --note N         pull everything to this MIDI note\n"
                       "  --no-verifier    without the neural octave check of the plugin\n";
    const auto add = [&text](std::string_view name, std::string_view help) {
        text += "  " + std::string(name) +
                std::string(17 - std::min<std::size_t>(16, name.size()), ' ') + std::string(help) +
                "\n";
    };
    for (const Number& number : kNumbers) {
        add(std::string(number.name) + " N", number.help);
    }
    for (const Flag& flag : kFlags) {
        add(flag.name, flag.help);
    }
    return text;
}

std::string parse_options(std::span<const std::string_view> arguments, Options& options) {
    for (std::size_t k = 0; k < arguments.size(); ++k) {
        const std::string_view argument = arguments[k];
        const auto flag = std::ranges::find(kFlags, argument, &Flag::name);
        if (argument == "--help" || argument == "-h") {
            options.wants_help = true;
            return {};
        }
        if (flag != kFlags.end()) {
            options.parameters.*(flag->field) = flag->value;
        } else if (argument == "--no-verifier") {
            options.uses_verifier = false;
        } else if (argument.starts_with("--")) {
            if (k + 1 == arguments.size()) {
                return "missing value for " + std::string(argument);
            }
            std::string problem = set_value(argument, arguments[++k], options);
            if (!problem.empty()) {
                return problem;
            }
        } else if (options.input.empty()) {
            options.input = argument;
        } else if (options.output.empty()) {
            options.output = argument;
        } else {
            return "unexpected argument: " + std::string(argument);
        }
    }
    return options.output.empty() ? "an input and an output file are needed" : std::string{};
}

} // namespace aura::cli
