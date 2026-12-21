#pragma once
#include "aura/analysis/latency_profile.hpp"
#include "aura/core/types.hpp"
#include "aura/synthesis/retune_law.hpp"

#include <span>
#include <string>
#include <string_view>

namespace aura::cli {

struct Options {
    std::string input;
    std::string output;
    RetuneParameters parameters;
    analysis::LatencyProfile range = analysis::LatencyProfile::LiveUniversal;
    core::EngineQualityProfile quality = core::EngineQualityProfile::RealTimeStudioHQ;
    bool uses_verifier = true; // As in the plugin; off reproduces ADR-015's measurements
    bool wants_help = false;
};

[[nodiscard]] std::string usage();

// Returns an empty string on success, or what is wrong with the arguments.
[[nodiscard]] std::string parse_options(std::span<const std::string_view> arguments,
                                        Options& options);

} // namespace aura::cli
