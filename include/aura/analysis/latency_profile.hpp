#pragma once
#include <cstdint>

namespace aura::analysis {

// The three real-time tracking profiles locked by ADR-002. A lower pitch floor costs audio latency.
enum class LatencyProfile : uint8_t {
    LiveHighMid = 0,
    LiveUniversal = 1, // Default
    LiveDeepBass = 2
};

[[nodiscard]] constexpr double min_f0_hz(LatencyProfile profile) noexcept {
    switch (profile) {
    case LatencyProfile::LiveHighMid:
        return 95.0;
    case LatencyProfile::LiveDeepBass:
        return 45.0;
    case LatencyProfile::LiveUniversal:
        break;
    }
    return 70.0;
}

// Delay budget of the audio path. Analysis only looks backwards and never adds to it.
[[nodiscard]] constexpr double algorithmic_latency_ms(LatencyProfile profile) noexcept {
    switch (profile) {
    case LatencyProfile::LiveHighMid:
        return 2.2;
    case LatencyProfile::LiveDeepBass:
        return 4.4;
    case LatencyProfile::LiveUniversal:
        break;
    }
    return 2.8;
}

} // namespace aura::analysis
