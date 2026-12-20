#pragma once
#include "aura/core/preallocated_arena.hpp"
#include "aura/core/rt_annotations.hpp"

#include <cstdint>

namespace aura::core {

inline constexpr double kMinSampleRateHz = 44100.0;
inline constexpr double kMaxSampleRateHz = 192000.0;
inline constexpr uint32_t kMaxBlockFrames = 4096;

enum class EngineQualityProfile : uint8_t {
    RealTimeLiveStage = 0, // <= 2.8 ms algorithmic latency
    RealTimeStudioHQ = 1,  // <= 7.5 ms algorithmic latency
    OfflineARAStudio = 2   // Unconstrained lookahead, tile-rendered
};

enum class PhonationState : uint8_t {
    Silence = 0,
    Unvoiced = 1,   // Sibilants /f/, /s/, /sh/, aspiration
    Plosive = 2,    // Sharp transient burst /p/, /t/, /k/, glottal click
    ModalVoice = 3, // Normal periodic phonation (M1/M2/Falsetto)
    VocalFryM0 = 4  // Subharmonic / period-doubled creaky voice
};

struct StreamSpec {
    double sample_rate_hz = 48000.0;
    uint32_t max_block_frames = kMaxBlockFrames;
    uint32_t num_channels = 1;
    EngineQualityProfile profile = EngineQualityProfile::RealTimeLiveStage;
};

struct AudioBlockView {
    const float* const* inputs = nullptr;
    float* const* outputs = nullptr;
    uint32_t num_channels = 1;
    uint32_t num_frames = 0;
    int64_t timeline_sample_pos = 0; // Host transport position
};

} // namespace aura::core

namespace aura {
using core::AudioBlockView;
using core::EngineQualityProfile;
using core::PhonationState;
using core::StreamSpec;
} // namespace aura
