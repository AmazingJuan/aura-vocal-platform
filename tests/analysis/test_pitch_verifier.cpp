#include "aura/analysis/neural_pitch_prior.hpp"
#include "aura/analysis/pitch_epoch_tracker.hpp"
#include "aura/analysis/pitch_verifier_channel.hpp"
#include "aura/analysis/pitch_verifier_worker.hpp"
#include "aura/core/arena_storage.hpp"
#include "lf_vocal_synth.hpp"
#include "support/host_blocks.hpp"
#include "support/rt_allocation_trap.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace {

using aura::analysis::LatencyProfile;
using aura::analysis::NeuralPitchPrior;
using aura::analysis::PitchEpochFrame;
using aura::analysis::PitchEpochTracker;
using aura::analysis::PitchVerifierChannel;
using aura::analysis::PitchVerifierWorker;
using aura::core::ArenaStorage;
using aura::core::PreallocatedArena;

struct ChannelRig {
    ChannelRig() : storage(PitchVerifierChannel::required_arena_bytes()) {
        PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(channel.prepare(arena));
        EXPECT_LT(arena.capacity_bytes() - arena.bytes_used(), aura::core::kCacheLineBytes);
    }
    void push(std::span<const float> samples) {
        for (const float x : samples) {
            channel.push(x);
        }
    }
    ArenaStorage storage;
    PitchVerifierChannel channel;
};

std::vector<float> voice(double f0_hz, double sample_rate_hz = 16000.0, double duration_sec = 0.5) {
    aura::research::LfVocalSpec spec;
    spec.sample_rate_hz = sample_rate_hz;
    spec.duration_sec = duration_sec;
    spec.f0_hz = f0_hz;
    auto vocal = aura::research::synthesize_lf_vocal(spec);
    EXPECT_TRUE(vocal.has_value());
    return vocal.has_value() ? vocal->audio : std::vector<float>{};
}

double cents(double hz, double reference_hz) {
    return 1200.0 * std::log2(hz / reference_hz);
}

TEST(NeuralPitchPriorTest, InfluenceDecaysWithTheSpecifiedTimeConstant) {
    const NeuralPitchPrior prior{
        .reference_sample_pos = 1600, .f0_prior_hz = 220.0F, .voicing_prob = 1.0F};
    const auto weight_at_ms = [&](int64_t ms) { return prior_weight(prior, 1600 + 16 * ms); };
    EXPECT_EQ(weight_at_ms(0), 1.0);
    EXPECT_EQ(weight_at_ms(46), 1.0);
    EXPECT_NEAR(weight_at_ms(46 + 25), std::exp(-1.0), 1.0e-12);
    EXPECT_LT(weight_at_ms(400), 1.0e-5);
}

TEST(NeuralPitchPriorTest, DoubtLowersTheInfluence) {
    EXPECT_EQ(prior_weight(NeuralPitchPrior{}, 0), 0.0);
    const NeuralPitchPrior unsure{.f0_prior_hz = 220.0F,
                                  .voicing_prob = 0.8F,
                                  .octave_up_prob = 0.25F,
                                  .octave_down_prob = 0.25F};
    EXPECT_NEAR(prior_weight(unsure, 0), 0.4, 1.0e-6);
}

TEST(PitchVerifierChannelTest, HearsThePitchOfAVoice) {
    for (const double f0_hz : {82.0, 147.0, 220.0, 440.0, 880.0}) {
        ChannelRig rig;
        const auto audio = voice(f0_hz);
        rig.push(std::span{audio}.first(3200));
        rig.channel.run_pending();
        const NeuralPitchPrior prior = rig.channel.latest();
        EXPECT_NEAR(cents(static_cast<double>(prior.f0_prior_hz), f0_hz), 0.0, 50.0) << f0_hz;
        EXPECT_GT(prior.voicing_prob, 0.8F) << f0_hz;
        EXPECT_LT(prior.octave_up_prob + prior.octave_down_prob, 0.2F) << f0_hz;
        EXPECT_EQ(prior.reference_sample_pos, 3200 - 512);
    }
}

TEST(PitchVerifierChannelTest, SilenceIsNotVoiced) {
    ChannelRig rig;
    rig.push(std::vector<float>(3200));
    rig.channel.run_pending();
    EXPECT_LT(rig.channel.latest().voicing_prob, 0.2F);
}

TEST(PitchVerifierChannelTest, AnswersFromBeforeARestartAreNotReturned) {
    ChannelRig rig;
    const auto audio = voice(220.0);
    rig.push(audio);
    rig.channel.run_pending();
    EXPECT_GT(rig.channel.latest().f0_prior_hz, 0.0F);
    rig.push(audio); // Still queued at the restart
    rig.channel.restart();
    EXPECT_EQ(rig.channel.latest().f0_prior_hz, 0.0F);
    rig.channel.run_pending();
    EXPECT_EQ(rig.channel.latest().f0_prior_hz, 0.0F);
    rig.push(std::span{audio}.first(1600));
    rig.channel.run_pending();
    EXPECT_EQ(rig.channel.latest().reference_sample_pos, 1600 / 128 * 128 - 512);
}

TEST(PitchVerifierChannelTest, AStarvedWorkerCatchesUpAfterDroppedAudio) {
    ChannelRig rig;
    rig.push(voice(220.0, 16000.0, 2.0)); // Far more than the queue holds
    rig.channel.run_pending();
    const auto audio = voice(330.0);
    rig.push(std::span{audio}.first(3200));
    rig.channel.run_pending();
    const NeuralPitchPrior prior = rig.channel.latest();
    EXPECT_NEAR(cents(static_cast<double>(prior.f0_prior_hz), 330.0), 0.0, 50.0);
    EXPECT_EQ(prior.reference_sample_pos, 32000 + 3200 - 512);
}

TEST(PitchVerifierChannelTest, AudioThreadSideNeverAllocates) {
    ChannelRig rig;
    const auto audio = voice(220.0);
    float f0_hz = 0.0F;
    {
        const aura::test::ScopedRtAllocationTrap trap;
        for (const float x : audio) {
            rig.channel.push(x);
        }
        f0_hz = rig.channel.latest().f0_prior_hz;
        rig.channel.restart();
    }
    EXPECT_EQ(f0_hz, 0.0F);
}

struct TrackerRig {
    TrackerRig() {
        storage = ArenaStorage(tracker.required_arena_bytes(spec, LatencyProfile::LiveUniversal));
        PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(tracker.prepare(spec, LatencyProfile::LiveUniversal, arena));
    }
    // Calls after_block() whenever 2 ms of audio have passed.
    template <typename AfterBlock>
    std::vector<double> track(std::span<const float> audio, AfterBlock&& after_block) {
        std::vector<double> f0_hz;
        f0_hz.reserve(audio.size() / 24 + 1);
        tracker.reset();
        for (std::size_t n = 0; n + 96 <= audio.size(); n += 96) {
            tracker.process(audio.subspan(n, 96), [&](const PitchEpochFrame& frame) {
                f0_hz.push_back(frame.pitch.f0_hz);
            });
            after_block();
        }
        return f0_hz;
    }
    aura::core::StreamSpec spec; // 48 kHz
    PitchEpochTracker tracker;
    ArenaStorage storage{0};
};

TEST(PitchVerifierTracking, CleanVoicesAreTrackedAsWithoutIt) {
    for (const double f0_hz : {98.0, 220.0, 523.0}) {
        const auto audio = voice(f0_hz, 48000.0, 1.0);
        TrackerRig rig;
        ChannelRig verifier;
        rig.tracker.connect_verifier(&verifier.channel);
        const auto f0 = rig.track(audio, [&] { verifier.channel.run_pending(); });
        for (std::size_t i = 400; i < f0.size(); ++i) {
            ASSERT_NEAR(cents(f0[i], f0_hz), 0.0, 10.0) << f0_hz << " at hop " << i;
        }
    }
}

TEST(PitchVerifierTracking, AWorkerThatNeverRunsChangesNothing) {
    const auto audio = voice(220.0, 48000.0, 1.0);
    TrackerRig rig;
    const auto alone = rig.track(audio, [] {});
    ChannelRig verifier;
    rig.tracker.connect_verifier(&verifier.channel);
    EXPECT_EQ(rig.track(audio, [] {}), alone);
}

TEST(PitchVerifierWorkerTest, ServesSeveralChannelsWhileAudioRuns) {
    constexpr std::size_t kVoices = 3;
    const std::vector<double> pitches_hz{147.0, 220.0, 440.0};
    std::vector<std::unique_ptr<ChannelRig>> rigs;
    PitchVerifierWorker worker;
    for (std::size_t i = 0; i < kVoices; ++i) {
        rigs.push_back(std::make_unique<ChannelRig>());
        worker.register_channel(rigs[i]->channel);
    }
    std::vector<std::vector<float>> audio;
    for (const double f0_hz : pitches_hz) {
        audio.push_back(voice(f0_hz));
    }
    std::vector<int> has_answer(kVoices, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (std::size_t i = 0; i < kVoices; ++i) {
        ChannelRig& rig = *rigs[i];
        rig.push(std::span{audio[i]}.first(3200));
        while (has_answer[i] == 0 && std::chrono::steady_clock::now() < deadline) {
            const NeuralPitchPrior prior = rig.channel.latest();
            if (prior.reference_sample_pos == 3200 - 512 && prior.f0_prior_hz > 0.0F) {
                EXPECT_NEAR(cents(static_cast<double>(prior.f0_prior_hz), pitches_hz[i]), 0.0,
                            50.0);
                has_answer[i] = 1;
            }
            std::this_thread::yield();
        }
        EXPECT_EQ(has_answer[i], 1) << i;
    }
    for (const auto& rig : rigs) {
        worker.unregister_channel(rig->channel);
    }
    rigs[0]->push(audio[0]);
    const auto before = rigs[0]->channel.latest().reference_sample_pos;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(rigs[0]->channel.latest().reference_sample_pos, before); // No longer served
}

} // namespace
