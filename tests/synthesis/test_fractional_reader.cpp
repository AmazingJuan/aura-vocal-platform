#include "aura/core/arena_storage.hpp"
#include "aura/synthesis/fractional_reader.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {

using aura::synthesis::FractionalReader;

struct Rig {
    Rig() {
        aura::core::PreallocatedArena arena(storage.bytes());
        EXPECT_TRUE(reader.prepare(arena));
        EXPECT_GT(arena.bytes_used() + aura::core::kCacheLineBytes, arena.capacity_bytes());
    }
    aura::core::ArenaStorage storage{FractionalReader::required_arena_bytes()};
    FractionalReader reader;
};

TEST(FractionalReader, InterpolatesASineBetweenSamples) {
    const Rig rig;
    constexpr double kStep = 0.2; // 1.5 kHz at 48 kHz
    std::vector<float> history(64);
    for (std::size_t k = 0; k < history.size(); ++k) {
        history[k] = static_cast<float>(std::sin(kStep * static_cast<double>(k)));
    }
    for (double age = 3.0; age < 59.9; age += 0.0371) {
        const auto weights = rig.reader.weights_at(age, history.size());
        ASSERT_TRUE(weights.is_inside);
        ASSERT_NEAR(static_cast<double>(FractionalReader::read(history.data(), weights)),
                    std::sin(kStep * age), 1.5e-4)
            << age;
    }
}

TEST(FractionalReader, ReturnsSamplesThemselvesAtWholePositions) {
    const Rig rig;
    std::vector<float> history(16, 0.0F);
    history[7] = 0.75F;
    EXPECT_EQ(FractionalReader::read(history.data(), rig.reader.weights_at(7.0, 16)), 0.75F);
}

TEST(FractionalReader, ReadsNothingOutsideOfTheHistory) {
    const Rig rig;
    const std::vector<float> history(16, 1.0F);
    for (const double age : {-5.0, 0.0, 2.99, 12.0, 1.0e9, std::nan("")}) {
        EXPECT_EQ(FractionalReader::read(history.data(), rig.reader.weights_at(age, 16)), 0.0F)
            << age;
    }
}

} // namespace
