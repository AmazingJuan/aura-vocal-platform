#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace aura::test {

inline constexpr std::array<double, 6> kAllSampleRatesHz{44100.0, 48000.0,  88200.0,
                                                         96000.0, 176400.0, 192000.0};

// Feeds `signal` to consume(block) in random host block sizes: half from the awkward sizes the
// specification names, half uniform in [1, 4096].
template <typename Consume>
void feed_in_random_blocks(std::span<const float> signal, uint32_t seed, Consume&& consume) {
    constexpr std::array<std::size_t, 8> kAwkward{1, 7, 13, 64, 119, 512, 513, 4096};
    std::mt19937 rng(seed);
    while (!signal.empty()) {
        const std::size_t wanted =
            rng() % 2 == 0 ? kAwkward[rng() % kAwkward.size()] : 1 + rng() % 4096;
        const std::size_t count = std::min(wanted, signal.size());
        consume(signal.first(count));
        signal = signal.subspan(count);
    }
}

inline std::vector<float> white_noise(std::size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> signal(count);
    std::ranges::generate(signal, [&] { return dist(rng); });
    return signal;
}

} // namespace aura::test
