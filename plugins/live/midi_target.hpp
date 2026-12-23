#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace aura::host {

// The note that a MIDI keyboard asks for: the latest one still held, with pitch bend.
class MidiTarget {
  public:
    static constexpr double kBendRangeCents = 200.0;

    void reset() noexcept;
    // One complete MIDI 1.0 message.
    void handle(std::span<const uint8_t> message) noexcept;
    // In cents relative to A4; nothing while no key is down.
    [[nodiscard]] std::optional<double> cents() const noexcept;

  private:
    void release(uint8_t note) noexcept;

    std::array<uint8_t, 16> held_{}; // Oldest first
    std::size_t count_ = 0;
    double bend_cents_ = 0.0;
};

} // namespace aura::host
