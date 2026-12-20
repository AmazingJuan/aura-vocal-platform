#include "midi_target.hpp"

#include <algorithm>

namespace aura::host {

void MidiTarget::reset() noexcept {
    count_ = 0;
    bend_cents_ = 0.0;
}

void MidiTarget::release(uint8_t note) noexcept {
    const auto end = held_.begin() + static_cast<std::ptrdiff_t>(count_);
    count_ = static_cast<std::size_t>(std::remove(held_.begin(), end, note) - held_.begin());
}

void MidiTarget::handle(std::span<const uint8_t> message) noexcept {
    if (message.size() < 3) {
        return;
    }
    const unsigned kind = message[0] & 0xF0U;
    const auto first = static_cast<uint8_t>(message[1] & 0x7FU);
    const auto second = static_cast<uint8_t>(message[2] & 0x7FU);
    if (kind == 0x80U || (kind == 0x90U && second == 0)) {
        release(first);
    } else if (kind == 0x90U) {
        release(first);
        if (count_ == held_.size()) { // Forget the oldest key
            std::shift_left(held_.begin(), held_.end(), 1);
            --count_;
        }
        held_[count_++] = first;
    } else if (kind == 0xB0U && (first == 120 || first == 123)) { // All sound off, all notes off
        count_ = 0;
    } else if (kind == 0xE0U) {
        const int value = first | second << 7;
        bend_cents_ = kBendRangeCents * (value - 8192) / 8192.0;
    }
}

std::optional<double> MidiTarget::cents() const noexcept {
    if (count_ == 0) {
        return std::nullopt;
    }
    return 100.0 * (held_[count_ - 1] - 69) + bend_cents_;
}

} // namespace aura::host
