#pragma once
#include <cstddef>

namespace aura::test {

// Detects heap traffic on the current thread while a guard is alive.
//   Linux:          malloc/calloc/realloc/free and the aligned variants, by symbol interposition
//   ASan / TSan:    the same calls, through the sanitizer allocator hooks
//   macOS, Windows: global operator new / operator delete
//   RTSan:          Abort guards enter a real-time context, so RTSan also reports locks and
//                   syscalls; Count guards see nothing (check trap_counts_allocations())
enum class TrapMode {
    Abort, // Terminate at the offending call, leaving it on the stack for the debugger
    Count  // Tally only, for tests that assert on the number of calls
};

class ScopedRtAllocationTrap {
  public:
    explicit ScopedRtAllocationTrap(TrapMode mode = TrapMode::Abort) noexcept;
    ~ScopedRtAllocationTrap();

    ScopedRtAllocationTrap(const ScopedRtAllocationTrap&) = delete;
    ScopedRtAllocationTrap& operator=(const ScopedRtAllocationTrap&) = delete;

    // Calls on this thread since construction.
    [[nodiscard]] std::size_t allocations() const noexcept;
    [[nodiscard]] std::size_t deallocations() const noexcept;
};

[[nodiscard]] bool trap_counts_allocations() noexcept;

} // namespace aura::test
