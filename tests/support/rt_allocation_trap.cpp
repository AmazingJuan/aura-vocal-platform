#include "support/rt_allocation_trap.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define AURA_TRAP_SANITIZER_HOOKS 1
#elif __has_feature(realtime_sanitizer)
#define AURA_TRAP_RTSAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define AURA_TRAP_SANITIZER_HOOKS 1
#endif

#if !defined(AURA_TRAP_SANITIZER_HOOKS) && !defined(AURA_TRAP_RTSAN)
#if defined(__GLIBC__)
#define AURA_TRAP_GLIBC 1
#else
#define AURA_TRAP_OPERATORS 1
#endif
#endif

namespace {

struct TrapState {
    bool armed = false;
    bool abort_on_hit = false;
    std::size_t allocations = 0;
    std::size_t deallocations = 0;
};
thread_local TrapState t_trap;

#if !defined(AURA_TRAP_RTSAN)
void die(const char* what) noexcept {
    t_trap.armed = false; // Reporting may itself allocate
    std::fputs("RT allocation trap: heap ", stderr);
    std::fputs(what, stderr);
    std::fputs(" inside a real-time scope\n", stderr);
    std::abort();
}

void note_allocation() noexcept {
    if (t_trap.armed) {
        ++t_trap.allocations;
        if (t_trap.abort_on_hit) {
            die("allocation");
        }
    }
}

void note_deallocation(const void* ptr) noexcept {
    if (t_trap.armed && ptr != nullptr) {
        ++t_trap.deallocations;
        if (t_trap.abort_on_hit) {
            die("deallocation");
        }
    }
}
#endif

} // namespace

#if defined(AURA_TRAP_RTSAN)
extern "C" {
void __rtsan_realtime_enter();
void __rtsan_realtime_exit();
}
#elif defined(AURA_TRAP_SANITIZER_HOOKS)
extern "C" int __sanitizer_install_malloc_and_free_hooks(void (*)(const volatile void*, size_t),
                                                         void (*)(const volatile void*));
namespace {
void on_malloc(const volatile void* /*ptr*/, size_t /*bytes*/) {
    note_allocation();
}
void on_free(const volatile void* ptr) {
    note_deallocation(const_cast<const void*>(ptr));
}
const int g_hooks_installed = __sanitizer_install_malloc_and_free_hooks(on_malloc, on_free);
} // namespace
#elif defined(AURA_TRAP_GLIBC)
extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void* __libc_memalign(size_t, size_t);
void __libc_free(void*);

void* malloc(size_t bytes) noexcept {
    note_allocation();
    return __libc_malloc(bytes);
}
void* calloc(size_t count, size_t bytes) noexcept {
    note_allocation();
    return __libc_calloc(count, bytes);
}
void* realloc(void* ptr, size_t bytes) noexcept {
    note_allocation();
    return __libc_realloc(ptr, bytes);
}
void* memalign(size_t alignment, size_t bytes) noexcept {
    note_allocation();
    return __libc_memalign(alignment, bytes);
}
void* aligned_alloc(size_t alignment, size_t bytes) noexcept {
    note_allocation();
    return __libc_memalign(alignment, bytes);
}
int posix_memalign(void** out, size_t alignment, size_t bytes) noexcept {
    note_allocation();
    void* const block = __libc_memalign(alignment, bytes);
    if (block == nullptr) {
        return ENOMEM;
    }
    *out = block;
    return 0;
}
void free(void* ptr) noexcept {
    note_deallocation(ptr);
    __libc_free(ptr);
}
}
#else
namespace {
void* checked_alloc(std::size_t bytes) {
    note_allocation();
    void* const block = std::malloc(bytes == 0 ? 1 : bytes);
    if (block == nullptr) {
        std::abort();
    }
    return block;
}
void* checked_aligned_alloc(std::size_t bytes, std::align_val_t alignment) {
    note_allocation();
#if defined(_WIN32)
    void* const block = _aligned_malloc(bytes == 0 ? 1 : bytes, static_cast<size_t>(alignment));
#else
    void* block = nullptr;
    if (posix_memalign(&block, static_cast<size_t>(alignment), bytes == 0 ? 1 : bytes) != 0) {
        block = nullptr;
    }
#endif
    if (block == nullptr) {
        std::abort();
    }
    return block;
}
void checked_free(void* ptr) noexcept {
    note_deallocation(ptr);
    std::free(ptr);
}
void checked_aligned_free(void* ptr) noexcept {
    note_deallocation(ptr);
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

// The array and nothrow forms forward to these by default on every supported runtime, except for
// the sized and aligned deletes, which are replaced explicitly.
void* operator new(std::size_t bytes) {
    return checked_alloc(bytes);
}
void* operator new[](std::size_t bytes) {
    return checked_alloc(bytes);
}
void* operator new(std::size_t bytes, std::align_val_t a) {
    return checked_aligned_alloc(bytes, a);
}
void* operator new[](std::size_t bytes, std::align_val_t a) {
    return checked_aligned_alloc(bytes, a);
}
void operator delete(void* ptr) noexcept {
    checked_free(ptr);
}
void operator delete[](void* ptr) noexcept {
    checked_free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
    checked_free(ptr);
}
void operator delete[](void* ptr, std::size_t) noexcept {
    checked_free(ptr);
}
void operator delete(void* ptr, std::align_val_t) noexcept {
    checked_aligned_free(ptr);
}
void operator delete[](void* ptr, std::align_val_t) noexcept {
    checked_aligned_free(ptr);
}
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    checked_aligned_free(ptr);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    checked_aligned_free(ptr);
}
#endif

namespace aura::test {

ScopedRtAllocationTrap::ScopedRtAllocationTrap(TrapMode mode) noexcept {
    t_trap = TrapState{true, mode == TrapMode::Abort, 0, 0};
#if defined(AURA_TRAP_RTSAN)
    if (t_trap.abort_on_hit) {
        __rtsan_realtime_enter();
    }
#endif
}

ScopedRtAllocationTrap::~ScopedRtAllocationTrap() {
#if defined(AURA_TRAP_RTSAN)
    if (t_trap.abort_on_hit) {
        __rtsan_realtime_exit();
    }
#endif
    t_trap.armed = false;
}

std::size_t ScopedRtAllocationTrap::allocations() const noexcept {
    return t_trap.allocations;
}
std::size_t ScopedRtAllocationTrap::deallocations() const noexcept {
    return t_trap.deallocations;
}

bool trap_counts_allocations() noexcept {
#if defined(AURA_TRAP_RTSAN)
    return false;
#elif defined(AURA_TRAP_SANITIZER_HOOKS)
    return g_hooks_installed != 0;
#else
    return true;
#endif
}

} // namespace aura::test
