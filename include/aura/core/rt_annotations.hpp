#pragma once

// Real-time contract marker. Placed after `noexcept`; Clang >= 20 verifies it under
// -fsanitize=realtime, other compilers treat it as documentation.
#if defined(__clang__) && __has_cpp_attribute(clang::nonblocking)
#define AURA_RT_SAFE [[clang::nonblocking]]
#else
#define AURA_RT_SAFE
#endif
