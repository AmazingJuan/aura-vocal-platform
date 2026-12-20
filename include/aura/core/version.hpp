#pragma once
#include "aura/core/rt_annotations.hpp"

#include <cstdint>
#include <string_view>

namespace aura::core {

inline constexpr uint32_t kVersionMajor = 0;
inline constexpr uint32_t kVersionMinor = 1;
inline constexpr uint32_t kVersionPatch = 0;

[[nodiscard]] std::string_view version_string() noexcept AURA_RT_SAFE;
[[nodiscard]] uint32_t version_packed() noexcept AURA_RT_SAFE;

} // namespace aura::core
