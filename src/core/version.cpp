#include "aura/core/version.hpp"

namespace aura::core {

std::string_view version_string() noexcept AURA_RT_SAFE {
    return "0.1.0-prealpha";
}

uint32_t version_packed() noexcept AURA_RT_SAFE {
    return (kVersionMajor << 16U) | (kVersionMinor << 8U) | kVersionPatch;
}

} // namespace aura::core
