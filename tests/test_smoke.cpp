#include "aura/core/version.hpp"
#include <cstdlib>

int main() {
    if (aura::core::version_packed() != 0x000100U) {
        return EXIT_FAILURE;
    }
    if (aura::core::version_string().empty()) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
