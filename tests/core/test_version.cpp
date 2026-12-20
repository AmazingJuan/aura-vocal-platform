#include "aura/core/version.hpp"

#include <gtest/gtest.h>

TEST(Version, PackedAndStringAgree) {
    EXPECT_EQ(aura::core::version_packed(), 0x000100U);
    EXPECT_TRUE(aura::core::version_string().starts_with("0.1.0"));
}
