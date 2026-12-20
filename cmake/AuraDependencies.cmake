# Third-party dependencies, pinned by commit and content hash. Permissive licences only (ADR-004).
include(FetchContent)

if(AURA_BUILD_TESTS)
  # GoogleTest 1.17.0 — BSD-3-Clause, test binaries only
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/52eb8108c5bdec04579160ae17225d66034bd723.tar.gz
    URL_HASH SHA256=745c55415660044610f7fcd3af7a6420d5de16a7dbb9ebfe2e131275676232be
    SYSTEM
  )
  FetchContent_MakeAvailable(googletest)
endif()
