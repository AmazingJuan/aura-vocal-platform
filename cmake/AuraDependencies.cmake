# Third-party dependencies, pinned by commit and content hash. Permissive licences only (ADR-004).
include(FetchContent)

# Highway 1.4.0 — Apache-2.0 OR BSD-3-Clause. Runtime-dispatched SIMD.
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  highway
  URL https://github.com/google/highway/archive/2607d3b5b0113992fe84d3848859eae13b3b52c1.tar.gz
  URL_HASH SHA256=741d705781e0b3e406beda8f1f994fbae01321237ce8023a1ad90fbaf7940c25
  SYSTEM
)

# PFFFT 1.4.0 — BSD-style (FFTPACK licence). Single precision only.
set(PFFFT_USE_TYPE_DOUBLE OFF CACHE BOOL "" FORCE)
set(PFFFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PFFFT_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(PFFFT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(INSTALL_PFFFT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  pffft
  URL https://github.com/marton78/pffft/archive/c136dfb36314058c8e2fcbca5cd5a113b083ea26.tar.gz
  URL_HASH SHA256=9e47c5fe8ac5f62eba2839475fd344c7b31edc73a3993aa647c3fd7407273437
  SYSTEM
)
FetchContent_MakeAvailable(highway pffft)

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
