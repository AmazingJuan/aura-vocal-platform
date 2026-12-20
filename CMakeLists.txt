cmake_minimum_required(VERSION 3.25)

project(
  AURA
  VERSION 0.1.0
  DESCRIPTION "AURA — Next-Generation Real-Time & Analytical Vocal Processing Platform"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Architectural build options
option(AURA_BUILD_TESTS "Build AURA GoogleTest unit & real-time safety suites" ON)
option(AURA_BUILD_BENCHMARKS "Build AURA micro-benchmarks & RTL latency harness" OFF)
option(AURA_BUILD_PYTHON_BINDINGS "Build nanobind Python research bridge" OFF)
option(AURA_BUILD_PLUGINS "Build JUCE 8 VST3/AU/CLAP/ARA2/Standalone wrappers" OFF)
option(AURA_ENABLE_ASAN_UBSAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(AURA_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(AURA_ENABLE_RTSAN "Enable Clang Real-Time Sanitizer (-fsanitize=realtime)" OFF)

# Strict compiler warning & real-time DSP core flags (-fno-exceptions -fno-rtti)
add_library(aura_compiler_flags INTERFACE)
if(MSVC)
  target_compile_options(aura_compiler_flags INTERFACE /W4 /WX /permissive- /fp:fast /GR- /EHs-c-)
  target_compile_definitions(aura_compiler_flags INTERFACE _HAS_EXCEPTIONS=0 NOMINMAX)
else()
  target_compile_options(
    aura_compiler_flags
    INTERFACE
      -Wall
      -Wextra
      -Wpedantic
      -Werror
      -Wshadow
      -Wconversion
      -Wsign-conversion
      -fno-exceptions
      -fno-rtti
  )
endif()

# Sanitizer instrumentation
if(AURA_ENABLE_ASAN_UBSAN AND NOT MSVC)
  target_compile_options(aura_compiler_flags INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(aura_compiler_flags INTERFACE -fsanitize=address,undefined)
endif()

if(AURA_ENABLE_TSAN AND NOT MSVC)
  target_compile_options(aura_compiler_flags INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(aura_compiler_flags INTERFACE -fsanitize=thread)
endif()

if(AURA_ENABLE_RTSAN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(aura_compiler_flags INTERFACE -fsanitize=realtime -fno-omit-frame-pointer)
  target_link_options(aura_compiler_flags INTERFACE -fsanitize=realtime)
endif()

# Layer 1: aura_core (Zero external dependencies, pure deterministic C++20)
add_library(
  aura_core
  STATIC
  src/core/version.cpp
)
target_include_directories(
  aura_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(aura_core PRIVATE aura_compiler_flags)

# Tests (Tier 1 & Tier 2 verification entry point)
if(AURA_BUILD_TESTS)
  enable_testing()
  add_executable(aura_smoke_test tests/test_smoke.cpp)
  target_link_libraries(aura_smoke_test PRIVATE aura_core)
  if(MSVC)
    target_compile_options(aura_smoke_test PRIVATE /W4 /WX)
  else()
    target_compile_options(aura_smoke_test PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME aura.core.smoke COMMAND aura_smoke_test)
endif()
