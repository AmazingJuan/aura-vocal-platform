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
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # Static layers are linked into plugins and modules

# Architectural build options
option(AURA_BUILD_TESTS "Build AURA GoogleTest unit & real-time safety suites" ON)
option(AURA_BUILD_CLI "Build the headless WAV processor" ON)
option(AURA_BUILD_BENCHMARKS "Build AURA micro-benchmarks & RTL latency harness" OFF)
option(AURA_BUILD_PYTHON_BINDINGS "Build nanobind Python research bridge" OFF)
option(AURA_BUILD_PLUGINS "Build JUCE 9 VST3/AU/CLAP/ARA2/Standalone wrappers" OFF)
option(AURA_ENABLE_ASAN_UBSAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(AURA_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(AURA_ENABLE_RTSAN "Enable Clang Real-Time Sanitizer (-fsanitize=realtime)" OFF)

if(AURA_BUILD_PLUGINS)
  enable_language(C)
  # Testers should not need the Visual C++ redistributable
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

include(cmake/AuraSanitizers.cmake)
include(cmake/AuraDependencies.cmake)
include(cmake/AuraEmbedWeights.cmake)

# Warnings for every first-party target, tests included
add_library(aura_warnings INTERFACE)
if(MSVC)
  # C4324 reports the padding that alignas(64) adds on purpose to prevent false sharing
  target_compile_options(aura_warnings INTERFACE /W4 /WX /permissive- /wd4324)
  target_compile_definitions(aura_warnings INTERFACE NOMINMAX)
else()
  target_compile_options(
    aura_warnings
    INTERFACE
      -Wall
      -Wextra
      -Wpedantic
      -Werror
      -Wshadow
      -Wconversion
      -Wsign-conversion
  )
endif()

# Layers L1-L4: no exceptions, no RTTI. Value-preserving floating point is required: fast-math
# licenses reassociation, which breaks block-size invariance and bit-exact null tests.
add_library(aura_compiler_flags INTERFACE)
target_link_libraries(aura_compiler_flags INTERFACE aura_warnings)
if(MSVC)
  target_compile_options(aura_compiler_flags INTERFACE /fp:precise /GR- /EHs-c-)
  target_compile_definitions(aura_compiler_flags INTERFACE _HAS_EXCEPTIONS=0)
else()
  target_compile_options(aura_compiler_flags INTERFACE -fno-exceptions -fno-rtti)
endif()

# Layer 1: aura_core (pure deterministic C++20; Highway and PFFFT stay private)
add_library(
  aura_core
  STATIC
  src/core/neural_kernels.cpp
  src/core/output_circuit_breaker.cpp
  src/core/preallocated_arena.cpp
  src/core/real_fft.cpp
  src/core/reclamation_worker.cpp
  src/core/sidechain_decimator.cpp
  src/core/simd_kernels.cpp
  src/core/sub_block_framer.cpp
  src/core/version.cpp
)
target_include_directories(
  aura_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
find_package(Threads REQUIRED)
target_link_libraries(aura_core PUBLIC Threads::Threads PRIVATE aura_compiler_flags hwy PFFFT::PFFFT)

# Layer 2: aura_analysis (real-time pitch, epoch and phonation analysis)
add_library(
  aura_analysis
  STATIC
  src/analysis/bleed_mask.cpp
  src/analysis/bleed_network.cpp
  src/analysis/bleed_suppressor.cpp
  src/analysis/burg_ar_model.cpp
  src/analysis/nsdf_pitch_detector.cpp
  src/analysis/phonation_classifier.cpp
  src/analysis/pitch_epoch_tracker.cpp
  src/analysis/pitch_verifier_channel.cpp
  src/analysis/pitch_verifier_network.cpp
  src/analysis/pitch_verifier_spectrum.cpp
  src/analysis/pitch_verifier_worker.cpp
  src/analysis/vibrato_ekf.cpp
  src/analysis/zff_epoch_detector.cpp
)
target_include_directories(aura_analysis PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(aura_analysis PUBLIC aura_core PRIVATE aura_compiler_flags)
aura_embed_weights(aura_analysis)

# Layer 3: aura_synthesis (real-time pitch and formant shifting)
add_library(
  aura_synthesis
  STATIC
  src/synthesis/fractional_reader.cpp
  src/synthesis/glottal_psola.cpp
  src/synthesis/grain_scheduler.cpp
  src/synthesis/low_band_filter.cpp
  src/synthesis/pitch_mark_tracker.cpp
  src/synthesis/retune_law.cpp
  src/synthesis/scale_quantizer.cpp
  src/synthesis/vocal_engine.cpp
  src/synthesis/vocal_tract_model.cpp
)
target_include_directories(aura_synthesis PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(aura_synthesis PUBLIC aura_core aura_analysis PRIVATE aura_compiler_flags)

if(AURA_BUILD_TESTS)
  enable_testing()
endif()
if(AURA_BUILD_TESTS OR AURA_BUILD_PYTHON_BINDINGS)
  add_subdirectory(research)
endif()

if(AURA_BUILD_CLI)
  add_subdirectory(tools)
endif()

# Layer 5: plugins and standalone application
if(AURA_BUILD_PLUGINS)
  include(cmake/AuraPluginDependencies.cmake)
  add_subdirectory(plugins)
endif()

# Tests (Tier 1 & Tier 2 verification entry point)
if(AURA_BUILD_TESTS)
  add_subdirectory(tests)
endif()
