include(GoogleTest)

add_library(aura_test_support STATIC support/rt_allocation_trap.cpp)
target_include_directories(aura_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
  aura_test_support
  PUBLIC aura_core GTest::gtest
  PRIVATE aura_warnings
)

add_executable(
  aura_core_tests
  core/test_neural_kernels.cpp
  core/test_output_circuit_breaker.cpp
  core/test_preallocated_arena.cpp
  core/test_real_fft.cpp
  core/test_reclamation_worker.cpp
  core/test_scoped_flush_denormals.cpp
  core/test_seq_lock.cpp
  core/test_sidechain_decimator.cpp
  core/test_simd_kernels.cpp
  core/test_spsc_ring_buffer.cpp
  core/test_sub_block_framer.cpp
  core/test_version.cpp
  support/test_rt_allocation_trap.cpp
)
target_link_libraries(aura_core_tests PRIVATE aura_test_support aura_warnings GTest::gtest_main)
gtest_discover_tests(aura_core_tests TEST_PREFIX "aura." DISCOVERY_MODE PRE_TEST)

add_executable(
  aura_analysis_tests
  analysis/test_burg_ar_model.cpp
  analysis/test_bleed_suppressor.cpp
  analysis/test_neural_features.cpp
  analysis/test_nsdf_pitch_detector.cpp
  analysis/test_phonation_classifier.cpp
  analysis/test_pitch_epoch_tracker.cpp
  analysis/test_pitch_verifier.cpp
  analysis/test_vibrato_ekf.cpp
  analysis/test_zff_epoch_detector.cpp
)
target_link_libraries(
  aura_analysis_tests
  PRIVATE aura_analysis aura_research aura_test_support aura_warnings GTest::gtest_main
)
gtest_discover_tests(aura_analysis_tests TEST_PREFIX "aura.analysis." DISCOVERY_MODE PRE_TEST)

add_executable(
  aura_synthesis_tests
  synthesis/test_fractional_reader.cpp
  synthesis/test_glottal_psola.cpp
  synthesis/test_grain_scheduler.cpp
  synthesis/test_low_band_filter.cpp
  synthesis/test_pitch_mark_tracker.cpp
  synthesis/test_retune_law.cpp
  synthesis/test_scale_quantizer.cpp
  synthesis/test_vocal_engine.cpp
  synthesis/test_vocal_tract_model.cpp
)
target_link_libraries(
  aura_synthesis_tests
  PRIVATE aura_synthesis aura_research aura_test_support aura_warnings GTest::gtest_main
)
gtest_discover_tests(aura_synthesis_tests TEST_PREFIX "aura.synthesis." DISCOVERY_MODE PRE_TEST)

add_executable(aura_research_tests research/test_lf_pulse.cpp research/test_lf_vocal_synth.cpp)
target_link_libraries(aura_research_tests PRIVATE aura_research aura_warnings GTest::gtest_main)
gtest_discover_tests(aura_research_tests TEST_PREFIX "aura.research." DISCOVERY_MODE PRE_TEST)

if(AURA_BUILD_CLI)
  add_executable(aura_cli_tests tools/test_aura_cli.cpp)
  target_link_libraries(
    aura_cli_tests
    PRIVATE aura_cli_lib aura_test_support aura_warnings GTest::gtest_main
  )
  gtest_discover_tests(aura_cli_tests TEST_PREFIX "aura.cli." DISCOVERY_MODE PRE_TEST)
endif()

if(AURA_BUILD_PLUGINS)
  add_executable(
    aura_plugin_tests
    plugins/test_live_processor.cpp
    plugins/test_midi_target.cpp
    plugins/test_render_plan.cpp
    ${PROJECT_SOURCE_DIR}/plugins/ara/render_plan.cpp
  )
  target_include_directories(
    aura_plugin_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/plugins/ara $<TARGET_PROPERTY:AuraLive,INCLUDE_DIRECTORIES>
  )
  target_compile_definitions(
    aura_plugin_tests
    PRIVATE $<TARGET_PROPERTY:AuraLive,COMPILE_DEFINITIONS>
  )
  target_link_libraries(
    aura_plugin_tests
    PRIVATE AuraLive aura_test_support aura_warnings GTest::gtest_main
  )
  gtest_discover_tests(aura_plugin_tests TEST_PREFIX "aura.plugins." DISCOVERY_MODE PRE_TEST)
endif()
