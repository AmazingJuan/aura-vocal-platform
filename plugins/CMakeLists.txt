# Layer 5: JUCE 9 host adapters. Exceptions and RTTI are on here; JUCE needs them.
option(AURA_ENABLE_ASIO "Offer ASIO devices in the Windows standalone application" ${WIN32})
if(AURA_ENABLE_ASIO AND WIN32)
  # GPL-3.0 is excluded by ADR-004, which leaves Steinberg's own licence. It demands a signed
  # agreement before anything built with it is published.
  message(STATUS "ASIO: LicenseRef-Steinberg-ASIO. Sign Steinberg's agreement before publishing.")
endif()

set(AURA_LIVE_FORMATS VST3 Standalone)
set(AURA_ARA_FORMATS VST3)
if(APPLE)
  list(APPEND AURA_LIVE_FORMATS AU)
  list(APPEND AURA_ARA_FORMATS AU)
endif()

set(
  AURA_LIVE_SOURCES
  live/engine_host.cpp
  live/live_editor.cpp
  live/live_parameters.cpp
  live/live_processor.cpp
  live/midi_target.cpp
)
set(AURA_ARA_SOURCES ara/ara_document.cpp ara/ara_processor.cpp ara/render_plan.cpp)
# JUCE compiles its modules into each plugin, so our warnings are set per file.
if(MSVC)
  set(_aura_source_warnings /W4 /WX /wd4324)
else()
  set(
    _aura_source_warnings
    -Wall
    -Wextra
    -Wpedantic
    -Werror
    -Wshadow
    -Wconversion
    -Wsign-conversion
  )
endif()
set_source_files_properties(
  ${AURA_LIVE_SOURCES}
  ${AURA_ARA_SOURCES}
  PROPERTIES COMPILE_OPTIONS "${_aura_source_warnings}"
)

set(
  AURA_JUCE_DEFINITIONS
  JUCE_ASIO=$<AND:$<BOOL:${AURA_ENABLE_ASIO}>,$<PLATFORM_ID:Windows>>
  JUCE_JACK=$<PLATFORM_ID:Linux>
  JUCE_STRICT_REFCOUNTEDPOINTER=1
  JUCE_USE_CURL=0
  JUCE_VST3_CAN_REPLACE_VST2=0
  JUCE_WEB_BROWSER=0
)

juce_add_plugin(
  AuraLive
  PRODUCT_NAME "AURA Live"
  COMPANY_NAME "Project AURA"
  BUNDLE_ID com.projectaura.live
  PLUGIN_MANUFACTURER_CODE Aura
  PLUGIN_CODE Aulv
  DESCRIPTION "Real-time vocal pitch correction"
  FORMATS ${AURA_LIVE_FORMATS}
  NEEDS_MIDI_INPUT TRUE
  VST3_CATEGORIES Fx "Pitch Shift" Vocals
  MICROPHONE_PERMISSION_ENABLED TRUE
  MICROPHONE_PERMISSION_TEXT "AURA Live corrects the pitch of your voice."
  COPY_PLUGIN_AFTER_BUILD FALSE
)
target_sources(AuraLive PRIVATE ${AURA_LIVE_SOURCES})
target_include_directories(AuraLive PUBLIC live)
target_compile_definitions(AuraLive PUBLIC ${AURA_JUCE_DEFINITIONS})
target_link_libraries(
  AuraLive
  PRIVATE juce::juce_audio_utils
  PUBLIC aura_synthesis juce::juce_recommended_config_flags
)
clap_juce_extensions_plugin(
  TARGET AuraLive
  CLAP_ID com.projectaura.live
  CLAP_FEATURES audio-effect pitch-correction mono stereo
)

# Kept apart from AURA Live: hosts switch an ARA plugin to playing clips, which would silence the
# live engine.
juce_add_plugin(
  AuraAra
  PRODUCT_NAME "AURA ARA Skeleton"
  COMPANY_NAME "Project AURA"
  BUNDLE_ID com.projectaura.araskeleton
  PLUGIN_MANUFACTURER_CODE Aura
  PLUGIN_CODE Auar
  DESCRIPTION "ARA2 lifecycle test plugin, does not change the sound"
  FORMATS ${AURA_ARA_FORMATS}
  VST3_CATEGORIES Fx
  IS_ARA_EFFECT TRUE
  ARA_FACTORY_ID "\"com.projectaura.ara.factory.1\""
  ARA_DOCUMENT_ARCHIVE_ID "\"com.projectaura.ara.archive.1\""
  COPY_PLUGIN_AFTER_BUILD FALSE
)
target_sources(AuraAra PRIVATE ${AURA_ARA_SOURCES})
target_compile_definitions(AuraAra PUBLIC ${AURA_JUCE_DEFINITIONS})
target_link_libraries(
  AuraAra
  PRIVATE juce::juce_audio_utils
  PUBLIC aura_core juce::juce_recommended_config_flags
)

# Everything a tester needs in one folder: build/<preset>/dist
set(AURA_DIST_DIR ${CMAKE_BINARY_DIR}/dist)
set(_aura_dist_targets AuraLive_CLAP AuraAra_VST3)
foreach(format IN LISTS AURA_LIVE_FORMATS)
  list(APPEND _aura_dist_targets AuraLive_${format})
endforeach()
set(_aura_dist_files ${CMAKE_CURRENT_SOURCE_DIR}/LEEME.txt ${PROJECT_SOURCE_DIR}/ThirdPartyNotices.txt)
foreach(target IN LISTS _aura_dist_targets)
  list(APPEND _aura_dist_files $<GENEX_EVAL:$<TARGET_PROPERTY:${target},JUCE_PLUGIN_ARTEFACT_FILE>>)
endforeach()
if(AURA_BUILD_CLI)
  list(APPEND _aura_dist_targets aura_cli)
  list(APPEND _aura_dist_files $<TARGET_FILE:aura_cli>)
endif()
set(_aura_juce_modules ${juce_SOURCE_DIR}/modules)
set(_aura_vst3_dir ${_aura_juce_modules}/juce_audio_processors_headless/format_types/VST3_SDK)
set(
  _aura_notices
  JUCE=${juce_SOURCE_DIR}/LICENSE.md
  JUCE-components=${juce_SOURCE_DIR}/JUCE.spdx.json
  VST3=${_aura_vst3_dir}/LICENSE.txt
  HarfBuzz=${_aura_juce_modules}/juce_graphics/fonts/harfbuzz/COPYING
  SheenBidi=${_aura_juce_modules}/juce_graphics/unicode/sheenbidi/LICENSE
  clap-juce-extensions=${clap_juce_extensions_SOURCE_DIR}/LICENSE.md
  CLAP=${clap_SOURCE_DIR}/LICENSE
  clap-helpers=${clap_helpers_SOURCE_DIR}/LICENSE
  ARA=${ara_api_SOURCE_DIR}/LICENSE.txt
  Highway=${highway_SOURCE_DIR}/LICENSE
  PFFFT=${pffft_SOURCE_DIR}/LICENSE.txt
)
add_custom_target(
  aura_dist
  ALL
  COMMAND
    ${CMAKE_COMMAND} "-DFILES=${_aura_dist_files}" "-DDESTINATION=${AURA_DIST_DIR}" -P
    ${CMAKE_CURRENT_SOURCE_DIR}/copy_dist.cmake
  COMMAND
    ${CMAKE_COMMAND} "-DDESTINATION=${AURA_DIST_DIR}/licenses" "-DNOTICES=${_aura_notices}" -P
    ${CMAKE_CURRENT_SOURCE_DIR}/copy_licenses.cmake
  DEPENDS ${_aura_dist_targets}
  VERBATIM
)
