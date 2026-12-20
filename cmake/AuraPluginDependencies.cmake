# Dependencies of layer 5 only, pinned by commit and content hash (ADR-003, ADR-014).
include(FetchContent)

# JUCE is dual-licensed. AURA uses it under the proprietary JUCE 9 End User Licence Agreement,
# Starter tier, and NOT under AGPL-3.0 (ADR-004). https://juce.com/legal/juce-9-licence/
set(AURA_JUCE_LICENSE "LicenseRef-JUCE-9-Starter")
message(STATUS "JUCE 9.0.7 licence: ${AURA_JUCE_LICENSE} (proprietary EULA, not AGPL-3.0)")
FetchContent_Declare(
  juce
  URL https://github.com/juce-framework/JUCE/archive/ae9ad0d7bc5f7a96d11c69b23c1560132aadb99a.tar.gz
  URL_HASH SHA256=3c9aff1431b167a504db8d1723a535eb6a8179058505eaa619f6043a715a3235
)
FetchContent_MakeAvailable(juce)

# Archives of a commit lack its submodules, so each one is fetched into place. A SOURCE_SUBDIR
# without a CMakeLists.txt keeps FetchContent from adding a project before it is complete.
set(_aura_clap_dir ${FETCHCONTENT_BASE_DIR}/clap_juce_extensions)
set(_aura_ara_dir ${FETCHCONTENT_BASE_DIR}/ara_sdk)

# clap-juce-extensions (2026-12-14), CLAP 1.2.10 and clap-helpers — MIT
FetchContent_Declare(
  clap_juce_extensions
  URL https://github.com/free-audio/clap-juce-extensions/archive/cacbc07d54a86f35c2c4430ab37cdb57b6b746da.tar.gz
  URL_HASH SHA256=ab7242138944255c96a0899b12b435cf930f9c9727cb82acf4d56db3eb9812d1
  SOURCE_DIR ${_aura_clap_dir}
  SOURCE_SUBDIR not-yet
)
FetchContent_MakeAvailable(clap_juce_extensions)
FetchContent_Declare(
  clap
  URL https://github.com/free-audio/clap/archive/195b42a004144fab0b3cf95e9c067187d15365b7.tar.gz
  URL_HASH SHA256=30f68830ee462dbe86acf0cdb57743cfb9539c6f1fa0d3e2275aa1b06b179cca
  SOURCE_DIR ${_aura_clap_dir}/clap-libs/clap
  SOURCE_SUBDIR not-yet
)
FetchContent_Declare(
  clap_helpers
  URL https://github.com/free-audio/clap-helpers/archive/a380c978f429103e08afc1d17e9efbf3e3c96ee2.tar.gz
  URL_HASH SHA256=e902dd65e6b3996c656ece9dfb09e57d7cc28b118ba482cbdf61a1dbdf27abbf
  SOURCE_DIR ${_aura_clap_dir}/clap-libs/clap-helpers
  SOURCE_SUBDIR not-yet
)
FetchContent_MakeAvailable(clap clap_helpers)
add_subdirectory(
  ${_aura_clap_dir}
  ${CMAKE_BINARY_DIR}/clap_juce_extensions
  EXCLUDE_FROM_ALL
)

# ARA SDK 2.3.0 — Apache-2.0. The version that JUCE 9 requires.
FetchContent_Declare(
  ara_api
  URL https://github.com/Celemony/ARA_API/archive/65ec5c43b943a48cb5446f448a0492db6af8534b.tar.gz
  URL_HASH SHA256=cb4b2af9899095180186383bb1ca564e303bc51d5791b707c575282f263e796e
  SOURCE_DIR ${_aura_ara_dir}/ARA_API
  SOURCE_SUBDIR not-used
)
FetchContent_Declare(
  ara_library
  URL https://github.com/Celemony/ARA_Library/archive/d18a6a5e489816316be84a9de0eaf7307bc1abe4.tar.gz
  URL_HASH SHA256=691b673d02db79d749b1032125bce1d15200cf76ff180b0541bf1df4830c81cf
  SOURCE_DIR ${_aura_ara_dir}/ARA_Library
  SOURCE_SUBDIR not-used
)
FetchContent_MakeAvailable(ara_api ara_library)
juce_set_ara_sdk_path(${_aura_ara_dir})
