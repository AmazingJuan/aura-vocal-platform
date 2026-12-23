# Headless WAV processor. Pure C++20 on top of layers L1-L3, no JUCE.
add_library(
  aura_cli_lib
  STATIC
  aura_cli/options.cpp
  aura_cli/render.cpp
  aura_cli/wav_file.cpp
)
target_include_directories(aura_cli_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/aura_cli)
target_link_libraries(aura_cli_lib PUBLIC aura_synthesis PRIVATE aura_warnings)

add_executable(aura_cli aura_cli/main.cpp)
target_link_libraries(aura_cli PRIVATE aura_cli_lib aura_warnings)
