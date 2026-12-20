# Turns the weight files listed in models/manifest.json into C++ arrays, so that the libraries need
# no file access at run time. A file whose hash differs from the manifest stops the build: weights
# without recorded provenance must not ship (ADR-004).
function(aura_embed_weights target)
  set(manifest_path ${CMAKE_CURRENT_SOURCE_DIR}/models/manifest.json)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${manifest_path})
  file(READ ${manifest_path} manifest)
  string(JSON count LENGTH "${manifest}" models)
  math(EXPR last "${count} - 1")
  foreach(index RANGE ${last})
    string(JSON status GET "${manifest}" models ${index} status)
    if(NOT status STREQUAL "trained")
      continue()
    endif()
    string(JSON id GET "${manifest}" models ${index} id)
    string(JSON path GET "${manifest}" models ${index} weights file)
    string(JSON expected_hash GET "${manifest}" models ${index} weights sha256)
    string(JSON dtype GET "${manifest}" models ${index} weights dtype)
    set(path ${CMAKE_CURRENT_SOURCE_DIR}/${path})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${path})
    file(SHA256 ${path} actual_hash)
    if(NOT actual_hash STREQUAL expected_hash)
      message(FATAL_ERROR "${path} does not match the SHA-256 in models/manifest.json")
    endif()

    # Little-endian bytes to integer literals that hold the bit pattern of each number
    file(READ ${path} hex HEX)
    if(dtype STREQUAL "float16")
      set(type uint16_t)
      string(REGEX REPLACE "(..)(..)" "0x\\2\\1," values "${hex}")
      string(REGEX REPLACE "(0x....,0x....,0x....,0x....,0x....,0x....,0x....,0x....,)" "\\1\n"
                           values "${values}")
    elseif(dtype STREQUAL "float32")
      set(type uint32_t)
      string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1," values "${hex}")
      string(REGEX REPLACE "(0x........,0x........,0x........,0x........,)" "\\1\n" values
                           "${values}")
    else()
      message(FATAL_ERROR "${id}: unsupported weight type ${dtype}")
    endif()
    string(REGEX REPLACE "[^A-Za-z0-9]" "" name ${id})
    file(
      CONFIGURE
      OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/weights/${name}.cpp
      CONTENT
        "// Generated from models/manifest.json\n#include \"analysis/detail/embedded_weights.hpp\"\n\nnamespace aura::analysis::detail {\n\nstatic constexpr ${type} kValues[] = {\n@values@};\n\nstd::span<const ${type}> weights_of_${name}() noexcept {\n    return kValues;\n}\n\n} // namespace aura::analysis::detail\n"
      @ONLY
    )
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/weights/${name}.cpp)
  endforeach()
endfunction()
