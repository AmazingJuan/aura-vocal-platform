# Test-signal tooling. Never linked into a shipping target.
add_library(aura_research STATIC native/lf_pulse.cpp native/lf_vocal_synth.cpp)
target_include_directories(aura_research PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/native)
target_link_libraries(aura_research PRIVATE aura_compiler_flags)

if(AURA_BUILD_PYTHON_BINDINGS)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
  find_package(nanobind CONFIG REQUIRED)

  set(AURA_PYTHON_DIR ${CMAKE_BINARY_DIR}/python)
  nanobind_add_module(
    aura_py
    NB_STATIC
    NB_SUPPRESS_WARNINGS
    native/analysis_bindings.cpp
    native/bindings.cpp
  )
  target_link_libraries(aura_py PRIVATE aura_analysis aura_research aura_warnings)
  set_target_properties(aura_py PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${AURA_PYTHON_DIR})
  nanobind_add_stub(
    aura_py_stub
    MODULE aura_py
    OUTPUT ${AURA_PYTHON_DIR}/aura_py.pyi
    PYTHON_PATH ${AURA_PYTHON_DIR}
    DEPENDS aura_py
  )

  if(AURA_BUILD_TESTS)
    foreach(check IN ITEMS pytest mypy ruff format)
      if(check STREQUAL "pytest")
        set(arguments pytest -q -p no:cacheprovider)
      elseif(check STREQUAL "mypy")
        set(arguments mypy --cache-dir ${CMAKE_BINARY_DIR}/mypy)
      elseif(check STREQUAL "ruff")
        set(arguments ruff check --no-cache .)
      else()
        set(arguments ruff format --no-cache --check .)
      endif()
      add_test(
        NAME aura.research.${check}
        COMMAND ${Python_EXECUTABLE} -m ${arguments}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      )
      set_tests_properties(
        aura.research.${check}
        PROPERTIES
          ENVIRONMENT
            "PYTHONPATH=${AURA_PYTHON_DIR};MYPYPATH=${AURA_PYTHON_DIR};PYTHONDONTWRITEBYTECODE=1"
      )
    endforeach()
  endif()
endif()
