# engine/src/flint/CMakeLists.txt - strata-flint: Recursive Flint / Flint v1.1 engine.
#
# Standalone or as a subdirectory of engine/CMakeLists.txt (-DSTRATA_BUILD_FLINT=ON).
# The CPU reference lane and the host-emulation GPU lane are always built; they need no GPU toolkit.
# With STRATA_ENABLE_CUDA the GPU lane compiles as CUDA. Nothing here links ggml or llama.cpp.

cmake_minimum_required(VERSION 3.24)

get_filename_component(_flint_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Single-source-of-truth engine version from engine/CMakeLists.txt (same rule as glimmer/nemochonk).
if(NOT DEFINED FLINT_VERSION OR FLINT_VERSION STREQUAL "")
  set(FLINT_VERSION "0.1.92")
  if(EXISTS "${_flint_engine_root}/CMakeLists.txt")
    file(STRINGS "${_flint_engine_root}/CMakeLists.txt" _flint_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_flint_ver_lines)
      list(GET _flint_ver_lines 0 _flint_ver_line)
      if(_flint_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(FLINT_VERSION "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
endif()

set(_flint_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_flint_standalone ON)
  project(strata-flint LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
endif()

option(STRATA_ENABLE_CUDA "Build the strata-flint CUDA lane (needs the CUDA toolkit)" OFF)
if(STRATA_ENABLE_CUDA)
  # Find the toolkit before enabling the language: with the Visual Studio generator, enabling CUDA
  # before the nvcc path is known can fail inside MSBuild with "The CUDA Toolkit directory '' does
  # not exist" when the CUDA build customizations are installed but the toolkit path is not on the
  # environment. find_package gives us CUDAToolkit_NVCC_EXECUTABLE, which CMake then uses as the
  # compiler.
  find_package(CUDAToolkit REQUIRED)
  if(NOT CMAKE_CUDA_COMPILER AND CUDAToolkit_NVCC_EXECUTABLE)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
  endif()
  # Default to Ampere 8.6 (the RTX 3080 the lane is validated on); set
  # -DCMAKE_CUDA_ARCHITECTURES=... to target other cards.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA architectures for the flint GPU lane" FORCE)
  endif()
  enable_language(CUDA)
endif()

set(FLINT_SOURCES
  flint_main.cpp
  flint_ref.cpp
  flint_gpu_engine.cpp)

add_executable(strata-flint ${FLINT_SOURCES})
target_include_directories(strata-flint PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(strata-flint PRIVATE cxx_std_20)
target_compile_definitions(strata-flint PRIVATE FLINT_VERSION="${FLINT_VERSION}")

if(STRATA_ENABLE_CUDA)
  # The GPU lane launches kernels, so its translation unit is compiled as CUDA.
  set_source_files_properties(flint_gpu_engine.cpp PROPERTIES LANGUAGE CUDA)
  set_target_properties(strata-flint PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(strata-flint PRIVATE FLINT_CUDA)
  target_link_libraries(strata-flint PRIVATE CUDA::cudart)
endif()

if(MSVC)
  # Only for C++ sources: passed to nvcc, the /W4 /permissive- forms can be read as input files
  # ("A single input file is required for a non-link phase when an outputfile is specified").
  target_compile_options(strata-flint PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->")
else()
  target_compile_options(strata-flint PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(STRATA_BUILD_FLINT_TESTS "Build the strata-flint unit tests" OFF)
if(STRATA_BUILD_FLINT_TESTS)
  enable_testing()
  add_executable(flint_unit_tests tests/flint_unit_tests.cpp flint_ref.cpp flint_gpu_engine.cpp)
  target_include_directories(flint_unit_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_features(flint_unit_tests PRIVATE cxx_std_20)
  if(STRATA_ENABLE_CUDA)
    set_source_files_properties(flint_gpu_engine.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(flint_unit_tests PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(flint_unit_tests PRIVATE FLINT_CUDA)
    target_link_libraries(flint_unit_tests PRIVATE CUDA::cudart)
  endif()
  if(MSVC)
    target_compile_options(flint_unit_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->")
  else()
    target_compile_options(flint_unit_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME flint_unit_tests COMMAND flint_unit_tests "${CMAKE_CURRENT_BINARY_DIR}/flint_test_scratch")
endif()

if(_flint_standalone)
  install(TARGETS strata-flint RUNTIME DESTINATION bin)
endif()
