# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(arbol_kd LANGUAGES CXX DESCRIPTION "KD Tree library")
set(CMAKE_CXX_STANDARD 17)

# find_package(Python COMPONENTS Interpreter Development)
set(PYBIND11_FINDPYTHON on)
find_package(pybind11 3.0.0 CONFIG QUIET)
find_package(Eigen3 QUIET)
if (NOT pybind11_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG        v3.0.0
  )
  FetchContent_MakeAvailable(pybind11)
endif()

if (NOT Eigen3_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        3.4.1
  )
  FetchContent_MakeAvailable(eigen)
endif()

function(set_module_output module outdir)
  set_target_properties(${module} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${outdir})

  # windows needs a build type variant
  foreach(config ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${config} config)
    set_target_properties(${module} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY_${config} ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${outdir})
  endforeach()
endfunction()

pybind11_add_module(arbol_kd)
set_module_output(arbol_kd ${PROJECT_NAME})
target_sources(arbol_kd PRIVATE ${PROJECT_SOURCE_DIR}/src/arbol_kd.cc)
target_link_libraries(arbol_kd PRIVATE Eigen3::Eigen)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
  include(FetchContent)
  # Fetch headers to build the optional backend; the runtime is supplied separately.
  FetchContent_Populate(
    tbb_headers
    SOURCE_DIR "${CMAKE_BINARY_DIR}/_deps/tbb_headers-src"
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps/tbb_headers-build"
    GIT_REPOSITORY https://github.com/oneapi-src/oneTBB.git
    GIT_TAG v2021.9.0
  )
  set(TBB_INCLUDE_DIR "${tbb_headers_SOURCE_DIR}/include")

  file(STRINGS "${TBB_INCLUDE_DIR}/oneapi/tbb/version.h" tbb_interface
    REGEX "^#define TBB_INTERFACE_VERSION +[0-9]+")
  string(REGEX REPLACE "^#define TBB_INTERFACE_VERSION +([0-9]+).*" "\\1"
    tbb_interface "${tbb_interface}")
  if (NOT tbb_interface)
    message(FATAL_ERROR "Could not determine the oneTBB interface version")
  endif()
  target_compile_definitions(arbol_kd PRIVATE ARBOL_KD_TBB_INTERFACE=${tbb_interface})

  pybind11_add_module(_tbb_backend src/tbb_backend.cc)
  set_module_output(_tbb_backend ${PROJECT_NAME})
  target_include_directories(_tbb_backend SYSTEM PRIVATE "${TBB_INCLUDE_DIR}")
  # Leave TBB symbols for the runtime loader to resolve after Python loads oneTBB.
  if (APPLE)
    target_link_options(_tbb_backend PRIVATE "LINKER:-undefined,dynamic_lookup")
  endif()
endif()
