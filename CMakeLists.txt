# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(MayaEngine VERSION 2.0.4 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MAYA_ENABLE_CUDA "Build the NVIDIA backend" OFF)
option(MAYA_ENABLE_HIP "Build the AMD ROCm backend" OFF)
option(MAYA_ENABLE_SYCL "Build the Intel SYCL backend" OFF)
option(MAYA_ENABLE_METAL "Build the Apple Metal backend" OFF)
option(MAYA_BUILD_TESTS "Build the engine test runner" OFF)
if(MAYA_BUILD_TESTS)
  enable_testing()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/cmake/maya-core.cmake")
