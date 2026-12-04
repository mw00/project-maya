# Project Maya - qwen4moe
#
# Standalone build of the qwen4moe engine and its tests, without the rest of Maya:
#   cmake -S tests/qwen4moe -B build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-q4 && ctest --test-dir build-q4 --output-on-failure
# The full Maya build includes cmake/qwen4moe.cmake from the top-level CMakeLists.txt instead.

cmake_minimum_required(VERSION 3.21)
project(qwen4moe_standalone LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(Q4_STANDALONE ON)
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/qwen4moe.cmake")

# test_oracle (the reference against the llama.cpp dumps of tests/qwen4moe/oracle/): about 4 s in Release and 25 s in
# Debug on 2 threads; docs/QWEN4MOE_PLAN.md allows it 60 s
set_tests_properties(q4_test_oracle PROPERTIES TIMEOUT 60)
