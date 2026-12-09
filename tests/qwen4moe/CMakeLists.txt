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

# What must not change an answer (tests/qwen4moe/gpu/q4t_same_bits.h): many starts of small models, slow under the
# emulation; exit code 77 says a tiny GGUF model of bench/qwen4moe was missing (the FITQ half ran), which is not a pass
foreach(_t q4_gpu_test_same_bits_w16 q4_gpu_test_same_bits_w32 q4_gpu_test_same_bits_w64
           q4_sycl_test_same_bits_sg16 q4_sycl_test_same_bits_sg32)
  if(TEST ${_t})
    set_tests_properties(${_t} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
  endif()
endforeach()

# The CPU reference against llama.cpp's goldens of the real file (tests/qwen4moe/real_oracle/README.md). It needs the
# 21 GB file: set MAYA_TEST_Q4_REAL to part 1 of it, otherwise the test is reported as skipped (compare.py exits 77).
# Its driver q4_real_forced is built here like the other tests; about 8 minutes on 2 threads (3 prompts).
add_executable(q4_real_forced "${CMAKE_CURRENT_LIST_DIR}/real_oracle/q4_real_forced.cpp")
target_include_directories(q4_real_forced PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
target_link_libraries(q4_real_forced PRIVATE q4_core)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME q4_real_oracle
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/real_oracle/compare.py"
                   --driver "$<TARGET_FILE:q4_real_forced>" --work "${CMAKE_BINARY_DIR}/q4real-compare" --skip-code 77
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(q4_real_oracle PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()

# The quant quality gate's tool (tools/qwen4/golden.py, tools/qwen4/golden.md): its reference and its scores are
# checked against the logits the oracle already holds in tests/qwen4moe/oracle/q4tiny-full (llama.cpp's own rows),
# and the engine's --kld / --kld-save path when the tiny GGUF and maya-qwen4moe are there (that part is skipped with
# a message when bench/qwen4moe/q4tiny-full.gguf is missing). About 2 s.
if(Python3_Interpreter_FOUND)
  add_test(NAME q4_golden
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_golden.py"
                   --engine "$<TARGET_FILE:maya-qwen4moe>"
                   --gguf "${CMAKE_CURRENT_LIST_DIR}/../../bench/qwen4moe/q4tiny-full.gguf"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(q4_golden PROPERTIES TIMEOUT 300)
endif()
