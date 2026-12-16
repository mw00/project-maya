# Project Maya - qwen4moe
#
# Standalone build of the llama.cpp oracle of the qwen4moe tests (q4_oracle.cpp). It is not part of Maya's build.
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
#   cmake -S tools/qwen4/oracle -B build/qwen4-oracle -DLLAMA_SRC=<llama.cpp checkout> -DLLAMA_BUILD=<its build dir>
#   cmake --build build/qwen4-oracle -j 2
#
# LLAMA_BUILD is a CPU build of that checkout with at least the llama target built (tools/qwen4/oracle/build.sh
# makes one). Shared libraries are found in <build>/bin, static ones in <build>/src and <build>/ggml/src.
#
# Clean room (docs/QWEN4MOE_PLAN.md section 4, tools/check_qwen4moe_clean.py R2): the oracle links llama.cpp's own
# libraries only (llama, ggml, ggml-cpu, ggml-base), each found with NO_DEFAULT_PATH under LLAMA_BUILD, and includes
# llama.cpp's headers and the test kit's dump format (tests/qwen4moe/q4o.h). The llama.cpp checkout and its build
# stay outside this repository.

cmake_minimum_required(VERSION 3.16)
project(q4_oracle LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_SRC   "" CACHE PATH "llama.cpp checkout at commit c1ba741d")
set(LLAMA_BUILD "" CACHE PATH "CPU build directory of that checkout")
if(NOT LLAMA_SRC OR NOT EXISTS "${LLAMA_SRC}/include/llama.h")
    message(FATAL_ERROR "set -DLLAMA_SRC=<llama.cpp checkout> (no include/llama.h under '${LLAMA_SRC}')")
endif()
if(NOT LLAMA_BUILD OR NOT EXISTS "${LLAMA_BUILD}")
    message(FATAL_ERROR "set -DLLAMA_BUILD=<llama.cpp build directory> ('${LLAMA_BUILD}' does not exist)")
endif()
get_filename_component(Q4O_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." REALPATH)
foreach(Q4O_DIR IN ITEMS "${LLAMA_SRC}" "${LLAMA_BUILD}")
    get_filename_component(Q4O_REAL "${Q4O_DIR}" REALPATH)
    string(FIND "${Q4O_REAL}/" "${Q4O_REPO}/" Q4O_AT)
    if(Q4O_AT EQUAL 0)
        message(FATAL_ERROR "q4_oracle: ${Q4O_DIR} is inside this repository; the oracle is built against a llama.cpp "
                            "checkout and build outside it")
    endif()
endforeach()

set(Q4O_LIB_DIRS
    "${LLAMA_BUILD}/bin" "${LLAMA_BUILD}/lib" "${LLAMA_BUILD}/src" "${LLAMA_BUILD}/ggml/src"
    "${LLAMA_BUILD}/ggml/src/ggml-cpu"
    "${LLAMA_BUILD}/bin/Release" "${LLAMA_BUILD}/src/Release" "${LLAMA_BUILD}/ggml/src/Release")

# llama.cpp's libraries, in link order (a static ggml needs ggml-cpu before ggml-base)
find_library(Q4O_LLAMA     NAMES llama     PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML      NAMES ggml      PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML_CPU  NAMES ggml-cpu  PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML_BASE NAMES ggml-base PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
foreach(Q4O_VAR Q4O_LLAMA Q4O_GGML Q4O_GGML_BASE)
    if(NOT ${Q4O_VAR})
        message(FATAL_ERROR "q4_oracle: ${Q4O_VAR} not found under ${LLAMA_BUILD}; build the llama target first")
    endif()
endforeach()
set(Q4O_LIBS ${Q4O_LLAMA} ${Q4O_GGML})
if(Q4O_GGML_CPU)
    list(APPEND Q4O_LIBS ${Q4O_GGML_CPU})
else()
    # a GGML_BACKEND_DL build loads the CPU backend at run time
    message(STATUS "q4_oracle: no ggml-cpu library to link (dynamic backend build?)")
endif()
list(APPEND Q4O_LIBS ${Q4O_GGML_BASE})

set(Q4O_STATIC OFF)
foreach(Q4O_LIB ${Q4O_LIBS})
    if(Q4O_LIB MATCHES "\\.a$")
        set(Q4O_STATIC ON)
    endif()
endforeach()

add_executable(q4_oracle q4_oracle.cpp)
target_include_directories(q4_oracle PRIVATE
    "${LLAMA_SRC}/include"
    "${LLAMA_SRC}/ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/qwen4moe")
target_link_libraries(q4_oracle PRIVATE ${Q4O_LIBS})

if(Q4O_STATIC)
    # static ggml needs its own dependencies on the link line
    find_package(Threads REQUIRED)
    find_package(OpenMP COMPONENTS C CXX)
    target_link_libraries(q4_oracle PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if(OpenMP_CXX_FOUND)
        target_link_libraries(q4_oracle PRIVATE OpenMP::OpenMP_CXX)
    endif()
else()
    set(Q4O_RPATH "")
    foreach(Q4O_LIB ${Q4O_LIBS})
        get_filename_component(Q4O_LIB_DIR "${Q4O_LIB}" DIRECTORY)
        list(APPEND Q4O_RPATH "${Q4O_LIB_DIR}")
    endforeach()
    list(REMOVE_DUPLICATES Q4O_RPATH)
    set_target_properties(q4_oracle PROPERTIES BUILD_RPATH "${Q4O_RPATH}")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(q4_oracle PRIVATE -Wall -Wextra)
endif()
