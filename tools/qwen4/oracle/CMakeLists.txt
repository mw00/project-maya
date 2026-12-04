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

set(Q4O_LIB_DIRS
    "${LLAMA_BUILD}/bin" "${LLAMA_BUILD}/lib" "${LLAMA_BUILD}/src" "${LLAMA_BUILD}/ggml/src"
    "${LLAMA_BUILD}/ggml/src/ggml-cpu"
    "${LLAMA_BUILD}/bin/Release" "${LLAMA_BUILD}/src/Release" "${LLAMA_BUILD}/ggml/src/Release")

set(Q4O_LIBS "")
set(Q4O_STATIC OFF)
foreach(lib llama ggml ggml-cpu ggml-base)
    string(MAKE_C_IDENTIFIER "Q4O_LIB_${lib}" var)
    find_library(${var} NAMES ${lib} PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
    if(NOT ${var})
        if(lib STREQUAL "ggml-cpu")
            # a GGML_BACKEND_DL build loads the CPU backend at run time
            message(STATUS "q4_oracle: no ggml-cpu library to link (dynamic backend build?)")
            continue()
        endif()
        message(FATAL_ERROR "q4_oracle: lib${lib} not found under ${LLAMA_BUILD}; build the llama target first")
    endif()
    if(${var} MATCHES "\\.a$")
        set(Q4O_STATIC ON)
    endif()
    list(APPEND Q4O_LIBS ${${var}})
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
    foreach(l ${Q4O_LIBS})
        get_filename_component(d "${l}" DIRECTORY)
        list(APPEND Q4O_RPATH "${d}")
    endforeach()
    list(REMOVE_DUPLICATES Q4O_RPATH)
    set_target_properties(q4_oracle PROPERTIES BUILD_RPATH "${Q4O_RPATH}")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(q4_oracle PRIVATE -Wall -Wextra)
endif()
