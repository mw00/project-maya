# SPDX-License-Identifier: MIT
# Project Maya - maya-glimmer (Muse Glimmer 1.5 native CUDA + AMD HIP engine)
# Target-scoped CMake only (zero directory-level include_directories/add_compile_options/link_libraries).

option(MAYA_GLIMMER "Build maya-glimmer (the Muse Glimmer engine)" ON)

if(MAYA_GLIMMER)
  if(MAYA_ENABLE_CUDA AND MAYA_ENABLE_HIP)
    message(FATAL_ERROR "maya-glimmer: MAYA_ENABLE_CUDA and MAYA_ENABLE_HIP cannot both be enabled")
  endif()
  if(DEFINED MAYA_BUILD_TESTS)
    set(_gl_build_tests ${MAYA_BUILD_TESTS})
  elseif(MAYA_GLIMMER_ONLY)
    set(_gl_build_tests ON)
  else()
    set(_gl_build_tests OFF)
  endif()
  get_filename_component(_gl_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(_gl_src "${_gl_root}/src/glimmer")

  enable_language(C)
  find_package(Threads REQUIRED)

  set(GLIMMER_VERSION "" CACHE STRING "maya-glimmer version (default: git describe --tags --always --dirty)")
  if(NOT GLIMMER_VERSION)
    find_package(Git QUIET)
    if(GIT_EXECUTABLE)
      execute_process(COMMAND "${GIT_EXECUTABLE}" describe --tags --always --dirty
                      WORKING_DIRECTORY "${_gl_root}" RESULT_VARIABLE _gl_git_rc
                      OUTPUT_VARIABLE _gl_git_desc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(_gl_git_rc EQUAL 0 AND _gl_git_desc)
        set(GLIMMER_VERSION "0.1.0-dev+${_gl_git_desc}")
      endif()
    endif()
    if(NOT GLIMMER_VERSION)
      set(GLIMMER_VERSION "0.1.0-dev")
    endif()
  endif()
  string(REPLACE "\"" "" GLIMMER_VERSION "${GLIMMER_VERSION}")
  string(REPLACE "\\" "" GLIMMER_VERSION "${GLIMMER_VERSION}")

  # 1. Pure-host protocol & CLI library (zero GPU deps; always built for host tests)
  add_library(glimmer_proto STATIC "${_gl_src}/glimmer_protocol.cpp" "${_gl_src}/glimmer_sched.cpp")
  set_target_properties(glimmer_proto PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
  target_include_directories(glimmer_proto PUBLIC "${_gl_src}")
  target_compile_definitions(glimmer_proto PUBLIC GLIMMER_VERSION="${GLIMMER_VERSION}")
  if(MSVC)
    target_compile_options(glimmer_proto PRIVATE /W4 /utf-8)
  else()
    target_compile_options(glimmer_proto PRIVATE -Wall -Wextra -ffp-contract=off)
    if(MAYA_WERROR)
      target_compile_options(glimmer_proto PRIVATE -Werror)
    endif()
  endif()
  target_link_libraries(glimmer_proto PUBLIC Threads::Threads)

  # Host protocol unit test
  if(_gl_build_tests AND EXISTS "${_gl_root}/tests/glimmer/test_glimmer_protocol.cpp")
    add_executable(test_glimmer_protocol "${_gl_root}/tests/glimmer/test_glimmer_protocol.cpp")
    set_target_properties(test_glimmer_protocol PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF)
    target_link_libraries(test_glimmer_protocol PRIVATE glimmer_proto)
    if(MSVC)
      target_compile_options(test_glimmer_protocol PRIVATE /W4 /utf-8)
    else()
      target_compile_options(test_glimmer_protocol PRIVATE -Wall -Wextra)
      if(MAYA_WERROR)
        target_compile_options(test_glimmer_protocol PRIVATE -Werror)
      endif()
    endif()
    enable_testing()
    add_test(NAME test_glimmer_protocol COMMAND test_glimmer_protocol)
  endif()

  # 2. C11 host core + CUDA/HIP GPU kernels -> maya-glimmer executable
  file(GLOB _gl_c_sources CONFIGURE_DEPENDS "${_gl_src}/core/*.c")
  file(GLOB _gl_gpu_sources CONFIGURE_DEPENDS "${_gl_src}/gpu/*.cu")
  set(_gl_sm120a_src "${_gl_src}/gpu/glimmer_fq4_sm120a.cu")
  list(REMOVE_ITEM _gl_gpu_sources "${_gl_sm120a_src}")

  set(_gl_have_gpu OFF)
  set(_gl_backend "")
  set(_gl_gpu_libs "")

  if(MAYA_ENABLE_CUDA AND _gl_gpu_sources)
    set(GLIMMER_CUDA_ARCHITECTURES "" CACHE STRING "CUDA architectures for maya-glimmer (sm_80+, default native)")
    set(_gl_parent_cuda_arch "${CMAKE_CUDA_ARCHITECTURES}")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      if(GLIMMER_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "${GLIMMER_CUDA_ARCHITECTURES}")
      elseif(NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
      else()
        set(CMAKE_CUDA_ARCHITECTURES native)
      endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(_gl_cuda_all 80 86 89 90)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      list(APPEND _gl_cuda_all 100 120)
    endif()

    if(GLIMMER_CUDA_ARCHITECTURES)
      set(_gl_cuda_archs "${GLIMMER_CUDA_ARCHITECTURES}")
    elseif(_gl_parent_cuda_arch)
      set(_gl_cuda_archs "${_gl_parent_cuda_arch}")
    elseif(NOT "$ENV{CUDAARCHS}" STREQUAL "")
      set(_gl_cuda_archs "$ENV{CUDAARCHS}")
    else()
      set(_gl_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    # Expand all/all-major/native and filter out arches < 80 (Muse Glimmer MMA/ldmatrix/cp.async require sm_80+)
    set(_gl_cuda_resolved "")
    if(_gl_cuda_archs STREQUAL "all" OR _gl_cuda_archs STREQUAL "all-major")
      set(_gl_cuda_resolved "${_gl_cuda_all}")
    elseif(_gl_cuda_archs STREQUAL "native")
      foreach(_na IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
        string(REGEX REPLACE "-.*$" "" _num "${_na}")
        if(_num MATCHES "^[0-9]+$" AND _num GREATER_EQUAL 80)
          list(APPEND _gl_cuda_resolved "${_num}")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _gl_cuda_resolved)
      if(NOT _gl_cuda_resolved AND NOT CMAKE_CUDA_ARCHITECTURES_NATIVE)
        set(_gl_cuda_resolved "${_gl_cuda_all}")
      endif()
    else()
      foreach(_a IN LISTS _gl_cuda_archs)
        string(REGEX REPLACE "[^0-9].*$" "" _num "${_a}")
        if(_num MATCHES "^[0-9]+$" AND _num GREATER_EQUAL 80)
          list(APPEND _gl_cuda_resolved "${_a}")
        endif()
      endforeach()
    endif()
    set(_gl_cuda_filtered "${_gl_cuda_resolved}")
    if(NOT _gl_cuda_filtered)
      if(MAYA_GLIMMER_ONLY)
        message(FATAL_ERROR "maya-glimmer requires CUDA sm_80+ (got '${_gl_cuda_archs}')")
      endif()
      message(STATUS "maya-glimmer: skipping CUDA target (requires sm_80+, got '${_gl_cuda_archs}')")
    else()

    add_library(glimmer_gpu STATIC ${_gl_gpu_sources})
    set_target_properties(glimmer_gpu PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF
      CUDA_ARCHITECTURES "${_gl_cuda_filtered}")
    target_include_directories(glimmer_gpu PUBLIC "${_gl_src}" "${_gl_src}/gpu" "${_gl_src}/core")
    target_compile_definitions(glimmer_gpu PUBLIC GLIMMER_WITH_CUDA=1)
    if(WIN32)
      target_link_libraries(glimmer_gpu PUBLIC CUDA::cudart_static)
    else()
      target_link_libraries(glimmer_gpu PUBLIC CUDA::cudart)
    endif()
    target_compile_options(glimmer_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    if(MSVC)
      target_compile_options(glimmer_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    else()
      target_compile_options(glimmer_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-function>)
    endif()

    # Optional Blackwell sm_120a / sm_121a TMA warp-specialized FQ4 kernels (CUDA 12.8+)
    if(EXISTS "${_gl_sm120a_src}" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      set(_gl_sm12x_a "")
      foreach(_a IN LISTS _gl_cuda_filtered)
        string(REGEX REPLACE "-.*$" "" _base "${_a}")
        if(_base STREQUAL "120" OR _base STREQUAL "120a")
          list(APPEND _gl_sm12x_a "120a-real")
        elseif(_base STREQUAL "121" OR _base STREQUAL "121a")
          list(APPEND _gl_sm12x_a "121a-real")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _gl_sm12x_a)
      if(_gl_sm12x_a)
        add_library(glimmer_gpu_sm120a STATIC "${_gl_sm120a_src}")
        set_target_properties(glimmer_gpu_sm120a PROPERTIES
          POSITION_INDEPENDENT_CODE ON
          CUDA_STANDARD 20
          CUDA_STANDARD_REQUIRED ON
          CUDA_EXTENSIONS OFF
          CUDA_ARCHITECTURES "${_gl_sm12x_a}")
        target_include_directories(glimmer_gpu_sm120a PRIVATE "${_gl_src}" "${_gl_src}/gpu" "${_gl_src}/core")
        target_compile_definitions(glimmer_gpu_sm120a PRIVATE GLIMMER_WITH_CUDA=1 GLIMMER_HAVE_SM120A=1)
        target_compile_options(glimmer_gpu_sm120a PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        if(MSVC)
          target_compile_options(glimmer_gpu_sm120a PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
        endif()
        target_compile_definitions(glimmer_gpu PUBLIC GLIMMER_HAVE_SM120A=1)
        if(WIN32)
          target_link_libraries(glimmer_gpu_sm120a PRIVATE CUDA::cudart_static)
        else()
          target_link_libraries(glimmer_gpu_sm120a PRIVATE CUDA::cudart)
        endif()
        list(APPEND _gl_gpu_libs glimmer_gpu_sm120a)
      endif()
    endif()

    list(PREPEND _gl_gpu_libs glimmer_gpu)
    set(_gl_backend "CUDA")
    set(_gl_have_gpu ON)
    endif()

  elseif(MAYA_ENABLE_HIP AND _gl_gpu_sources)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
      if(DEFINED MAYA_HIP_ARCH_LIST AND MAYA_HIP_ARCH_LIST)
        set(_gl_hip_raw "${MAYA_HIP_ARCH_LIST}")
      else()
        set(CMAKE_HIP_ARCHITECTURES "gfx1100;gfx1151" CACHE STRING "HIP architectures for maya-glimmer")
        set(_gl_hip_raw "${CMAKE_HIP_ARCHITECTURES}")
      endif()
    else()
      # Filter CMAKE_HIP_ARCHITECTURES directly so target-feature suffixes (e.g. :xnack-) are preserved.
      set(_gl_hip_raw "${CMAKE_HIP_ARCHITECTURES}")
    endif()
    # Filter to RDNA3/3.5 wave32 WMMA architectures (port.h uses gfx11xx WMMA/sudot4/permlanex16 intrinsics).
    string(REPLACE " " ";" _gl_hip_raw "${_gl_hip_raw}")
    set(_gl_hip_filtered "")
    foreach(_a IN LISTS _gl_hip_raw)
      if(_a STREQUAL "")
        continue()
      endif()
      string(REGEX REPLACE ":.*$" "" _base "${_a}")
      if(_base MATCHES "^gfx11(0[012]|5[01])$")
        list(APPEND _gl_hip_filtered "${_a}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _gl_hip_filtered)
    if(NOT _gl_hip_filtered)
      if(MAYA_GLIMMER_ONLY)
        message(FATAL_ERROR
          "maya-glimmer HIP requires RDNA3/3.5 wave32 WMMA (gfx1100/gfx1101/gfx1102/gfx1150/gfx1151; "
          "got '${_gl_hip_raw}')")
      endif()
      message(STATUS
        "maya-glimmer: skipping HIP target (requires RDNA3/3.5 gfx1100/gfx1101/gfx1102/gfx1150/gfx1151; "
        "got '${_gl_hip_raw}')")
    else()
      set_source_files_properties(${_gl_gpu_sources} PROPERTIES LANGUAGE HIP)
      if(NOT TARGET hip::host)
        enable_language(HIP)
        string(STRIP "${CMAKE_HIP_FLAGS_RELEASE}" _gl_hip_rel)
        if(_gl_hip_rel STREQUAL "")
          set(CMAKE_HIP_FLAGS_RELEASE "-O3 -DNDEBUG")
        endif()
        find_package(hip CONFIG REQUIRED)
      endif()

      # Configure Glimmer HIP directly rather than linking maya_hip_runtime so mixed-arch parent builds
      # (e.g. wave64 + RDNA3) cannot inject MAYA_HIP_WAVE64=1 or -ffp-contract=on into Glimmer kernels.
      set(_gl_hip_compat "${_gl_root}/include/maya/hip_compat")
      add_library(glimmer_gpu STATIC ${_gl_gpu_sources})
      set_target_properties(glimmer_gpu PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        HIP_STANDARD 20
        HIP_STANDARD_REQUIRED ON
        HIP_EXTENSIONS OFF
        HIP_ARCHITECTURES "${_gl_hip_filtered}")
      target_include_directories(glimmer_gpu PUBLIC "${_gl_src}" "${_gl_src}/gpu" "${_gl_src}/core")
      target_include_directories(glimmer_gpu BEFORE PRIVATE "${_gl_hip_compat}" "${_gl_root}/include")
      target_compile_definitions(glimmer_gpu PUBLIC GLIMMER_WITH_HIP=1)
      target_compile_definitions(glimmer_gpu PRIVATE MAYA_USE_HIP=1 MAYA_HAS_WMMA=1)
      target_compile_options(glimmer_gpu PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP>:-include>"
        "$<$<COMPILE_LANGUAGE:HIP>:${_gl_hip_compat}/cuda_runtime.h>"
        $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
        $<$<COMPILE_LANGUAGE:HIP>:-Wall>
        $<$<COMPILE_LANGUAGE:HIP>:-Wextra>
        $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-function>)
      target_link_libraries(glimmer_gpu PUBLIC hip::host)
      list(APPEND _gl_gpu_libs glimmer_gpu)
      set(_gl_backend "HIP")
      set(_gl_have_gpu ON)
    endif()
  endif()

  if(_gl_have_gpu AND _gl_c_sources)
    add_library(glimmer_c STATIC ${_gl_c_sources})
    set_target_properties(glimmer_c PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      C_STANDARD 11
      C_STANDARD_REQUIRED ON
      C_EXTENSIONS OFF)
    target_include_directories(glimmer_c PUBLIC "${_gl_src}" "${_gl_src}/core")
    if(_gl_backend STREQUAL "HIP")
      target_compile_definitions(glimmer_c PRIVATE GLIMMER_WITH_HIP=1 MAYA_USE_HIP=1)
    else()
      target_compile_definitions(glimmer_c PRIVATE GLIMMER_WITH_CUDA=1)
    endif()
    if(MSVC)
      target_compile_options(glimmer_c PRIVATE /W3 /utf-8)
    else()
      target_compile_options(glimmer_c PRIVATE -Wall -Wextra -ffp-contract=off -D_POSIX_C_SOURCE=200809L)
      if(MAYA_WERROR)
        target_compile_options(glimmer_c PRIVATE -Werror)
      endif()
    endif()
    target_link_libraries(glimmer_c PUBLIC ${_gl_gpu_libs} Threads::Threads)
    if(UNIX)
      target_link_libraries(glimmer_c PUBLIC m)
    endif()

    if(EXISTS "${_gl_src}/glimmer_main.cpp" AND EXISTS "${_gl_src}/glimmer_serve.cpp")
      add_executable(maya-glimmer "${_gl_src}/glimmer_main.cpp" "${_gl_src}/glimmer_serve.cpp")
      set_target_properties(maya-glimmer PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
      target_link_libraries(maya-glimmer PRIVATE glimmer_proto glimmer_c ${_gl_gpu_libs} Threads::Threads)
      if(MSVC)
        target_compile_options(maya-glimmer PRIVATE /W4 /utf-8)
      else()
        target_compile_options(maya-glimmer PRIVATE -Wall -Wextra -ffp-contract=off)
        if(MAYA_WERROR)
          target_compile_options(maya-glimmer PRIVATE -Werror)
        endif()
      endif()
    endif()

    if(_gl_build_tests AND EXISTS "${_gl_root}/tests/glimmer/test_glimmer_gpu.cu")
      set(_gl_gpu_test_src "${_gl_root}/tests/glimmer/test_glimmer_gpu.cu")
      if(_gl_backend STREQUAL "HIP")
        set_source_files_properties("${_gl_gpu_test_src}" PROPERTIES LANGUAGE HIP)
      endif()
      add_executable(test_glimmer_gpu "${_gl_gpu_test_src}")
      set_target_properties(test_glimmer_gpu PROPERTIES
        CXX_STANDARD 20
        CUDA_STANDARD 20
        HIP_STANDARD 20)
      if(_gl_backend STREQUAL "CUDA")
        set_target_properties(test_glimmer_gpu PROPERTIES CUDA_ARCHITECTURES "${_gl_cuda_filtered}")
        target_compile_options(test_glimmer_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        if(MSVC)
          target_compile_options(test_glimmer_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
        endif()
      elseif(_gl_backend STREQUAL "HIP")
        set_target_properties(test_glimmer_gpu PROPERTIES HIP_ARCHITECTURES "${_gl_hip_filtered}")
        target_include_directories(test_glimmer_gpu BEFORE PRIVATE "${_gl_hip_compat}" "${_gl_root}/include")
        target_compile_definitions(test_glimmer_gpu PRIVATE MAYA_USE_HIP=1 MAYA_HAS_WMMA=1)
        target_compile_options(test_glimmer_gpu PRIVATE
          "$<$<COMPILE_LANGUAGE:HIP>:-include>"
          "$<$<COMPILE_LANGUAGE:HIP>:${_gl_hip_compat}/cuda_runtime.h>"
          $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>)
      endif()
      target_link_libraries(test_glimmer_gpu PRIVATE ${_gl_gpu_libs} glimmer_c ${_gl_gpu_libs} Threads::Threads)
      enable_testing()
      add_test(NAME test_glimmer_gpu COMMAND test_glimmer_gpu)
    endif()
  endif()
endif()
