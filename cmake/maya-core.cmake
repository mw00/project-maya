# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/mongrelkv.md
# Project Maya - qwen4moe
#
# Build of maya-core, the Qwen4 MoE engine (maya-core). Included by the top-level CMakeLists.txt, or by
# tests/maya-core/CMakeLists.txt for a quick standalone build of the engine and its tests:
#   cmake -S tests/maya-core -B build-q4 -G Ninja && cmake --build build-q4 && ctest --test-dir build-q4
#
# The engine is self-contained: it links no other Maya library and includes no header from outside maya-core
# (tools/ci/check_clean.py checks this file too). GPU backends follow the top-level switches:
#   MAYA_ENABLE_CUDA  NVIDIA (CUDA)        -> q4_gpu built from maya-core/gpu/*.cu
#   MAYA_ENABLE_HIP   AMD (HIP/ROCm)       -> the same sources compiled as HIP (maya-core/gpu/q4_gpu.h maps the names)
#   MAYA_ENABLE_SYCL  Intel (SYCL/oneAPI)  -> q4_sycl built from maya-core/sycl/*.cpp (CMAKE_CXX_COMPILER=icpx)
# GPU options (docs/maya-core/GPU_DESIGN.md 1.5): Q4_CUDA_ARCHITECTURES (default: the local GPU arch(s), or the
# parent build's CMAKE_CUDA_ARCHITECTURES; pass "all" for the release set 60;61;70;75;80;86;89;90, plus 100;120 from
# CUDA 12.8, 75+ from CUDA 13; headless machines with no local GPU fall back to "all"), Q4_CUDA_NVCC_THREADS
# (nvcc --threads when building >1 CUDA arch; default: up to 4), Q4_HIP_ARCHITECTURES (default gfx906;gfx90a;gfx942;
# gfx950 (not on Windows); gfx1030;gfx1031;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201, those the compiler knows),
# Q4_SYCL_TARGETS (default spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10), Q4_EMU_SANITIZE (the emulated kernel tests
# under ASan and UBSan).
# -DCMAKE_CUDA_ARCHITECTURES counts both in a full Maya build (after the top-level CMakeLists.txt resolves it) and
# in engine-only / standalone builds; Q4_CUDA_ARCHITECTURES wins over it. -DCMAKE_HIP_ARCHITECTURES counts when this
# file enables HIP itself (the compile gates); in a full Maya HIP build the q4 HIP defaults apply. Nothing is cached,
# so a build directory re-reads these on reconfigure.
#
# Windows (docs/maya-core/GPU_DESIGN.md 1.4; .github/workflows/qwen4moe-windows-build.yml): the same sources with MSVC
# + nvcc, the AMD HIP SDK for Windows, or icx. CUDA links CUDA::cudart_static there (no cudart DLL beside the exe) and
# the nvcc host pass gets the gate's flags: /W4 /WX /permissive- /utf-8 /Zc:__cplusplus, with nvcc's own headers
# external; the HIP runtime (amdhip64*.dll, amd_comgr*.dll, rocm_kpack*.dll) and the SYCL one (sycl*.dll, ur_loader.dll,
# ur_adapter_level_zero.dll, libmmd.dll, svml_dispmd.dll) are copied beside the importing binary, so a release zip runs
# without the toolkit installed. The CRT defines apply to every Windows compiler, not only MSVC (ROCm's clang and icx
# build the host code of their backend).

option(MAYA_QWEN4MOE "Build maya-core (the Qwen4 MoE engine)" ON)

if(MAYA_QWEN4MOE)
  get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(_q4_src "${_q4_root}/maya-core")

  find_package(Threads REQUIRED)

  # icpx defaults to -fp-model=fast (FTZ for the whole process, contraction, approximate sqrt): an icpx build of the
  # engine keeps IEEE arithmetic on the host, and the SYCL device code gets no contraction (kernel rule R8) and correctly
  # rounded division and sqrt, which DPC++ applies when it builds the device images at the link
  # (tools/qwen4/SYCL_TOOLCHAIN.md; docs/maya-core/GPU_DESIGN.md 5.6)
  set(_q4_fp_host "")
  set(_q4_fp_device "")
  set(_q4_fp_device_link "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    if(MSVC)
      set(_q4_fp_host /fp:precise /Qfma- -Wno-overriding-option)
      set(_q4_fp_device /fp:precise /Qfma- -Wno-overriding-option)
    else()
      set(_q4_fp_host -fno-fast-math -ffp-contract=off)
      set(_q4_fp_device -fno-fast-math -ffp-contract=off)
    endif()
    set(_q4_fp_device_link -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
  endif()
  set(Q4_SYCL_TARGETS "" CACHE STRING
      "SYCL targets of the qwen4moe kernels and their tests (-fsycl-targets); empty = auto")
  set(_q4_sycl_targets_list "${Q4_SYCL_TARGETS}")
  if(NOT _q4_sycl_targets_list)
    if(WIN32)
      set(_q4_sycl_targets_list "spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10")
    elseif(MAYA_ENABLE_SYCL)
      unset(_q4_ocloc CACHE)
      find_program(_q4_ocloc ocloc)
      if(_q4_ocloc)
        set(_q4_sycl_targets_list "spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10")
      else()
        set(_q4_sycl_targets_list "spir64")
        message(STATUS "qwen4moe SYCL: ocloc not found - building spir64 (JIT) without ahead-of-time Arc targets; install intel-ocloc for full Arc prompt speed")
      endif()
    else()
      set(_q4_sycl_targets_list "spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10")
    endif()
  endif()
  string(REPLACE ";" "," _q4_sycl_targets "${_q4_sycl_targets_list}")

  # Linux x86_64 glibc <= 2.38 compatibility pin (Ubuntu 24.04 / Debian 13 runtime floor).
  # Newer glibc build hosts (e.g. Ubuntu 26.04 glibc 2.43) bind sqrtf to sqrtf@@GLIBC_2.43.
  # Wrap sqrtf to forward to sqrtf@GLIBC_2.2.5 with unchanged IEEE-754 math semantics.
  # Non-Linux, non-x86_64, and non-glibc builds remain untouched.
  set(_q4_linux_glibc_compat OFF)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    include(CheckCXXSymbolExists)
    check_cxx_symbol_exists(__GLIBC__ "features.h" _q4_has_glibc)
    if(_q4_has_glibc)
      set(_q4_linux_glibc_compat ON)
      add_library(q4_glibc_compat STATIC "${_q4_src}/src/backend/glibc_compat.cpp")
      set_target_properties(q4_glibc_compat PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES)
      target_compile_options(q4_glibc_compat PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      target_link_options(q4_glibc_compat INTERFACE "LINKER:--wrap=sqrtf")
      target_link_libraries(q4_glibc_compat INTERFACE m)
    endif()
  endif()

  option(Q4_ENABLE_MONGRELKV "Enable opt-in MongrelKV v1/v2 and MHSP hybrid-state hydration" ON)

  # engine core: every .cpp directly in maya-core except the program's entry point
  file(GLOB _q4_core_sources CONFIGURE_DEPENDS "${_q4_src}/*.cpp" "${_q4_src}/src/exec/blocks/*.cpp")
  list(REMOVE_ITEM _q4_core_sources "${_q4_src}/q4_main.cpp")
  if(NOT Q4_ENABLE_MONGRELKV)
    list(REMOVE_ITEM _q4_core_sources "${_q4_src}/q4_mongrelkv.cpp")
  endif()
  add_library(q4_core STATIC ${_q4_core_sources} "${_q4_src}/src/backend/client.cpp")
  if(_q4_linux_glibc_compat)
    target_link_libraries(q4_core PUBLIC q4_glibc_compat)
  endif()
  target_include_directories(q4_core PUBLIC "${_q4_src}")
  if(Q4_ENABLE_MONGRELKV)
    target_compile_definitions(q4_core PUBLIC Q4_ENABLE_MONGRELKV=1)
    if(NOT MSVC)
      set_source_files_properties("${_q4_src}/q4_mongrelkv.cpp" PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Werror")
    endif()
  else()
    target_compile_definitions(q4_core PUBLIC Q4_ENABLE_MONGRELKV=0)
  endif()
  option(Q4_KVARN_K_GE_V "Build all Qwen4 KVarN pairs with key bits >= value bits" OFF)
  option(Q4_KVARN_ALL_PAIRS "Build all 49 ordered Qwen4 KVarN pairs (overrides Q4_KVARN_K_GE_V)" OFF)
  if(Q4_KVARN_ALL_PAIRS)
    target_compile_definitions(q4_core PUBLIC Q4_KVARN_ALL_PAIRS=1)
  elseif(Q4_KVARN_K_GE_V)
    target_compile_definitions(q4_core PUBLIC Q4_KVARN_K_GE_V=1)
  endif()
  # The engine's version (q4_serve.h): INFO's `engine=` and the calibration store's key hold it, so a record measured
  # by another build is not read as this build's. It is the tree's git description (a tag when there is one, else the
  # commit; `-dirty` with uncommitted changes), which a configure recomputes - a fresh clone, and a `git pull` before a
  # build, both configure - and a fixed tag where the tree has no .git (a copy on a build machine). Q4_VERSION
  # overrides it, and it is never a bare number (PROTOCOL 2: a reader may tell a version from a count).
  set(Q4_VERSION "" CACHE STRING "maya-core's version (default: root VERSION file, else git describe --dirty)")
  if(NOT Q4_VERSION)
    if(EXISTS "${_q4_root}/VERSION")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_q4_root}/VERSION")
      file(READ "${_q4_root}/VERSION" _q4_version_file)
      string(STRIP "${_q4_version_file}" _q4_version_file)
      if(_q4_version_file)
        set(Q4_VERSION "${_q4_version_file}")
      endif()
    endif()
    if(NOT Q4_VERSION)
      find_package(Git QUIET)
      if(GIT_EXECUTABLE)
        execute_process(COMMAND "${GIT_EXECUTABLE}" describe --tags --always --dirty
                        WORKING_DIRECTORY "${_q4_src}" RESULT_VARIABLE _q4_git_rc
                        OUTPUT_VARIABLE _q4_git_describe OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_q4_git_rc EQUAL 0 AND _q4_git_describe)
          set(Q4_VERSION "0.1.0-dev+${_q4_git_describe}")
        endif()
      endif()
    endif()
    if(NOT Q4_VERSION)
      set(Q4_VERSION "0.1.0-dev")
    endif()
  endif()
  string(REPLACE "\"" "" Q4_VERSION "${Q4_VERSION}")  # (it is written as a C string literal)
  string(REPLACE "\\" "" Q4_VERSION "${Q4_VERSION}")
  target_compile_definitions(q4_core PUBLIC Q4_VERSION="${Q4_VERSION}")
  target_compile_features(q4_core PUBLIC cxx_std_17)
  # the engine is C++17 whatever standard the including project asks for (a later feature fails here, not on a
  # C++17-only toolchain); the tests below may build as C++20
  set_target_properties(q4_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  target_link_libraries(q4_core PUBLIC Threads::Threads)
  if(Q4_ENABLE_MONGRELKV AND NOT MSVC AND UNIX)
    target_link_libraries(q4_core PUBLIC m)
  endif()
  target_compile_options(q4_core PUBLIC ${_q4_fp_host})
  if(MSVC)
    target_compile_options(q4_core PRIVATE /W4 /permissive- /utf-8 /bigobj)
  endif()
  if(WIN32)
    # also when a compiler that is not MSVC builds the host code on Windows (ROCm's clang for the HIP backend,
    # icx for SYCL): <windows.h> without NOMINMAX defines min and max, and the deprecated CRT calls would warn
    target_compile_definitions(q4_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    # -ffp-contract=off: no fused a*b+c, so the CPU reference rounds like the specification (bit-exact decoders,
    # the same results on x86 and ARM)
    target_compile_options(q4_core PRIVATE -Wall -Wextra -ffp-contract=off)
  endif()

  # --check-file (q4_check.cpp) has tools/qwen4/spec_manifest.json built in, including the model template digest
  set(_q4_gen "${CMAKE_CURRENT_BINARY_DIR}/q4_gen")
  set(_q4_data "// generated by cmake/maya-core.cmake\n#pragma once\n#include <cstddef>\n")
  string(REPEAT "[0-9a-f]" 64 _q4_line)
  set(_q4_manifest_file "${_q4_root}/tools/qwen4/spec_manifest.json")
  file(READ "${_q4_manifest_file}" _q4_hex_manifest HEX)
  # the engine's licence (maya-core/LICENSE, unmodified Apache License 2.0) and root NOTICE: --licence prints both in full
  set(_q4_license_file "${_q4_src}/LICENSE")
  if(NOT EXISTS "${_q4_license_file}")
    message(FATAL_ERROR "maya-core: ${_q4_license_file} is missing: the engine's Apache-2.0 licence (LICENSES.md) ships "
                        "with its sources, and --licence prints it")
  endif()
  set(_q4_notice_file "${_q4_root}/NOTICE")
  if(NOT EXISTS "${_q4_notice_file}")
    message(FATAL_ERROR "maya-core: ${_q4_notice_file} is missing: the root NOTICE file (Apache-2.0) ships "
                        "with its sources, and --licence prints it alongside maya-core/LICENSE")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_q4_manifest_file}"
                                                                  "${_q4_license_file}"
                                                                  "${_q4_notice_file}")
  file(READ "${_q4_license_file}" _q4_hex_license HEX)
  file(READ "${_q4_notice_file}" _q4_hex_notice HEX)
  foreach(_var manifest license notice)
    set(_hex "${_q4_hex_${_var}}")
    set(_sym "q4_check_${_var}")
    if(_var STREQUAL "license")  # (q4_main.cpp's --licence prints q4_licence_data + q4_notice_data as byte arrays; avoids MSVC C2026)
      set(_sym "q4_licence")
    elseif(_var STREQUAL "notice")
      set(_sym "q4_notice")
    endif()
    string(LENGTH "${_hex}" _len)
    math(EXPR _len "${_len} / 2")
    string(REGEX REPLACE "(${_q4_line})" "\\1\n" _hex "${_hex}")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _hex "${_hex}")
    string(APPEND _q4_data "static const unsigned char ${_sym}_data[] = {\n${_hex}0};\n"
                           "static const size_t ${_sym}_size = ${_len};\n")
  endforeach()
  file(WRITE "${_q4_gen}/q4_check_data.h.new" "${_q4_data}")
  configure_file("${_q4_gen}/q4_check_data.h.new" "${_q4_gen}/q4_check_data.h" COPYONLY)
  target_include_directories(q4_core PRIVATE "${_q4_gen}")
  # The CPU kernel lane (maya-core/cpu, docs/maya-core/CPU_LANE.md). q4_cpu.cpp, the dispatcher and the generic
  # kernels, is built everywhere with the flags of q4_core. The AVX2 and AVX-512 kernel files are built on x86-64 only,
  # each with its own instruction-set flags (nothing else is); the dispatcher enters them only on a CPU, and an OS,
  # that runs them (CPUID + XGETBV). VNNI is never a file flag: the kernels that use it carry a target attribute and are
  # registered only when CPUID reports it; Q4_CPU_CC_* tell those files that the compiler can build them.
  option(Q4_CPU_SIMD "Build the AVX2 and AVX-512 kernels of the qwen4moe CPU lane (x86-64)" ON)
  target_sources(q4_core PRIVATE "${_q4_src}/cpu/q4_cpu.cpp")
  set(_q4_cpu_x86_64 OFF)
  if(Q4_CPU_SIMD)
    if(MSVC)
      if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^[xX]64$")
        set(_q4_cpu_x86_64 ON)
      endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
      set(_q4_cpu_x86_64 ON)
    endif()
  endif()
  if(_q4_cpu_x86_64)
    include(CheckCXXCompilerFlag)
    set(_q4_cpu_avx2   "${_q4_src}/cpu/q4_cpu_avx2.cpp")
    set(_q4_cpu_avx512 "${_q4_src}/cpu/q4_cpu_avx512.cpp")
    target_sources(q4_core PRIVATE "${_q4_cpu_avx2}" "${_q4_cpu_avx512}")
    set_property(SOURCE "${_q4_src}/cpu/q4_cpu.cpp" APPEND PROPERTY COMPILE_DEFINITIONS
                 Q4_CPU_HAVE_AVX2=1 Q4_CPU_HAVE_AVX512=1)
    set(_q4_cpu_defs2 "")
    set(_q4_cpu_defs512 "")
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      set(_q4_cpu_flags2 /arch:AVX2)
      set(_q4_cpu_flags512 /arch:AVX512)
      if(MSVC_VERSION GREATER_EQUAL 1930)  # Visual Studio 2022: the VNNI intrinsics without any flag
        list(APPEND _q4_cpu_defs2 Q4_CPU_CC_AVXVNNI=1)
        list(APPEND _q4_cpu_defs512 Q4_CPU_CC_AVX512VNNI=1)
      endif()
    else()
      if(MSVC)  # clang-cl
        set(_q4_cpu_flags2 /arch:AVX2)
        set(_q4_cpu_flags512 /arch:AVX512)
      else()
        set(_q4_cpu_flags2 -mavx2 -mfma -mf16c)
        set(_q4_cpu_flags512 -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl -mavx512dq)
      endif()
      check_cxx_compiler_flag(-mavxvnni Q4_CPU_CC_AVXVNNI)
      check_cxx_compiler_flag(-mavx512vnni Q4_CPU_CC_AVX512VNNI)
      if(Q4_CPU_CC_AVXVNNI)
        list(APPEND _q4_cpu_defs2 Q4_CPU_CC_AVXVNNI=1)
      endif()
      if(Q4_CPU_CC_AVX512VNNI)
        list(APPEND _q4_cpu_defs512 Q4_CPU_CC_AVX512VNNI=1)
      endif()
      if(MINGW)
        # GCC on Windows cannot always align the stack for 32- and 64-byte vectors: make the assembler use unaligned
        # moves (binutils >= 2.38)
        check_cxx_compiler_flag(-Wa,-muse-unaligned-vector-move Q4_CPU_CC_UNALIGNED_MOVES)
        if(Q4_CPU_CC_UNALIGNED_MOVES)
          list(APPEND _q4_cpu_flags2 -Wa,-muse-unaligned-vector-move)
          list(APPEND _q4_cpu_flags512 -Wa,-muse-unaligned-vector-move)
        endif()
      endif()
    endif()
    set_property(SOURCE "${_q4_cpu_avx2}" APPEND PROPERTY COMPILE_OPTIONS ${_q4_cpu_flags2})
    set_property(SOURCE "${_q4_cpu_avx512}" APPEND PROPERTY COMPILE_OPTIONS ${_q4_cpu_flags512})
    if(_q4_cpu_defs2)
      set_property(SOURCE "${_q4_cpu_avx2}" APPEND PROPERTY COMPILE_DEFINITIONS ${_q4_cpu_defs2})
    endif()
    if(_q4_cpu_defs512)
      set_property(SOURCE "${_q4_cpu_avx512}" APPEND PROPERTY COMPILE_DEFINITIONS ${_q4_cpu_defs512})
    endif()
  endif()

  option(MAYA_MONOLITH "Link device backends and model modules into the host" OFF)
  if(MAYA_ENABLE_CUDA AND MAYA_ENABLE_HIP)
    message(FATAL_ERROR "Configure separate CUDA and HIP pack build directories.")
  endif()
  set(_q4_backend_libs "")

  # NVIDIA and AMD: one set of kernel sources, compiled by nvcc or by hipcc.
  # gpu/q4g_p4.cu is Pascal-only (sm_6x) and gpu/q4g_sm120a.cu is Blackwell-only (sm_120a/121a); each is
  # compiled in its own isolated static library so other targets remain unaffected.
  file(GLOB _q4_gpu_sources CONFIGURE_DEPENDS "${_q4_src}/gpu/*.cu")
  list(REMOVE_ITEM _q4_gpu_sources "${_q4_src}/gpu/q4g_p4.cu" "${_q4_src}/gpu/q4g_sm120a.cu")
  if(_q4_gpu_sources AND MAYA_ENABLE_CUDA)
    set(_q4_cuda_parent_loaded "${CMAKE_CUDA_COMPILER_LOADED}")
    set(_q4_cuda_archs_given "")
    if(_q4_cuda_parent_loaded)
      # Full Maya build: top-level CMakeLists.txt already enabled CUDA and resolved CMAKE_CUDA_ARCHITECTURES
      # (from -DCMAKE_CUDA_ARCHITECTURES, CUDAARCHS, or filtered native GPUs). Inherit that choice (#1597).
      set(_q4_cuda_archs_given "${CMAKE_CUDA_ARCHITECTURES}")
    else()
      # Standalone / MAYA_QWEN4MOE_ONLY build: honor an explicit -DCMAKE_CUDA_ARCHITECTURES on the command line
      # (CMake marks command-line values UNINITIALIZED before enable_language turns them into STRING).
      get_property(_q4_cuda_archs_type CACHE CMAKE_CUDA_ARCHITECTURES PROPERTY TYPE)
      if(_q4_cuda_archs_type STREQUAL "UNINITIALIZED")
        set(_q4_cuda_archs_given "${CMAKE_CUDA_ARCHITECTURES}")
      endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(q4_gpu STATIC ${_q4_gpu_sources} "${_q4_src}/gpu/q4g_tp_host_sum.cpp" "${_q4_src}/src/backend/static_host.cpp")
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_CUDA=1)
    # Select the toolkit by build directory. Neither line may import a shared CUDA runtime.
    if(NOT CUDAToolkit_VERSION_MAJOR MATCHES "^(12|13)$" OR
       NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^${CUDAToolkit_VERSION_MAJOR}\\.")
      message(FATAL_ERROR "Select matching CUDA 12 or 13 compiler and toolkit for this pack")
    endif()
    set(_q4_gpu_id cuda${CUDAToolkit_VERSION_MAJOR})
    target_link_libraries(q4_gpu PUBLIC CUDA::cudart_static q4_core)
    set_property(TARGET q4_gpu PROPERTY CUDA_RUNTIME_LIBRARY Static)
    target_compile_options(q4_gpu PRIVATE "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xfatbin=-compress-all>")
    # the kernel rules (docs/maya-core/GPU_DESIGN.md 5.2): no implicit FMA contraction (R8), warnings are errors, and an
    # implicit float -> double promotion in the host compiler's part is one too (R10, as the compile gate has it)
    target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false --Werror=all-warnings>)
    if(MSVC)
      # the Windows host pass (GPU_DESIGN 1.4): the same flags as the compile gate's nvcc line, warnings as errors,
      # nvcc's own headers external (tools/qwen4/ci/build_backend.ps1, kernels step); /wd4211: CUDA 13's generated
      # host stubs redefine an extern kernel as static (nvcc's code, not ours)
      target_compile_options(q4_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus,/external:anglebrackets,/external:W0,/wd4505,/wd4211>)
    else()
      target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wdouble-promotion>)
    endif()
    # Full release architecture set supported by the current CUDA toolkit (used for "all" or headless fallback).
    set(_q4_cuda_all 60 61 70 75 80 86 89 90)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
      list(APPEND _q4_cuda_all 100 120)
    endif()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
      list(REMOVE_ITEM _q4_cuda_all 60 61 70)  # CUDA 13 dropped Volta
    endif()
    # Precedence: Q4_CUDA_ARCHITECTURES > explicit/parent CMAKE_CUDA_ARCHITECTURES > $ENV{CUDAARCHS} > local GPUs.
    set(_q4_cuda_raw "")
    if(Q4_CUDA_ARCHITECTURES)
      set(_q4_cuda_raw "${Q4_CUDA_ARCHITECTURES}")
    elseif(_q4_cuda_archs_given)
      set(_q4_cuda_raw "${_q4_cuda_archs_given}")
    elseif(NOT "$ENV{CUDAARCHS}" STREQUAL "")
      set(_q4_cuda_raw "$ENV{CUDAARCHS}")
    else()
      set(_q4_cuda_raw "native")
    endif()
    set(_q4_cuda_resolved "")
    if(_q4_cuda_raw STREQUAL "all" OR _q4_cuda_raw STREQUAL "all-major")
      set(_q4_cuda_resolved "${_q4_cuda_all}")
    elseif(_q4_cuda_raw STREQUAL "native")
      set(_q4_native_raw "")
      foreach(_q4_na IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
        string(REGEX REPLACE "-.*$" "" _q4_num "${_q4_na}")
        if(_q4_num MATCHES "^[0-9]+$" AND NOT _q4_num LESS 60)
          list(APPEND _q4_native_raw "${_q4_num}")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _q4_native_raw)
      set(_q4_cuda_resolved "${_q4_native_raw}")
      if(NOT _q4_cuda_resolved)
        set(_q4_cuda_resolved "${_q4_cuda_all}")
        message(STATUS "maya-core: no local CUDA GPU detected, building all architectures")
      endif()
    else()
      set(_q4_cuda_resolved "${_q4_cuda_raw}")
    endif()
    if(CUDAToolkit_VERSION_MAJOR EQUAL 13)
      foreach(_arch IN LISTS _q4_cuda_resolved)
        if(_arch MATCHES "^([0-6][0-9]|7[0-4])(-|$)")
          message(FATAL_ERROR "CUDA 13 requires sm_75 or newer. Use the CUDA 12 pack for sm_${_arch}.")
        endif()
      endforeach()
    endif()
    set(Q4_CUDA_ARCHITECTURES "${_q4_cuda_resolved}")
    # When compiling more than one CUDA arch, pass nvcc --threads so architectures compile in parallel (#1597).
    list(LENGTH _q4_cuda_resolved _q4_cuda_n_archs)
    set(_q4_nvcc_threads_opt "")
    if(_q4_cuda_n_archs GREATER 1 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.2)
      set(_q4_user_has_t OFF)
      if("$ENV{CUDAFLAGS}" MATCHES "(^|[ \t])(-t|--threads)([= \t0-9]|$)" OR
         "${CMAKE_CUDA_FLAGS}" MATCHES "(^|[ \t])(-t|--threads)([= \t0-9]|$)")
        set(_q4_user_has_t ON)
      endif()
      if(NOT _q4_user_has_t)
        if(DEFINED Q4_CUDA_NVCC_THREADS AND NOT "${Q4_CUDA_NVCC_THREADS}" STREQUAL "")
          set(_q4_nt "${Q4_CUDA_NVCC_THREADS}")
        elseif(_q4_cuda_n_archs GREATER 4)
          set(_q4_nt 4)
        else()
          set(_q4_nt "${_q4_cuda_n_archs}")
        endif()
        if(NOT "${_q4_nt}" STREQUAL "1")
          set(_q4_nvcc_threads_opt "--threads=${_q4_nt}")
          target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_q4_nvcc_threads_opt}>)
        endif()
      endif()
    endif()
    if(_q4_nvcc_threads_opt)
      message(STATUS "maya-core: CUDA kernels for ${Q4_CUDA_ARCHITECTURES} (nvcc ${_q4_nvcc_threads_opt})")
    else()
      message(STATUS "maya-core: CUDA kernels for ${Q4_CUDA_ARCHITECTURES}")
    endif()
    set_target_properties(q4_gpu PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}")
    # Dedicated Pascal (sm_6x) kernel library: compiled ONLY for 60..69 architectures when present, else C++ no-op stubs.
    set(_q4_cuda_p4_archs "")
    foreach(_q4_a IN LISTS Q4_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "-.*$" "" _q4_an "${_q4_a}")
      if(_q4_an MATCHES "^[0-9]+$" AND NOT _q4_an LESS 60 AND _q4_an LESS 70)
        list(APPEND _q4_cuda_p4_archs "${_q4_a}")
      endif()
    endforeach()
    if(_q4_cuda_p4_archs)
      add_library(q4_gpu_p4 STATIC "${_q4_src}/gpu/q4g_p4.cu")
      target_include_directories(q4_gpu_p4 PUBLIC "${_q4_src}" "${_q4_src}/gpu")
      target_compile_definitions(q4_gpu_p4 PUBLIC Q4_WITH_CUDA=1)
      target_link_libraries(q4_gpu_p4 PUBLIC CUDA::cudart_static q4_core)
      set_property(TARGET q4_gpu_p4 PROPERTY CUDA_RUNTIME_LIBRARY Static)
      target_compile_options(q4_gpu_p4 PRIVATE "$<$<CONFIG:Release>:-Xfatbin=-compress-all>")
      target_compile_options(q4_gpu_p4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false --Werror=all-warnings>)
      if(MSVC)
        target_compile_options(q4_gpu_p4 PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus,/external:anglebrackets,/external:W0,/wd4505,/wd4211>)
      else()
        target_compile_options(q4_gpu_p4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wdouble-promotion>)
      endif()
      set_target_properties(q4_gpu_p4 PROPERTIES CUDA_ARCHITECTURES "${_q4_cuda_p4_archs}")
      message(STATUS "maya-core: Pascal sm_6x dedicated kernels for ${_q4_cuda_p4_archs}")
    else()
      add_library(q4_gpu_p4 STATIC "${_q4_src}/gpu/q4g_p4_stub.cpp")
      target_include_directories(q4_gpu_p4 PUBLIC "${_q4_src}" "${_q4_src}/gpu")
      target_link_libraries(q4_gpu_p4 PUBLIC q4_core)
      if(MSVC)
        target_compile_options(q4_gpu_p4 PRIVATE /W4 /WX /permissive- /utf-8)
      endif()
    endif()
    target_link_libraries(q4_gpu PRIVATE q4_gpu_p4)
    # Isolated arch-accelerated Blackwell (sm_120a / sm_121a) static library for native W4A8 MXFP4 prefill.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8 AND EXISTS "${_q4_src}/gpu/q4g_sm120a.cu")
      set(_q4_sm12x_a "")
      foreach(_q4_a IN LISTS Q4_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "-.*$" "" _q4_base "${_q4_a}")
        if(_q4_base STREQUAL "120" OR _q4_base STREQUAL "120a")
          list(APPEND _q4_sm12x_a "120a-real")
        elseif(_q4_base STREQUAL "121" OR _q4_base STREQUAL "121a")
          list(APPEND _q4_sm12x_a "121a-real")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _q4_sm12x_a)
      if(_q4_sm12x_a)
        add_library(q4_gpu_sm120a STATIC "${_q4_src}/gpu/q4g_sm120a.cu")
        target_include_directories(q4_gpu_sm120a PRIVATE "${_q4_src}" "${_q4_src}/gpu")
        set_target_properties(q4_gpu_sm120a PROPERTIES
          CUDA_ARCHITECTURES "${_q4_sm12x_a}"
          POSITION_INDEPENDENT_CODE ON
          CUDA_RUNTIME_LIBRARY Static)
        target_link_libraries(q4_gpu_sm120a PRIVATE CUDA::cudart_static)
        target_compile_options(q4_gpu_sm120a PRIVATE "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xfatbin=-compress-all>")
        target_compile_options(q4_gpu_sm120a PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false --Werror=all-warnings>)
        if(MSVC)
          target_compile_options(q4_gpu_sm120a PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/external:anglebrackets,/external:W0>)
        else()
          target_compile_options(q4_gpu_sm120a PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wdouble-promotion>)
        endif()
        target_link_libraries(q4_gpu PRIVATE q4_gpu_sm120a)
        target_compile_definitions(q4_gpu PRIVATE Q4_HAS_SM120A=1)
        message(STATUS "maya-core: native Blackwell W4A8 MXFP4 prefill enabled (CUDA_ARCHITECTURES=${_q4_sm12x_a})")
      endif()
    endif()
    list(APPEND _q4_backend_libs q4_gpu)
  elseif(_q4_gpu_sources AND MAYA_ENABLE_HIP)
    set(_q4_hip_archs_given "")
    if(NOT CMAKE_HIP_COMPILER_LOADED)
      # -DCMAKE_HIP_ARCHITECTURES, but only a choice of this configure (see the CUDA branch above: CMake keeps a
      # command-line value UNINITIALIZED). Otherwise use the engine defaults below.
      get_property(_q4_hip_archs_type CACHE CMAKE_HIP_ARCHITECTURES PROPERTY TYPE)
      if(_q4_hip_archs_type STREQUAL "UNINITIALIZED")
        set(_q4_hip_archs_given "${CMAKE_HIP_ARCHITECTURES}")
      endif()
    endif()
    enable_language(HIP)
    find_package(hip REQUIRED)
    if(WIN32)
      set(_q4_gpu_id hip-win)
    elseif(hip_VERSION_MAJOR MATCHES "^[0-9]+$")
      set(_q4_gpu_id hip-rocm${hip_VERSION_MAJOR})
    else()
      message(FATAL_ERROR "Cannot determine the HIP runtime major")
    endif()
    set_source_files_properties(${_q4_gpu_sources} PROPERTIES LANGUAGE HIP)
    add_library(q4_gpu STATIC ${_q4_gpu_sources} "${_q4_src}/gpu/q4g_tp_host_sum.cpp" "${_q4_src}/src/backend/static_host.cpp")
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_HIP=1)
    target_link_libraries(q4_gpu PUBLIC hip::host q4_core)
    if(NOT WIN32)
      set(_q4_hip_rpath_dirs "")
      if(TARGET hip::host)
        get_target_property(_q4_hip_loc hip::host IMPORTED_LOCATION)
        if(NOT _q4_hip_loc)
          get_target_property(_q4_hip_loc hip::host IMPORTED_LOCATION_RELEASE)
        endif()
        if(_q4_hip_loc)
          get_filename_component(_q4_hip_loc_dir "${_q4_hip_loc}" DIRECTORY)
          if(EXISTS "${_q4_hip_loc_dir}")
            list(APPEND _q4_hip_rpath_dirs "${_q4_hip_loc_dir}")
          endif()
        endif()
      endif()
      foreach(_q4_hip_cand "${hip_LIB_INSTALL_DIR}" "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib" "${ROCM_PATH}/lib" "$ENV{ROCM_PATH}/lib")
        if(_q4_hip_cand AND EXISTS "${_q4_hip_cand}")
          list(APPEND _q4_hip_rpath_dirs "${_q4_hip_cand}")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _q4_hip_rpath_dirs)
      foreach(_q4_hip_dir IN LISTS _q4_hip_rpath_dirs)
        target_link_options(q4_gpu INTERFACE "-Wl,-rpath,${_q4_hip_dir}")
      endforeach()
    endif()
    # kernel rules R8 (no contraction) and R10 (no implicit float -> double promotion); on Windows warnings are
    # errors too, as the compile gate has them (docs/maya-core/GPU_DESIGN.md 1.4)
    target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off -Wdouble-promotion>)
    if(WIN32)
      target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wall -Wextra -Werror>)
    endif()
    # Q4_HIP_ARCHITECTURES: the list of docs/maya-core/GPU_DESIGN.md 1.4, plus the wave64 gfx9 targets on Linux only
    # (gfx906, gfx90a, gfx942, and gfx950 once the compiler knows it; the Windows HIP SDK has no gfx9 runtime),
    # filtered by what the compiler accepts (gfx12 needs ROCm 6.3 or newer). -DCMAKE_HIP_ARCHITECTURES counts when
    # this build enables the language itself, as the gates configure. Neither value is cached (see the CUDA branch).
    if(NOT Q4_HIP_ARCHITECTURES)
      if(_q4_hip_archs_given)
        set(Q4_HIP_ARCHITECTURES "${_q4_hip_archs_given}")
      else()
        set(_q4_hip_want gfx1030 gfx1031 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 gfx1200 gfx1201)
        if(NOT WIN32)
          set(_q4_hip_want gfx906 gfx90a gfx942 gfx950 ${_q4_hip_want})
        endif()
        set(_q4_hip_archs "")
        set(_q4_probe "${CMAKE_CURRENT_BINARY_DIR}/q4_hip_arch_probe")
        file(WRITE "${_q4_probe}.c" "int q4_probe;\n")
        foreach(_a ${_q4_hip_want})
          execute_process(COMMAND "${CMAKE_HIP_COMPILER}" --target=amdgcn-amd-amdhsa -mcpu=${_a} -nogpulib -x c -c
                                  "${_q4_probe}.c" -o "${_q4_probe}.o"
                          RESULT_VARIABLE _q4_rc OUTPUT_QUIET ERROR_QUIET)
          if(_q4_rc EQUAL 0)
            list(APPEND _q4_hip_archs ${_a})
          endif()
        endforeach()
        set(Q4_HIP_ARCHITECTURES "${_q4_hip_archs}")
      endif()
    endif()
    message(STATUS "maya-core: HIP kernels for ${Q4_HIP_ARCHITECTURES}")
    set_target_properties(q4_gpu PROPERTIES HIP_ARCHITECTURES "${Q4_HIP_ARCHITECTURES}")
    list(APPEND _q4_backend_libs q4_gpu)
  endif()

  # Intel: SYCL kernels built with icpx -fsycl
  file(GLOB _q4_sycl_sources CONFIGURE_DEPENDS "${_q4_src}/sycl/*.cpp")
  if(_q4_sycl_sources AND MAYA_ENABLE_SYCL)
    set(_q4_sycl_xmx "${_q4_src}/sycl/q4s_xmx.cpp")
    set(_q4_sycl_k2_xmx "${_q4_src}/sycl/q4s_k2_xmx.cpp")
    set(_q4_sycl_fitq_xmx "${_q4_src}/sycl/q4s_fitq_xmx.cpp")
    set(_q4_sycl_xmx_xe1 "${_q4_src}/sycl/q4s_xmx_xe1.cpp")
    set(_q4_sycl_xe2_list "")
    set(_q4_sycl_xe1_list "")
    set(_q4_sycl_generic_list "")
    set(_q4_xe2_defs Q4_SYCL_XMX=1 Q4_SYCL_XMX_EXPLICIT_ARCHS=1)
    set(_q4_xe1_defs Q4_SYCL_XMX_XE1=1 Q4_SYCL_XMX_XE1_EXPLICIT_ARCHS=1)
    # Single canonical SYCL target classification table shared with sycl/q4s_xmx.cpp and sycl/q4s_xmx_xe1.cpp:
    # every target admitted to _q4_sycl_xe2_list or _q4_sycl_xe1_list maps to an explicit Q4_SYCL_XMX_* macro.
    foreach(_t ${_q4_sycl_targets_list})
      if(_t STREQUAL "intel_gpu_bmg_g21" OR _t STREQUAL "intel_gpu_20_1_4")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_BMG_G21=1)
      elseif(_t STREQUAL "intel_gpu_bmg_g31" OR _t STREQUAL "intel_gpu_20_2_0")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_BMG_G31=1)
      elseif(_t STREQUAL "intel_gpu_lnl_m" OR _t STREQUAL "intel_gpu_20_4_4")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_LNL_M=1)
      elseif(_t STREQUAL "intel_gpu_pvc" OR _t STREQUAL "intel_gpu_12_60_7")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_PVC=1)
      elseif(_t STREQUAL "intel_gpu_pvc_vg" OR _t STREQUAL "intel_gpu_12_61_7")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_PVC_VG=1)
      elseif(_t STREQUAL "intel_gpu_ptl_h" OR _t STREQUAL "intel_gpu_30_0_4")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_PTL_H=1)
      elseif(_t STREQUAL "intel_gpu_ptl_u" OR _t STREQUAL "intel_gpu_30_1_1")
        list(APPEND _q4_sycl_xe2_list "${_t}")
        list(APPEND _q4_xe2_defs Q4_SYCL_XMX_PTL_U=1)
      elseif(_t STREQUAL "intel_gpu_acm_g10" OR _t STREQUAL "intel_gpu_dg2_g10" OR _t STREQUAL "intel_gpu_12_55_8")
        list(APPEND _q4_sycl_xe1_list "${_t}")
        list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G10=1)
      elseif(_t STREQUAL "intel_gpu_acm_g11" OR _t STREQUAL "intel_gpu_dg2_g11" OR _t STREQUAL "intel_gpu_12_56_5")
        list(APPEND _q4_sycl_xe1_list "${_t}")
        list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G11=1)
      elseif(_t STREQUAL "intel_gpu_acm_g12" OR _t STREQUAL "intel_gpu_dg2_g12" OR _t STREQUAL "intel_gpu_12_57_0")
        list(APPEND _q4_sycl_xe1_list "${_t}")
        list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G12=1)
      elseif(NOT _t MATCHES "^intel_gpu_")
        list(APPEND _q4_sycl_generic_list "${_t}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _q4_xe2_defs)
    list(REMOVE_DUPLICATES _q4_xe1_defs)
    string(REPLACE ";" "," _q4_sycl_xe2_csv "${_q4_sycl_xe2_list}")
    string(REPLACE ";" "," _q4_sycl_xe1_csv "${_q4_sycl_xe1_list}")
    string(REPLACE ";" "," _q4_sycl_generic_csv "${_q4_sycl_generic_list}")
    set(_q4_sycl_grf_link "")
    foreach(_t ${_q4_sycl_xe2_list})
      list(APPEND _q4_sycl_grf_link "SHELL:-Xsycl-target-backend=${_t} \"-options -ze-intel-enable-auto-large-GRF-mode\"")
    endforeach()
    set(_q4_sycl_xmx_objs "")
    set(_q4_sycl_static ${_q4_sycl_sources})
    if(EXISTS "${_q4_sycl_xmx}" AND _q4_sycl_xe2_csv)
      list(REMOVE_ITEM _q4_sycl_static "${_q4_sycl_xmx}")
      list(APPEND _q4_sycl_xmx_objs "${_q4_sycl_xmx}")
    endif()
    if(EXISTS "${_q4_sycl_k2_xmx}" AND _q4_sycl_xe2_csv)
      list(REMOVE_ITEM _q4_sycl_static "${_q4_sycl_k2_xmx}")
      list(APPEND _q4_sycl_xmx_objs "${_q4_sycl_k2_xmx}")
    endif()
    if(EXISTS "${_q4_sycl_fitq_xmx}" AND _q4_sycl_xe2_csv)
      list(REMOVE_ITEM _q4_sycl_static "${_q4_sycl_fitq_xmx}")
    endif()
    if(EXISTS "${_q4_sycl_xmx_xe1}" AND _q4_sycl_xe1_csv)
      list(REMOVE_ITEM _q4_sycl_static "${_q4_sycl_xmx_xe1}")
      list(APPEND _q4_sycl_xmx_objs "${_q4_sycl_xmx_xe1}")
    endif()
    add_library(q4_sycl STATIC ${_q4_sycl_static} "${_q4_src}/src/backend/static_host.cpp")
    target_include_directories(q4_sycl PUBLIC "${_q4_src}" "${_q4_src}/sycl")
    target_compile_definitions(q4_sycl PUBLIC Q4_WITH_SYCL=1)
    target_compile_definitions(q4_sycl PRIVATE
      "Q4_SYCL_EMITTED_XE2_TARGETS=\"${_q4_sycl_xe2_csv}\""
      "Q4_SYCL_EMITTED_XE1_TARGETS=\"${_q4_sycl_xe1_csv}\""
      "Q4_SYCL_EMITTED_GENERIC_TARGETS=\"${_q4_sycl_generic_csv}\"")
    if(_q4_sycl_xmx_objs)
      # Per-architecture XMX translation units (compiled with a target subset such as intel_gpu_bmg_g21 or
      # intel_gpu_acm_g10) must be linked as direct objects rather than archived into q4_sycl.lib: DPC++ 2026.2's
      # driver passes the last spir64_gen target's clang-offload-deps bitcode to earlier spir64_gen targets'
      # llvm-link --only-needed, which silently drops static-archive members that only belong to an earlier target.
      add_library(q4_sycl_xmx OBJECT ${_q4_sycl_xmx_objs})
      target_include_directories(q4_sycl_xmx PRIVATE "${_q4_src}" "${_q4_src}/sycl")
      target_compile_definitions(q4_sycl_xmx PRIVATE
        Q4_WITH_SYCL=1 Q4_SYCL_HAS_XMX=1
        "Q4_SYCL_EMITTED_XE2_TARGETS=\"${_q4_sycl_xe2_csv}\""
        "Q4_SYCL_EMITTED_XE1_TARGETS=\"${_q4_sycl_xe1_csv}\""
        "Q4_SYCL_EMITTED_GENERIC_TARGETS=\"${_q4_sycl_generic_csv}\"")
      target_compile_options(q4_sycl_xmx PRIVATE -fsycl ${_q4_fp_device} -Wdouble-promotion)
      target_link_libraries(q4_sycl_xmx PRIVATE q4_core)
      target_compile_definitions(q4_sycl PRIVATE Q4_SYCL_HAS_XMX=1)
      target_compile_options(q4_sycl PRIVATE -fsycl ${_q4_fp_device} -fsycl-targets=${_q4_sycl_targets}
                                             -Wdouble-promotion)
      if(EXISTS "${_q4_sycl_xmx}" AND _q4_sycl_xe2_csv)
        set_source_files_properties("${_q4_sycl_xmx}" PROPERTIES
                                    COMPILE_DEFINITIONS "${_q4_xe2_defs}"
                                    COMPILE_OPTIONS "-fsycl-targets=${_q4_sycl_xe2_csv}")
        if(EXISTS "${_q4_sycl_k2_xmx}")
          set_source_files_properties("${_q4_sycl_k2_xmx}" PROPERTIES
                                      COMPILE_DEFINITIONS "${_q4_xe2_defs}"
                                      COMPILE_OPTIONS "-fsycl-targets=${_q4_sycl_xe2_csv}")
        endif()
      endif()
      if(EXISTS "${_q4_sycl_xmx_xe1}" AND _q4_sycl_xe1_csv)
        set_source_files_properties("${_q4_sycl_xmx_xe1}" PROPERTIES
                                    COMPILE_DEFINITIONS "${_q4_xe1_defs}"
                                    COMPILE_OPTIONS "-fsycl-targets=${_q4_sycl_xe1_csv}")
      endif()
      target_sources(q4_sycl INTERFACE $<TARGET_OBJECTS:q4_sycl_xmx>)
      if(EXISTS "${_q4_sycl_fitq_xmx}" AND _q4_sycl_xe2_csv)
        add_library(q4_sycl_fitq_xmx OBJECT "${_q4_sycl_fitq_xmx}")
        target_include_directories(q4_sycl_fitq_xmx PRIVATE "${_q4_src}" "${_q4_src}/sycl")
        target_compile_definitions(q4_sycl_fitq_xmx PRIVATE Q4_WITH_SYCL=1 Q4_SYCL_HAS_XMX=1 ${_q4_xe2_defs})
        target_compile_options(q4_sycl_fitq_xmx PRIVATE -fsycl ${_q4_fp_device} -fsycl-targets=${_q4_sycl_xe2_csv}
                                                        -Wdouble-promotion)
        target_link_libraries(q4_sycl_fitq_xmx PRIVATE q4_core)
        target_sources(q4_sycl INTERFACE $<TARGET_OBJECTS:q4_sycl_fitq_xmx>)
      endif()
    else()
      target_compile_options(q4_sycl PRIVATE -fsycl ${_q4_fp_device} -fsycl-targets=${_q4_sycl_targets}
                                             -Wdouble-promotion)  # kernel rule R10
    endif()
    target_link_options(q4_sycl PUBLIC -fsycl -fsycl-device-code-split=per_kernel
                                       -fsycl-targets=${_q4_sycl_targets} ${_q4_fp_device_link}
                        ${_q4_sycl_grf_link})
    target_link_libraries(q4_sycl PUBLIC q4_core)
    if(UNIX AND NOT APPLE)
      target_link_libraries(q4_sycl PUBLIC ${CMAKE_DL_LIBS})
    endif()
    if(MSVC)  # icx (cl mode) names the SYCL runtime only in objects compiled with -fsycl, but its -fsycl link registers
              # q4_sycl's device images in every program that links q4_sycl, whether the program calls it or not
              # (sycl.lib: the release runtime; a Debug build would need sycld.lib)
      target_link_libraries(q4_sycl PUBLIC optimized sycl)
    endif()
    list(APPEND _q4_backend_libs q4_sycl)
  endif()

  # Apple: the Metal backend (maya-core/metal; docs/maya-core/GPU_DESIGN.md 5.7) with MAYA_ENABLE_METAL on macOS. The
  # library q4_metal: the device context (metal/q4m_ctx.mm, Objective-C++ with ARC), the launchers (metal/q4m_backend.cpp,
  # plain C++) and the kernel library's source, which tools/qwen4/metal_flatten.py makes of metal/q4m_kernels.metal and
  # the shared bodies it includes, embedded as C++ (q4m_kernels_src.cpp); the backend compiles it with the Metal runtime
  # compiler at its start (Metal Shading Language 4.1, so macOS 27 or newer, on an Apple7 GPU or newer: M1 and later),
  # and Metal caches the result. Building needs no Metal toolchain: the runtime compiler is part of macOS.
  file(GLOB _q4_metal_sources CONFIGURE_DEPENDS "${_q4_src}/metal/*.mm" "${_q4_src}/metal/*.cpp")
  if(APPLE AND MAYA_ENABLE_METAL AND _q4_metal_sources)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_ENABLE_SYCL)
      message(FATAL_ERROR "qwen4moe: the Metal backend is its own; enable only one of CUDA, HIP, SYCL and Metal")
    endif()
    enable_language(OBJCXX)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(_q4_metal_flat "${_q4_gen}/q4m_kernels_src.cpp")
    file(GLOB _q4_metal_deps CONFIGURE_DEPENDS "${_q4_src}/metal/*.metal" "${_q4_src}/metal/*.h" "${_q4_src}/gpu/*.h"
                                               "${_q4_src}/*.h")
    add_custom_command(
      OUTPUT "${_q4_metal_flat}"
      COMMAND "${Python3_EXECUTABLE}" "${_q4_root}/tools/qwen4/metal_flatten.py" "${_q4_src}/metal/q4m_kernels.metal"
              -I "${_q4_src}" --root "${_q4_root}" --cpp q4m_kernels_src -o "${_q4_metal_flat}"
      DEPENDS "${_q4_root}/tools/qwen4/metal_flatten.py" ${_q4_metal_deps}
      COMMENT "qwen4moe Metal: the kernel library's source (metal_flatten.py)"
      VERBATIM)
    add_library(q4_metal STATIC ${_q4_metal_sources} "${_q4_metal_flat}")
    target_include_directories(q4_metal PUBLIC "${_q4_src}" "${_q4_src}/metal" PRIVATE "${_q4_src}/gpu")
    target_compile_definitions(q4_metal PUBLIC Q4_WITH_METAL=1)
    set_target_properties(q4_metal PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
                                              OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
    # the launchers read the body headers' host side through the CPU emulation's names (q4m_backend.cpp): its fibers
    # need the X/Open ucontext declarations, which macOS gives with _XOPEN_SOURCE (and the rest of Darwin with
    # _DARWIN_C_SOURCE)
    set_source_files_properties("${_q4_src}/metal/q4m_backend.cpp" PROPERTIES
                                COMPILE_DEFINITIONS "_XOPEN_SOURCE=700;_DARWIN_C_SOURCE"
                                COMPILE_OPTIONS "-Wno-deprecated-declarations")
    target_compile_options(q4_metal PRIVATE -Wall -Wextra -ffp-contract=off
                                            $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(q4_metal PUBLIC q4_core "-framework Metal" "-framework Foundation" "-framework IOKit")
    list(APPEND _q4_backend_libs q4_metal)
  endif()

  if(EXISTS "${_q4_src}/q4_main.cpp")
    add_executable(maya-core "${_q4_src}/q4_main.cpp")
    target_link_libraries(maya-core PRIVATE q4_core)
    # Spec: docs/maya-core/spec/packs.md
    set(Q4_PACK_BUILD_ID "" CACHE STRING "Common release identifier for this exact engine and its packs")
    if(NOT Q4_PACK_BUILD_ID)
      # Archives have no Git metadata. Hash relative names and bytes, independent of
      # the checkout path, compiler, enabled languages and selected devices.
      file(GLOB_RECURSE _pack_inputs CONFIGURE_DEPENDS RELATIVE "${_q4_src}"
        "${_q4_src}/*.cpp" "${_q4_src}/*.h" "${_q4_src}/*.inc" "${_q4_src}/*.cu" "${_q4_src}/*.cuh"
        "${_q4_src}/*.cmake" "${_q4_src}/CMakeLists.txt")
      file(SHA256 "${_q4_root}/cmake/maya-core.cmake" _pack_digest)
      foreach(_input IN LISTS _pack_inputs)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_q4_src}/${_input}")
        file(SHA256 "${_q4_src}/${_input}" _hash)
        string(APPEND _pack_digest "${_input}=${_hash}\n")
      endforeach()
      string(SHA256 Q4_PACK_BUILD_ID "${_pack_digest}")
    elseif(NOT Q4_PACK_BUILD_ID MATCHES "^[a-zA-Z0-9_.+-]+$")
      message(FATAL_ERROR "Invalid Q4_PACK_BUILD_ID")
    endif()

    set(_pack_source "${_q4_src}/src/backend")
    target_sources(q4_core PRIVATE "${_pack_source}/mixed.cpp")
    target_sources(maya-core PRIVATE "${_pack_source}/packs.cpp")
    target_compile_definitions(maya-core PRIVATE Q4_PACK_BUILD="${Q4_PACK_BUILD_ID}")
    target_link_libraries(maya-core PRIVATE ${CMAKE_DL_LIBS})
    set(_q4_hip_importer maya-core)
    set(_q4_sycl_importer maya-core)
    set(_q4_hip_dest "$<TARGET_FILE_DIR:maya-core>")
    set(_q4_sycl_dest "$<TARGET_FILE_DIR:maya-core>")

    function(q4_pack_flags target id)
      target_include_directories(${target} PRIVATE "${_pack_source}")
      target_compile_definitions(${target} PRIVATE Q4_PACK_ID="${id}" Q4_PACK_BUILD="${Q4_PACK_BUILD_ID}")
      set_target_properties(${target} PROPERTIES PREFIX "" CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
      if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
      endif()
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(${target} PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:-z,defs")
        if(TARGET q4_glibc_compat)
          target_link_libraries(${target} PRIVATE q4_glibc_compat)
        endif()
      endif()
    endfunction()

    if(MAYA_MONOLITH)
      target_compile_definitions(maya-core PRIVATE MAYA_MONOLITH)
      target_link_libraries(maya-core PRIVATE ${_q4_backend_libs})
    else()
      foreach(archive IN ITEMS q4_core q4_gpu q4_gpu_p4 q4_sycl q4_sycl_xmx q4_sycl_fitq_xmx)
        if(TARGET ${archive})
          set_property(TARGET ${archive} PROPERTY POSITION_INDEPENDENT_CODE ON)
          if(archive MATCHES "^q4_sycl.*xmx$")
            set_target_properties(${archive} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
          endif()
        endif()
      endforeach()
    endif()

    function(q4_device_pack id archive)
      if(MAYA_MONOLITH)
        target_compile_definitions(maya-core PRIVATE Q4_BUILTIN_${archive}="${id}")
        return()
      endif()
      set(target maya-backend-${id})
      add_library(${target} MODULE "${_pack_source}/entry.cpp")
      q4_pack_flags(${target} "${id}")
      target_link_libraries(${target} PRIVATE ${archive})
      set(output "$<TARGET_FILE_DIR:maya-core>/packs/${id}")
      set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${output}"
        RUNTIME_OUTPUT_DIRECTORY "${output}" BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "$ORIGIN")
      if(NOT WIN32 AND id MATCHES "^hip")
        set(_q4_hip_rpaths "$ORIGIN")
        if(TARGET hip::host)
          get_target_property(_q4_hip_loc hip::host IMPORTED_LOCATION)
          if(NOT _q4_hip_loc)
            get_target_property(_q4_hip_loc hip::host IMPORTED_LOCATION_RELEASE)
          endif()
          if(_q4_hip_loc)
            get_filename_component(_q4_hip_loc_dir "${_q4_hip_loc}" DIRECTORY)
            if(EXISTS "${_q4_hip_loc_dir}")
              list(APPEND _q4_hip_rpaths "${_q4_hip_loc_dir}")
            endif()
          endif()
        endif()
        foreach(_q4_hip_cand
                "${hip_LIB_INSTALL_DIR}"
                "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib"
                "${ROCM_PATH}/lib"
                "$ENV{ROCM_PATH}/lib")
          if(_q4_hip_cand AND EXISTS "${_q4_hip_cand}")
            list(APPEND _q4_hip_rpaths "${_q4_hip_cand}")
          endif()
        endforeach()
        list(REMOVE_DUPLICATES _q4_hip_rpaths)
        set_target_properties(${target} PROPERTIES
          BUILD_RPATH "${_q4_hip_rpaths}"
          INSTALL_RPATH "${_q4_hip_rpaths}")
      endif()
      if(id MATCHES "^cuda")
        set_property(TARGET ${target} PROPERTY CUDA_RUNTIME_LIBRARY Static)
        if(WIN32)
          # Static cudart injects an extra export even when automatic exports are off.
          find_package(Python3 COMPONENTS Interpreter REQUIRED)
          set(filter "${_pack_source}/cuda_exports.py")
          set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${filter}")
          add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${Python3_EXECUTABLE}" "${filter}" "$<TARGET_FILE_DIR:maya-core>" "${id}"
            COMMENT "Check Windows CUDA pack exports before signing" VERBATIM)
        endif()
      endif()
      add_dependencies(maya-core ${target})
    endfunction()

    if(TARGET q4_gpu)
      q4_device_pack("${_q4_gpu_id}" q4_gpu)
      if(NOT MAYA_MONOLITH)
        set(_q4_hip_importer maya-backend-${_q4_gpu_id})
        string(APPEND _q4_hip_dest "/packs/${_q4_gpu_id}")
      endif()
    endif()
    if(TARGET q4_sycl)
      q4_device_pack(sycl q4_sycl)
      if(NOT MAYA_MONOLITH)
        set(_q4_sycl_importer maya-backend-sycl)
        string(APPEND _q4_sycl_dest "/packs/sycl")
      endif()
    endif()
    # q4_main.cpp includes q4_check_data.h: the licence --licence prints, built in (the block above)
    target_include_directories(maya-core PRIVATE "${_q4_gen}")
    set_target_properties(maya-core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
      target_compile_options(maya-core PRIVATE /utf-8)
    endif()
  endif()

  # Windows HIP builds: Windows loads a program's DLLs from its own folder first, then from System32, where AMD's
  # display driver installs a HIP runtime of its own. The runtime the engine was built with (amdhip64*.dll, and the
  # amd_comgr*.dll and rocm_kpack*.dll it loads) goes beside the importing binary (plan 2.5; the tests are built into the
  # same folder), from the HIP SDK's bin folder.
  if(WIN32 AND MAYA_ENABLE_HIP AND NOT MAYA_ENABLE_CUDA AND TARGET q4_gpu AND TARGET maya-core)
    set(Q4_HIP_RUNTIME_DIR "" CACHE PATH "Windows HIP builds: the folder of amdhip64*.dll (empty: the HIP SDK's bin)")
    set(_q4_hip_dirs ${Q4_HIP_RUNTIME_DIR} ${hip_BIN_INSTALL_DIR})
    if(HIP_PATH)
      list(APPEND _q4_hip_dirs "${HIP_PATH}/bin")
    endif()
    if(DEFINED ENV{HIP_PATH})  # the HIP SDK installer sets it; maya.py copies from there too
      set(_q4_hip_env "$ENV{HIP_PATH}")
      string(REPLACE "\\" "/" _q4_hip_env "${_q4_hip_env}")
      list(APPEND _q4_hip_dirs "${_q4_hip_env}/bin")
    endif()
    if(CMAKE_HIP_COMPILER_ROCM_ROOT)
      list(APPEND _q4_hip_dirs "${CMAKE_HIP_COMPILER_ROCM_ROOT}/bin")
    endif()
    set(_q4_hip_dlls "")
    foreach(_q4_dir ${_q4_hip_dirs})
      file(GLOB _q4_hip_rt "${_q4_dir}/amdhip64*.dll")
      if(_q4_hip_rt)
        file(GLOB _q4_hip_dlls "${_q4_dir}/amdhip64*.dll" "${_q4_dir}/amd_comgr*.dll" "${_q4_dir}/rocm_kpack*.dll")
        break()
      endif()
    endforeach()
    if(NOT _q4_hip_dlls)
      string(REPLACE ";" ", " _q4_hip_shown "${_q4_hip_dirs}")
      if(NOT _q4_hip_shown)
        set(_q4_hip_shown "no folder (find_package(hip) set no hip_BIN_INSTALL_DIR)")
      endif()
      message(FATAL_ERROR "maya-core: no HIP runtime (amdhip64*.dll) in ${_q4_hip_shown}. Without it beside the "
              "exe, Windows loads the display driver's runtime instead of the one the engine is built with: set "
              "Q4_HIP_RUNTIME_DIR to the folder that holds it.")
    endif()
    add_custom_command(TARGET ${_q4_hip_importer} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_q4_hip_dlls} "${_q4_hip_dest}"
      COMMENT "maya-core: stage the HIP runtime with its backend"
      VERBATIM)
  endif()

  # Windows SYCL builds: the DPC++ runtime the exe loads (sycl*.dll, the Unified Runtime loader and its proxy loader
  # - a direct import of sycl*.dll - and the Level Zero adapter) and the compiler runtime it needs (libmmd.dll,
  # svml_dispmd.dll) go beside the importing binary, so the zip runs on a PC that has the Arc driver - which brings
  # Level Zero - but not oneAPI installed (GPU_DESIGN 1.4). The compiler's bin also holds the debug and preview
  # runtimes of the same version (sycl9d.dll, sycl9-preview*.dll): they need the debug CRT, so they are not copied.
  if(WIN32 AND MAYA_ENABLE_SYCL AND TARGET q4_sycl AND TARGET maya-core)
    set(Q4_SYCL_RUNTIME_DIR "" CACHE PATH "Windows SYCL builds: the folder of sycl*.dll (empty: the oneAPI compiler's bin)")
    set(_q4_sycl_dirs ${Q4_SYCL_RUNTIME_DIR})
    foreach(_q4_env CMPLR_ROOT ONEAPI_ROOT)
      if(DEFINED ENV{${_q4_env}})
        set(_q4_ev "$ENV{${_q4_env}}")
        string(REPLACE "\\" "/" _q4_ev "${_q4_ev}")
        list(APPEND _q4_sycl_dirs "${_q4_ev}/bin" "${_q4_ev}/compiler/latest/bin")
      endif()
    endforeach()
    set(_q4_sycl_dlls "")
    foreach(_q4_dir ${_q4_sycl_dirs})
      file(GLOB _q4_sycl_rt "${_q4_dir}/sycl*.dll")
      if(_q4_sycl_rt)
        file(GLOB _q4_sycl_dlls "${_q4_dir}/sycl*.dll" "${_q4_dir}/ur_loader.dll"
                                "${_q4_dir}/ur_loader_shared.dll"
                                "${_q4_dir}/ur_win_proxy_loader.dll"
                                "${_q4_dir}/ur_adapter_level_zero.dll" "${_q4_dir}/ur_adapter_level_zero_v2.dll"
                                "${_q4_dir}/ur_adapter_opencl.dll"
                                "${_q4_dir}/umf.dll"
                                "${_q4_dir}/libmmd.dll" "${_q4_dir}/svml_dispmd.dll")
        list(FILTER _q4_sycl_dlls EXCLUDE REGEX "/sycl[0-9]+d\\.dll$|/sycl[0-9]+-preview")
        if(DEFINED ENV{ONEAPI_ROOT})
          set(_q4_oa "$ENV{ONEAPI_ROOT}")
          string(REPLACE "\\" "/" _q4_oa "${_q4_oa}")
          file(GLOB _q4_sycl_extra "${_q4_oa}/tcm/latest/bin/libhwloc-*.dll" "${_q4_oa}/umf/latest/bin/umf.dll")
          list(APPEND _q4_sycl_dlls ${_q4_sycl_extra})
        endif()
        if(DEFINED ENV{CMPLR_ROOT})
          set(_q4_cm "$ENV{CMPLR_ROOT}")
          string(REPLACE "\\" "/" _q4_cm "${_q4_cm}")
          file(GLOB _q4_cm_umf "${_q4_cm}/umf/latest/bin/umf.dll")
          list(APPEND _q4_sycl_dlls ${_q4_cm_umf})
        endif()
        list(REMOVE_DUPLICATES _q4_sycl_dlls)
        break()
      endif()
    endforeach()
    if(_q4_sycl_dlls)
      add_custom_command(TARGET ${_q4_sycl_importer} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_q4_sycl_dlls} "${_q4_sycl_dest}"
        COMMENT "maya-core: stage the SYCL runtime with its backend"
        VERBATIM)
      # icx also uses its math runtime in the CPU host. Keep the host
      # usable before any pack has been installed or loaded.
      if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM" AND NOT MAYA_MONOLITH)
        set(_q4_host_math ${_q4_sycl_dlls})
        list(FILTER _q4_host_math INCLUDE REGEX "/(libmmd|svml_dispmd)\\.dll$")
        if(_q4_host_math)
          add_custom_command(TARGET maya-core POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_q4_host_math} "$<TARGET_FILE_DIR:maya-core>"
            COMMENT "maya-core: stage the Intel CPU math runtime with the host"
            VERBATIM)
        endif()
      endif()
    else()
      string(REPLACE ";" ", " _q4_sycl_shown "${_q4_sycl_dirs}")
      message(WARNING "maya-core: no sycl*.dll in ${_q4_sycl_shown}. Set Q4_SYCL_RUNTIME_DIR to stage the "
              "oneAPI runtime with the SYCL backend.")
    endif()
  endif()

  option(Q4_BUILD_CPU_TESTS "Build CPU and module cases" ON)
  option(Q4_BUILD_EMU_TESTS "Build CPU-emulated GPU kernel cases on Unix" ON)
  if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
    enable_testing()
    include("${_q4_root}/tests/maya-core/runner/suites.cmake")
  endif()
  add_subdirectory("${_q4_src}" "${CMAKE_CURRENT_BINARY_DIR}/model-modules")
  if(TARGET maya-core AND TARGET test-maya-model-sample AND NOT MAYA_MONOLITH)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(_q4_pack_tests "${_q4_root}/tests/maya-core/packs")
    add_library(q4_pack_fixture MODULE "${_q4_pack_tests}/fake.cpp")
    q4_pack_flags(q4_pack_fixture cuda12)
    target_include_directories(q4_pack_fixture PRIVATE "${_q4_src}")
    target_compile_definitions(q4_pack_fixture PRIVATE _CRT_SECURE_NO_WARNINGS)
    add_test(NAME backend_packs COMMAND "${Python3_EXECUTABLE}" "${_q4_pack_tests}/check.py"
      "$<TARGET_FILE:maya-core>" "$<TARGET_FILE:q4_pack_fixture>" "$<TARGET_FILE:test-maya-model-sample>")
    if(WIN32)
      set(_q4_staged_packs "")
      if(TARGET maya-backend-hip-win)
        list(APPEND _q4_staged_packs hip-win)
      endif()
      if(TARGET maya-backend-sycl)
        list(APPEND _q4_staged_packs sycl)
      endif()
      if(_q4_staged_packs)
        add_test(NAME windows_pack_deployment COMMAND "${Python3_EXECUTABLE}" "${_q4_pack_tests}/windows.py"
          "$<TARGET_FILE:maya-core>" ${_q4_staged_packs})
      endif()
    endif()
  endif()
  if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
    # CUDA/HIP-only dispatch is absent from the emulation. Match the backend's architecture list.
    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
      foreach(_name kvarn_gpu packed_attn w1_w2_gpu w3_w4_gpu w5_w6_w7_gpu)
        set(_tg q4_test_${_name})
        add_executable(${_tg} "${_q4_root}/tests/maya-core/test_${_name}.cu")
        if(MAYA_ENABLE_CUDA)
          set_target_properties(${_tg} PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}" CUDA_STANDARD 17)
          target_compile_options(${_tg} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        else()
          set_source_files_properties("${_q4_root}/tests/maya-core/test_${_name}.cu" PROPERTIES LANGUAGE HIP)
          set_target_properties(${_tg} PROPERTIES HIP_ARCHITECTURES "${Q4_HIP_ARCHITECTURES}")
          target_compile_options(${_tg} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off -Wdouble-promotion>)
        endif()
        target_link_libraries(${_tg} PRIVATE q4_gpu q4_core)
        add_test(NAME ${_tg} COMMAND ${_tg})
        set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      endforeach()
      if(MAYA_ENABLE_CUDA)
        target_compile_definitions(q4_test_packed_attn PRIVATE Q4_TEST_PACKED_PF=1)
      endif()
    endif()
    if(MAYA_ENABLE_CUDA AND TARGET q4_gpu AND EXISTS "${_q4_root}/tests/maya-core/gpu_real/q4_real_dec_multi.cu")
      add_executable(q4_real_dec_multi "${_q4_root}/tests/maya-core/gpu_real/q4_real_dec_multi.cu")
      set_target_properties(q4_real_dec_multi PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}" CUDA_STANDARD 17)
      target_link_libraries(q4_real_dec_multi PRIVATE q4_gpu q4_core)
      add_test(NAME q4_gpu_test_dec_multi_device COMMAND q4_real_dec_multi)
      set_tests_properties(q4_gpu_test_dec_multi_device PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
    # The Metal twins: each tests/maya-core/metal/test_<name>_metal.{mm,cpp} on the Mac's GPU, linking q4_metal
    # (q4_metal_test_<name>); without an Apple7 GPU under macOS 27 a test skips (exit 77). Run from the repository root
    # (the tiny models of bench/qwen4moe).
    if(TARGET q4_metal)
      file(GLOB _q4_metal_tests CONFIGURE_DEPENDS "${_q4_root}/tests/maya-core/metal/test_*.mm"
                                                  "${_q4_root}/tests/maya-core/metal/test_*.cpp")
      foreach(_t ${_q4_metal_tests})
        get_filename_component(_n "${_t}" NAME_WE)
        string(REGEX REPLACE "_metal$" "" _n "${_n}")
        set(_tg q4_metal_${_n})
        if(NOT TARGET ${_tg})
          add_executable(${_tg} "${_t}")
          target_include_directories(${_tg} PRIVATE "${_q4_src}/gpu" "${_q4_root}/tests/maya-core/gpu"
                                     "${_q4_root}/tests/maya-core")
          # the kernel tests' twins compile their host side as the emulation (q4t_metal.h): its ucontext needs these
          target_compile_definitions(${_tg} PRIVATE _XOPEN_SOURCE=700 _DARWIN_C_SOURCE)
          target_compile_options(${_tg} PRIVATE -ffp-contract=off -Wno-deprecated-declarations
                                                $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
          target_link_libraries(${_tg} PRIVATE q4_metal q4_core)
          add_test(NAME ${_tg} COMMAND ${_tg} WORKING_DIRECTORY "${_q4_root}")
          set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77)
          if(_n STREQUAL "test_backend" OR _n STREQUAL "test_same_bits")
            set_tests_properties(${_tg} PROPERTIES TIMEOUT 3600)
          endif()
        endif()
      endforeach()
    endif()
  endif()
endif()
