# Project Maya - qwen4moe
#
# Build of maya-qwen4moe, the Qwen4 MoE engine (src/qwen4moe). Included by the top-level CMakeLists.txt, or by
# tests/qwen4moe/CMakeLists.txt for a quick standalone build of the engine and its tests:
#   cmake -S tests/qwen4moe -B build-q4 -G Ninja && cmake --build build-q4 && ctest --test-dir build-q4
#
# The engine is self-contained: it links no other Maya library and includes no header from outside src/qwen4moe
# (tools/check_qwen4moe_clean.py checks this file too). GPU backends follow the top-level switches:
#   MAYA_ENABLE_CUDA  NVIDIA (CUDA)        -> q4_gpu built from src/qwen4moe/gpu/*.cu
#   MAYA_ENABLE_HIP   AMD (HIP/ROCm)       -> the same sources compiled as HIP (src/qwen4moe/gpu/q4_gpu.h maps the names)
#   MAYA_ENABLE_SYCL  Intel (SYCL/oneAPI)  -> q4_sycl built from src/qwen4moe/sycl/*.cpp (CMAKE_CXX_COMPILER=icpx)
# GPU options (docs/qwen4moe/GPU_DESIGN.md 1.5): Q4_CUDA_ARCHITECTURES (default: the local GPU arch(s), or the
# parent build's CMAKE_CUDA_ARCHITECTURES; pass "all" for the release set 70;75;80;86;89;90, plus 100;120 from
# CUDA 12.8, without 70 from CUDA 13; headless machines with no local GPU fall back to "all"), Q4_CUDA_NVCC_THREADS
# (nvcc --threads when building >1 CUDA arch; default: up to 4), Q4_HIP_ARCHITECTURES (default gfx906;gfx90a;gfx942;
# gfx950 (not on Windows); gfx1030;gfx1031;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201, those the compiler knows),
# Q4_SYCL_TARGETS (default spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10), Q4_EMU_SANITIZE (the emulated kernel tests
# under ASan and UBSan).
# -DCMAKE_CUDA_ARCHITECTURES counts both in a full Maya build (after the top-level CMakeLists.txt resolves it) and
# in engine-only / standalone builds; Q4_CUDA_ARCHITECTURES wins over it. -DCMAKE_HIP_ARCHITECTURES counts when this
# file enables HIP itself (the compile gates); in a full Maya HIP build the q4 HIP defaults apply. Nothing is cached,
# so a build directory re-reads these on reconfigure.
#
# Windows (docs/qwen4moe/GPU_DESIGN.md 1.4; .github/workflows/qwen4moe-windows-build.yml): the same sources with MSVC
# + nvcc, the AMD HIP SDK for Windows, or icx. CUDA links CUDA::cudart_static there (no cudart DLL beside the exe) and
# the nvcc host pass gets the gate's flags: /W4 /WX /permissive- /utf-8 /Zc:__cplusplus, with nvcc's own headers
# external; the HIP runtime (amdhip64*.dll, amd_comgr*.dll, rocm_kpack*.dll) and the SYCL one (sycl*.dll, ur_loader.dll,
# ur_adapter_level_zero.dll, libmmd.dll, svml_dispmd.dll) are copied beside maya-qwen4moe.exe, so a release zip runs
# without the toolkit installed. The CRT defines apply to every Windows compiler, not only MSVC (ROCm's clang and icx
# build the host code of their backend).

option(MAYA_QWEN4MOE "Build maya-qwen4moe (the Qwen4 MoE engine)" ON)

if(MAYA_QWEN4MOE)
  get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(_q4_src "${_q4_root}/src/qwen4moe")

  find_package(Threads REQUIRED)

  # icpx defaults to -fp-model=fast (FTZ for the whole process, contraction, approximate sqrt): an icpx build of the
  # engine keeps IEEE arithmetic on the host, and the SYCL device code gets no contraction (kernel rule R8) and correctly
  # rounded division and sqrt, which DPC++ applies when it builds the device images at the link
  # (tools/qwen4/SYCL_TOOLCHAIN.md; docs/qwen4moe/GPU_DESIGN.md 5.6)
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

  # engine core: every .cpp directly in src/qwen4moe except the program's entry point
  file(GLOB _q4_core_sources CONFIGURE_DEPENDS "${_q4_src}/*.cpp")
  list(REMOVE_ITEM _q4_core_sources "${_q4_src}/q4_main.cpp")
  add_library(q4_core STATIC ${_q4_core_sources})
  target_include_directories(q4_core PUBLIC "${_q4_src}")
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
  set(Q4_VERSION "" CACHE STRING "maya-qwen4moe's version (default: the tree's git describe --dirty)")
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
  target_compile_options(q4_core PUBLIC ${_q4_fp_host})
  if(MSVC)
    target_compile_options(q4_core PRIVATE /W4 /permissive- /utf-8)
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

  # --check-file (q4_check.cpp) has tools/qwen4/spec_manifest.json and the c1ba741d chat template built in
  set(_q4_gen "${CMAKE_CURRENT_BINARY_DIR}/q4_gen")
  set(_q4_data "// generated by cmake/qwen4moe.cmake\n#pragma once\n#include <cstddef>\n")
  string(REPEAT "[0-9a-f]" 64 _q4_line)
  set(_q4_manifest_file "${_q4_root}/tools/qwen4/spec_manifest.json")
  set(_q4_template_file "${_q4_root}/tools/qwen4/chat_template.jinja")
  file(READ "${_q4_manifest_file}" _q4_hex_manifest HEX)
  file(READ "${_q4_template_file}" _q4_hex_template HEX)
  # the engine's licence (src/qwen4moe/LICENSE, the Project Maya Attribution License 1.0): --licence prints it in full
  set(_q4_license_file "${_q4_src}/LICENSE")
  if(NOT EXISTS "${_q4_license_file}")
    message(FATAL_ERROR "maya-qwen4moe: ${_q4_license_file} is missing: the engine's licence (LICENSES.md) ships "
                        "with its sources, and --licence prints it")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_q4_manifest_file}" "${_q4_template_file}"
                                                                  "${_q4_license_file}")
  file(READ "${_q4_license_file}" _q4_hex_license HEX)
  foreach(_var manifest template license)
    set(_hex "${_q4_hex_${_var}}")
    set(_sym "q4_check_${_var}")
    if(_var STREQUAL "license")  # (q4_main.cpp's --licence prints q4_licence_data)
      set(_sym "q4_licence")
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
  # The CPU kernel lane (src/qwen4moe/cpu, docs/qwen4moe/CPU_LANE.md). q4_cpu.cpp, the dispatcher and the generic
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

  set(_q4_backend_libs "")

  # NVIDIA and AMD: one set of kernel sources, compiled by nvcc or by hipcc.
  # gpu/q4g_p4.cu is Pascal-only (sm_6x) and compiled in its own q4_gpu_p4 target so sm_70..120 cubins emit zero
  # Pascal symbols and remain byte-identical.
  file(GLOB _q4_gpu_sources CONFIGURE_DEPENDS "${_q4_src}/gpu/*.cu")
  list(REMOVE_ITEM _q4_gpu_sources "${_q4_src}/gpu/q4g_p4.cu")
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
    add_library(q4_gpu STATIC ${_q4_gpu_sources})
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_CUDA=1)
    # On Windows the runtime is linked statically (plan section 4): the release's exe needs no cudart DLL beside it.
    if(WIN32)
      target_link_libraries(q4_gpu PUBLIC CUDA::cudart_static q4_core)
    else()
      target_link_libraries(q4_gpu PUBLIC CUDA::cudart q4_core)
    endif()
    # the kernel rules (docs/qwen4moe/GPU_DESIGN.md 5.2): no implicit FMA contraction (R8), warnings are errors, and an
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
    set(_q4_cuda_all 70 75 80 86 89 90)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
      list(APPEND _q4_cuda_all 100 120)
    endif()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
      list(REMOVE_ITEM _q4_cuda_all 70)  # CUDA 13 dropped Volta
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
      set(_q4_has_sm70 OFF)
      foreach(_q4_num IN LISTS _q4_native_raw)
        if(NOT _q4_num LESS 70)
          set(_q4_has_sm70 ON)
        endif()
      endforeach()
      foreach(_q4_num IN LISTS _q4_native_raw)
        if(NOT _q4_has_sm70 OR NOT _q4_num LESS 70)
          list(APPEND _q4_cuda_resolved "${_q4_num}")
        endif()
      endforeach()
      if(NOT _q4_cuda_resolved)
        set(_q4_cuda_resolved "${_q4_cuda_all}")
        message(STATUS "maya-qwen4moe: no local CUDA GPU detected, building all architectures")
      endif()
    else()
      set(_q4_cuda_resolved "${_q4_cuda_raw}")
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
      message(STATUS "maya-qwen4moe: CUDA kernels for ${Q4_CUDA_ARCHITECTURES} (nvcc ${_q4_nvcc_threads_opt})")
    else()
      message(STATUS "maya-qwen4moe: CUDA kernels for ${Q4_CUDA_ARCHITECTURES}")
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
      if(WIN32)
        target_link_libraries(q4_gpu_p4 PUBLIC CUDA::cudart_static q4_core)
      else()
        target_link_libraries(q4_gpu_p4 PUBLIC CUDA::cudart q4_core)
      endif()
      target_compile_options(q4_gpu_p4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false --Werror=all-warnings>)
      if(MSVC)
        target_compile_options(q4_gpu_p4 PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus,/external:anglebrackets,/external:W0,/wd4505,/wd4211>)
      else()
        target_compile_options(q4_gpu_p4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wdouble-promotion>)
      endif()
      set_target_properties(q4_gpu_p4 PROPERTIES CUDA_ARCHITECTURES "${_q4_cuda_p4_archs}")
      message(STATUS "maya-qwen4moe: Pascal sm_6x dedicated kernels for ${_q4_cuda_p4_archs}")
    else()
      add_library(q4_gpu_p4 STATIC "${_q4_src}/gpu/q4g_p4_stub.cpp")
      target_include_directories(q4_gpu_p4 PUBLIC "${_q4_src}" "${_q4_src}/gpu")
      target_link_libraries(q4_gpu_p4 PUBLIC q4_core)
      if(MSVC)
        target_compile_options(q4_gpu_p4 PRIVATE /W4 /WX /permissive- /utf-8)
      endif()
    endif()
    target_link_libraries(q4_gpu PRIVATE q4_gpu_p4)
    list(APPEND _q4_backend_libs q4_gpu)
  elseif(_q4_gpu_sources AND MAYA_ENABLE_HIP)
    set(_q4_hip_archs_given "")
    if(NOT CMAKE_HIP_COMPILER_LOADED)
      # -DCMAKE_HIP_ARCHITECTURES, but only a choice of this configure (see the CUDA branch above: CMake keeps a
      # command-line value UNINITIALIZED). A full Maya HIP build enables the language in cmake/hip_backend.cmake, with
      # Maya's own gfx1100 default normalized there, before this file: that list is no choice for these kernels, and
      # the q4 one below - gfx1151 among them - is what the engine needs.
      get_property(_q4_hip_archs_type CACHE CMAKE_HIP_ARCHITECTURES PROPERTY TYPE)
      if(_q4_hip_archs_type STREQUAL "UNINITIALIZED")
        set(_q4_hip_archs_given "${CMAKE_HIP_ARCHITECTURES}")
      endif()
    endif()
    enable_language(HIP)
    find_package(hip REQUIRED)
    set_source_files_properties(${_q4_gpu_sources} PROPERTIES LANGUAGE HIP)
    add_library(q4_gpu STATIC ${_q4_gpu_sources})
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_HIP=1)
    target_link_libraries(q4_gpu PUBLIC hip::host q4_core)
    # kernel rules R8 (no contraction) and R10 (no implicit float -> double promotion); on Windows warnings are
    # errors too, as the compile gate has them (docs/qwen4moe/GPU_DESIGN.md 1.4)
    target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off -Wdouble-promotion>)
    if(WIN32)
      target_compile_options(q4_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wall -Wextra -Werror>)
    endif()
    # Q4_HIP_ARCHITECTURES: the list of docs/qwen4moe/GPU_DESIGN.md 1.4, plus the wave64 gfx9 targets on Linux only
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
    message(STATUS "maya-qwen4moe: HIP kernels for ${Q4_HIP_ARCHITECTURES}")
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
    foreach(_t ${_q4_sycl_targets_list})
      if(_t MATCHES "^intel_gpu_(bmg_|lnl_|pvc|ptl_|wcl|nvl_|cri|20_|30_|35_)")
        list(APPEND _q4_sycl_xe2_list "${_t}")
      elseif(_t MATCHES "^intel_gpu_(acm_|dg2_|12_55_|12_56_|12_57_)")
        list(APPEND _q4_sycl_xe1_list "${_t}")
      endif()
    endforeach()
    string(REPLACE ";" "," _q4_sycl_xe2_csv "${_q4_sycl_xe2_list}")
    string(REPLACE ";" "," _q4_sycl_xe1_csv "${_q4_sycl_xe1_list}")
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
    add_library(q4_sycl STATIC ${_q4_sycl_static})
    target_include_directories(q4_sycl PUBLIC "${_q4_src}" "${_q4_src}/sycl")
    target_compile_definitions(q4_sycl PUBLIC Q4_WITH_SYCL=1)
    if(_q4_sycl_xmx_objs)
      # Per-architecture XMX translation units (compiled with a target subset such as intel_gpu_bmg_g21 or
      # intel_gpu_acm_g10) must be linked as direct objects rather than archived into q4_sycl.lib: DPC++ 2026.2's
      # driver passes the last spir64_gen target's clang-offload-deps bitcode to earlier spir64_gen targets'
      # llvm-link --only-needed, which silently drops static-archive members that only belong to an earlier target.
      add_library(q4_sycl_xmx OBJECT ${_q4_sycl_xmx_objs})
      target_include_directories(q4_sycl_xmx PRIVATE "${_q4_src}" "${_q4_src}/sycl")
      target_compile_definitions(q4_sycl_xmx PRIVATE Q4_WITH_SYCL=1 Q4_SYCL_HAS_XMX=1)
      target_compile_options(q4_sycl_xmx PRIVATE -fsycl ${_q4_fp_device} -Wdouble-promotion)
      target_link_libraries(q4_sycl_xmx PRIVATE q4_core)
      target_compile_definitions(q4_sycl PRIVATE Q4_SYCL_HAS_XMX=1)
      target_compile_options(q4_sycl PRIVATE -fsycl ${_q4_fp_device} -fsycl-targets=${_q4_sycl_targets}
                                             -Wdouble-promotion)
      if(EXISTS "${_q4_sycl_xmx}" AND _q4_sycl_xe2_csv)
        set(_q4_xe2_defs Q4_SYCL_XMX=1 Q4_SYCL_XMX_EXPLICIT_ARCHS=1)
        foreach(_t ${_q4_sycl_xe2_list})
          if(_t STREQUAL "intel_gpu_bmg_g21" OR _t STREQUAL "intel_gpu_20_1_4")
            list(APPEND _q4_xe2_defs Q4_SYCL_XMX_BMG_G21=1)
          elseif(_t STREQUAL "intel_gpu_lnl_m" OR _t STREQUAL "intel_gpu_20_4_4")
            list(APPEND _q4_xe2_defs Q4_SYCL_XMX_LNL_M=1)
          elseif(_t STREQUAL "intel_gpu_pvc" OR _t STREQUAL "intel_gpu_pvc_vg" OR
                 _t STREQUAL "intel_gpu_12_60_7" OR _t STREQUAL "intel_gpu_12_61_7")
            list(APPEND _q4_xe2_defs Q4_SYCL_XMX_PVC=1)
          else()
            list(APPEND _q4_xe2_defs Q4_SYCL_XMX_XE2_OTHER=1)
          endif()
        endforeach()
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
        set(_q4_xe1_defs Q4_SYCL_XMX_XE1=1 Q4_SYCL_XMX_XE1_EXPLICIT_ARCHS=1)
        foreach(_t ${_q4_sycl_xe1_list})
          if(_t STREQUAL "intel_gpu_acm_g10" OR _t STREQUAL "intel_gpu_dg2_g10" OR _t STREQUAL "intel_gpu_12_55_8")
            list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G10=1)
          elseif(_t STREQUAL "intel_gpu_acm_g11" OR _t STREQUAL "intel_gpu_dg2_g11" OR _t STREQUAL "intel_gpu_12_56_5")
            list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G11=1)
          elseif(_t STREQUAL "intel_gpu_acm_g12" OR _t STREQUAL "intel_gpu_dg2_g12" OR _t STREQUAL "intel_gpu_12_57_0")
            list(APPEND _q4_xe1_defs Q4_SYCL_XMX_ACM_G12=1)
          endif()
        endforeach()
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
    target_link_options(q4_sycl PUBLIC -fsycl -fsycl-targets=${_q4_sycl_targets} ${_q4_fp_device_link})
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

  # Apple: the Metal backend (src/qwen4moe/metal; docs/qwen4moe/GPU_DESIGN.md 5.7) with MAYA_ENABLE_METAL on macOS. The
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
    add_executable(maya-qwen4moe "${_q4_src}/q4_main.cpp")
    target_link_libraries(maya-qwen4moe PRIVATE ${_q4_backend_libs} q4_core)
    # q4_main.cpp includes q4_check_data.h: the licence --licence prints, built in (the block above)
    target_include_directories(maya-qwen4moe PRIVATE "${_q4_gen}")
    set_target_properties(maya-qwen4moe PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
      target_compile_options(maya-qwen4moe PRIVATE /utf-8)
    endif()
  endif()

  # Windows HIP builds: Windows loads a program's DLLs from its own folder first, then from System32, where AMD's
  # display driver installs a HIP runtime of its own. The runtime the engine was built with (amdhip64*.dll, and the
  # amd_comgr*.dll and rocm_kpack*.dll it loads) goes beside maya-qwen4moe.exe (plan 2.5; the tests are built into the
  # same folder), from the HIP SDK's bin folder, as maya.py does for maya.exe.
  if(WIN32 AND MAYA_ENABLE_HIP AND NOT MAYA_ENABLE_CUDA AND TARGET q4_gpu AND TARGET maya-qwen4moe)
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
      message(FATAL_ERROR "maya-qwen4moe: no HIP runtime (amdhip64*.dll) in ${_q4_hip_shown}. Without it beside the "
              "exe, Windows loads the display driver's runtime instead of the one the engine is built with: set "
              "Q4_HIP_RUNTIME_DIR to the folder that holds it.")
    endif()
    add_custom_command(TARGET maya-qwen4moe POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_q4_hip_dlls} "$<TARGET_FILE_DIR:maya-qwen4moe>"
      COMMENT "maya-qwen4moe: the HIP runtime DLLs beside the exe"
      VERBATIM)
  endif()

  # Windows SYCL builds: the DPC++ runtime the exe loads (sycl*.dll, the Unified Runtime loader and its proxy loader
  # - a direct import of sycl*.dll - and the Level Zero adapter) and the compiler runtime it needs (libmmd.dll,
  # svml_dispmd.dll) go beside maya-qwen4moe.exe, so the zip runs on a PC that has the Arc driver - which brings
  # Level Zero - but not oneAPI installed (GPU_DESIGN 1.4). The compiler's bin also holds the debug and preview
  # runtimes of the same version (sycl9d.dll, sycl9-preview*.dll): they need the debug CRT, so they are not copied.
  if(WIN32 AND MAYA_ENABLE_SYCL AND TARGET q4_sycl AND TARGET maya-qwen4moe)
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
        break()
      endif()
    endforeach()
    if(_q4_sycl_dlls)
      add_custom_command(TARGET maya-qwen4moe POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_q4_sycl_dlls} "$<TARGET_FILE_DIR:maya-qwen4moe>"
        COMMENT "maya-qwen4moe: the SYCL runtime DLLs beside the exe"
        VERBATIM)
    else()
      string(REPLACE ";" ", " _q4_sycl_shown "${_q4_sycl_dirs}")
      message(WARNING "maya-qwen4moe: no sycl*.dll in ${_q4_sycl_shown}: the exe will load the oneAPI runtime of "
              "the PC that runs it. Set Q4_SYCL_RUNTIME_DIR to the folder that holds them.")
    endif()
  endif()

  # tests: one executable per tests/qwen4moe/test_*.cpp, registered with CTest
  option(Q4_BUILD_CPU_TESTS "Build the CPU unit tests (q4_test_*)" ON)
  if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
    # (the top-level MAYA_QWEN4MOE_ONLY build returns before its own enable_testing(): register the tests here)
    enable_testing()
  endif()
  if((MAYA_BUILD_TESTS OR Q4_STANDALONE) AND Q4_BUILD_CPU_TESTS)
    file(GLOB _q4_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/test_*.cpp")
    foreach(_t ${_q4_tests})
      get_filename_component(_n "${_t}" NAME_WE)
      # This exploratory identity gate owns a recording-only device factory.
      if(_n STREQUAL "test_rhelper_identity" AND _q4_backend_libs)
        continue()
      endif()
      add_executable(q4_${_n} "${_t}")
      target_include_directories(q4_${_n} PRIVATE "${_q4_root}/tests/qwen4moe")
      target_link_libraries(q4_${_n} PRIVATE ${_q4_backend_libs} q4_core)
      if(NOT MSVC)  # the tests compare bits too: no implicit a*b+c there either (an FMA build, -march=native, fused them)
        target_compile_options(q4_${_n} PRIVATE -ffp-contract=off)
      endif()
      add_test(NAME q4_${_n} COMMAND q4_${_n} WORKING_DIRECTORY "${_q4_root}")
      set_tests_properties(q4_${_n} PROPERTIES SKIP_RETURN_CODE 77)  # (a test whose models are absent)
    endforeach()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET q4_test_verity)
      target_link_options(q4_test_verity PRIVATE -Wl,--wrap=ioctl)
    endif()
    if(TARGET q4_test_rhelper_startup)
      foreach(_wait mask empty)
        add_test(NAME q4_test_rhelper_wait_${_wait} COMMAND q4_test_rhelper_startup ${_wait}
                 WORKING_DIRECTORY "${_q4_root}")
        set_tests_properties(q4_test_rhelper_wait_${_wait} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 15)
      endforeach()
    endif()
    # Exercise the actual CLI's device selection and vision handoff without GPU libraries or allocations.
    if(NOT _q4_backend_libs)
      foreach(_kind CUDA HIP SYCL METAL)
        string(TOLOWER "${_kind}" _kind_lower)
        set(_tg q4_test_vision_device_${_kind_lower})
        add_executable(${_tg} "${_q4_root}/tests/qwen4moe/cli/vision_device.cpp")
        target_include_directories(${_tg} PRIVATE "${_q4_gen}")
        target_compile_definitions(${_tg} PRIVATE Q4_WITH_${_kind}=1)
        target_link_libraries(${_tg} PRIVATE q4_core)
        set_target_properties(${_tg} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        add_test(NAME ${_tg} COMMAND ${_tg} WORKING_DIRECTORY "${_q4_root}")
        set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77)
      endforeach()
    endif()
    # the conversation cache's tests (test_convo: the state, restore points, kept conversations and the file;
    # test_serve: the prompt path of the protocol loop) again under AddressSanitizer, registered as
    # q4_test_<name>_asan.  Q4_KEEP_SANITIZE=ON needs a compiler whose runtime has it (GCC, Clang).  The code under
    # test is instrumented too (q4_core: q4_convo.cpp, q4_serve.cpp, the CPU backend): ASan only checks the accesses
    # it compiled, so a test-only build would report nothing about the code it drives.  The engine links the same
    # instrumented q4_core in this build; the GPU backend libraries (another lane) are not instrumented.
    option(Q4_KEEP_SANITIZE "Build q4_core and the conversation cache's tests (test_convo, test_serve) with AddressSanitizer" OFF)
    if(Q4_KEEP_SANITIZE AND NOT MSVC)
      target_compile_options(q4_core PRIVATE -fsanitize=address -fno-omit-frame-pointer)
      target_link_libraries(q4_core PUBLIC -fsanitize=address)  # (the runtime, for every executable linking it)
      foreach(_n convo serve)
        if(TARGET q4_test_${_n})
          set(_tg q4_test_${_n}_asan)
          add_executable(${_tg} "${_q4_root}/tests/qwen4moe/test_${_n}.cpp")
          target_include_directories(${_tg} PRIVATE "${_q4_root}/tests/qwen4moe")
          target_link_libraries(${_tg} PRIVATE ${_q4_backend_libs} q4_core)
          target_compile_options(${_tg} PRIVATE -fsanitize=address -fno-omit-frame-pointer -ffp-contract=off)
          target_link_options(${_tg} PRIVATE -fsanitize=address)
          add_test(NAME ${_tg} COMMAND ${_tg} WORKING_DIRECTORY "${_q4_root}")
          set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77)
        endif()
      endforeach()
    endif()
    # the llama.cpp oracle test reads the dumps and the tiny models by absolute path, whatever the working directory
    if(TARGET q4_test_oracle)
      target_compile_definitions(q4_test_oracle PRIVATE Q4_ORACLE_DIR="${_q4_root}/tests/qwen4moe/oracle"
                                                        Q4_MODEL_DIR="${_q4_root}/bench/qwen4moe")
    endif()
    # q4_test_dev_step checks q4_dev_wait's real-time sleep-phase poll gap (<= 1.5 ms): run it alone under parallel ctest
    if(TARGET q4_test_dev_step)
      set_tests_properties(q4_test_dev_step PROPERTIES RUN_SERIAL TRUE)
    endif()
    # the CPU lane: the MAYA_Q4_CPU_LANE override end to end (q4_test_cpu_lane itself tests every lane the CPU runs),
    # and its bench (not a test: tests/qwen4moe/bench_cpu_lane.cpp, run by hand)
    if(TARGET q4_test_cpu_lane)
      if(NOT MSVC)
        target_compile_options(q4_test_cpu_lane PRIVATE -ffp-contract=off)  # its reference sums round as q4_ref's
      endif()
      foreach(_l generic avx2 avx512 off)
        add_test(NAME q4_test_cpu_lane_env_${_l} COMMAND q4_test_cpu_lane --override=${_l} WORKING_DIRECTORY "${_q4_root}")
      endforeach()
      # one test per weight type, named after it, on every lane the CPU runs (q4_test_cpu_lane runs them all too)
      foreach(_t F32 F16 BF16 Q8_0 Q5_1 IQ4_NL Q4_K Q5_K Q6_K IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M)
        add_test(NAME q4_test_cpu_lane_${_t} COMMAND q4_test_cpu_lane ${_t} WORKING_DIRECTORY "${_q4_root}")
      endforeach()
    endif()
    if(EXISTS "${_q4_root}/tests/qwen4moe/bench_cpu_lane.cpp")
      add_executable(q4_bench_cpu_lane "${_q4_root}/tests/qwen4moe/bench_cpu_lane.cpp")
      target_include_directories(q4_bench_cpu_lane PRIVATE "${_q4_root}/tests/qwen4moe")
      target_link_libraries(q4_bench_cpu_lane PRIVATE q4_core)
      if(NOT MSVC)
        target_compile_options(q4_bench_cpu_lane PRIVATE -ffp-contract=off)
      endif()
    endif()
  endif()

  # G0 (docs/qwen4moe/GPU_DESIGN.md 1.5 item 4, 7.2 to 7.4): every kernel test, without a GPU. Each
  # tests/qwen4moe/gpu/test_<name>.cpp under the CPU emulation at sub-group widths 16, 32 and 64 (q4_gpu_test_<name>_w<W>;
  # POSIX only: the emulation's fibers), linking q4_core and never q4_gpu; with Q4_EMU_SANITIZE=ON under AddressSanitizer
  # and UndefinedBehaviorSanitizer (each GPU thread is then an OS thread). Each tests/qwen4moe/sycl/test_<name>_sycl.cpp
  # with -fsycl at sub-groups 16 and 32 (q4_sycl_test_<name>_sg<SG>) when MAYA_ENABLE_SYCL is on; it runs on the device
  # ONEAPI_DEVICE_SELECTOR picks (opencl:cpu without a GPU). A target a package defined above under the same name is
  # kept. tools/qwen4/gpu_emu_tests.sh builds and runs the same without CMake.
  # The emulation programs are not built on Windows: gpu/q4_gpu_emu.h runs each emulated GPU thread as a POSIX fiber
  # (<ucontext.h>) or, under the sanitizers, as a pthread. A Windows build needs that header ported (Windows fibers, or
  # its thread mode on std::thread); the tests themselves hold nothing that is POSIX only. Until then Windows runs the
  # CPU tests (q4_test_*) and, with MAYA_ENABLE_SYCL, the SYCL twins (q4_sycl_test_*), which are built there.
  # A test program that ends with exit code 77 was missing a model file (the tiny models of bench/qwen4moe, made by
  # tools/qwen4/make_tiny_gguf.py), or could test nothing here: CTest shows it as skipped, never as passed.
  if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
    if(TARGET q4_test_exact AND NOT MSVC)
      target_compile_options(q4_test_exact PRIVATE -ffp-contract=off)
    endif()
    option(Q4_BUILD_EMU_TESTS "Build the CPU-emulated GPU kernel tests (q4_gpu_test_*)" ON)
    set(Q4_EMU_WIDTHS "16;32;64" CACHE STRING "Sub-group widths to build for CPU-emulated GPU tests (16, 32, 64)")
    option(Q4_EMU_SANITIZE "Build the emulated kernel tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
    if(UNIX AND Q4_BUILD_EMU_TESTS)
      foreach(_w ${Q4_EMU_WIDTHS})
        set(_q4_emu_lib q4_gpu_emu_w${_w})
        set(_q4_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/q4_emu_w${_w}")
        set(_q4_emu_srcs "")
        foreach(_cu ${_q4_gpu_sources})
          get_filename_component(_stem "${_cu}" NAME_WE)
          set(_wrap "${_q4_emu_dir}/${_stem}.cpp")
          file(WRITE "${_wrap}.new" "#include \"${_cu}\"\n")
          configure_file("${_wrap}.new" "${_wrap}" COPYONLY)
          list(APPEND _q4_emu_srcs "${_wrap}")
        endforeach()
        add_library(${_q4_emu_lib} STATIC ${_q4_emu_srcs})
        target_compile_definitions(${_q4_emu_lib} PUBLIC Q4_GPU_EMU Q4_EMU_WARP=${_w})
        target_compile_options(${_q4_emu_lib} PRIVATE -ffp-contract=off -Wall -Wextra)
        target_include_directories(${_q4_emu_lib} PUBLIC "${_q4_src}/gpu")
        target_link_libraries(${_q4_emu_lib} PUBLIC q4_core)
        if(Q4_EMU_SANITIZE)
          target_compile_options(${_q4_emu_lib} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
          target_link_options(${_q4_emu_lib} PUBLIC -fsanitize=address,undefined)
        endif()
      endforeach()
      file(GLOB _q4_emu_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/gpu/test_*.cpp")
      foreach(_t ${_q4_emu_tests})
        get_filename_component(_n "${_t}" NAME_WE)
        foreach(_w ${Q4_EMU_WIDTHS})
          set(_tg q4_gpu_${_n}_w${_w})
          if(NOT TARGET ${_tg})
            add_executable(${_tg} "${_t}")
            target_compile_definitions(${_tg} PRIVATE Q4_GPU_EMU Q4_EMU_WARP=${_w})
            target_compile_options(${_tg} PRIVATE -ffp-contract=off -Wall -Wextra)
            target_include_directories(${_tg} PRIVATE "${_q4_src}/gpu" "${_q4_root}/tests/qwen4moe/gpu"
                                       "${_q4_root}/tests/qwen4moe")
            if(_n MATCHES "^test_(reserve|steer_dev|tiers|same_bits|vision_gpu|rhelper|rhelper_forward|rhelper_schedule|rhelper_status)$")
              target_compile_definitions(${_tg} PRIVATE Q4T_LINKED_LAUNCHERS=1)
              target_link_libraries(${_tg} PRIVATE q4_gpu_emu_w${_w} q4_core)
            else()
              target_link_libraries(${_tg} PRIVATE q4_core)
            endif()
            if(Q4_EMU_SANITIZE)
              target_compile_options(${_tg} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
              target_link_options(${_tg} PRIVATE -fsanitize=address,undefined)
            endif()
            add_test(NAME ${_tg} COMMAND ${_tg} WORKING_DIRECTORY "${_q4_root}")
            set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77)
            if(_n STREQUAL "test_same_bits")  # many starts of small models
              set_tests_properties(${_tg} PROPERTIES TIMEOUT 3600)
            endif()
            if(_n STREQUAL "test_backend")  # four models against the CPU reference
              set_tests_properties(${_tg} PROPERTIES TIMEOUT 3600)
              if(_w EQUAL 32)
                add_test(NAME q4_gpu_test_multi_w32 COMMAND ${_tg} --multi-only q4tiny-split WORKING_DIRECTORY "${_q4_root}")
                set_tests_properties(q4_gpu_test_multi_w32 PROPERTIES ENVIRONMENT "Q4_EMU_DEVICES=3" TIMEOUT 600)
              endif()
            endif()
          endif()
        endforeach()
      endforeach()
    endif()
    # CUDA/HIP-only dispatch is absent from the emulation. Match the backend's architecture list.
    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
      foreach(_name kvarn_gpu packed_attn)
        set(_tg q4_test_${_name})
        add_executable(${_tg} "${_q4_root}/tests/qwen4moe/test_${_name}.cu")
        if(MAYA_ENABLE_CUDA)
          set_target_properties(${_tg} PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}" CUDA_STANDARD 17)
          target_compile_options(${_tg} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        else()
          set_source_files_properties("${_q4_root}/tests/qwen4moe/test_${_name}.cu" PROPERTIES LANGUAGE HIP)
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
    if(MAYA_ENABLE_CUDA AND TARGET q4_gpu AND EXISTS "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_dec_multi.cu")
      add_executable(q4_real_dec_multi "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_dec_multi.cu")
      set_target_properties(q4_real_dec_multi PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}" CUDA_STANDARD 17)
      target_link_libraries(q4_real_dec_multi PRIVATE q4_gpu q4_core)
      add_test(NAME q4_gpu_test_dec_multi_device COMMAND q4_real_dec_multi)
      set_tests_properties(q4_gpu_test_dec_multi_device PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND UNIX AND EXISTS "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_tiers.cpp")
      add_executable(q4_real_tiers "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_tiers.cpp")
      target_include_directories(q4_real_tiers PRIVATE "${_q4_root}/tests/qwen4moe" "${_q4_root}/tests/qwen4moe/gpu")
      target_link_libraries(q4_real_tiers PRIVATE ${_q4_backend_libs} q4_core)
      if(NOT MSVC)
        target_compile_options(q4_real_tiers PRIVATE -ffp-contract=off)
      endif()
      add_test(NAME q4_gpu_test_twice_small
               COMMAND q4_real_tiers --same-bits --only twice_small --skip-if-no-device
               WORKING_DIRECTORY "${_q4_root}")
      set_tests_properties(q4_gpu_test_twice_small PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    # the verify step's top-k lists (row_top) on the card: tests/qwen4moe/q4t_row_top.h's full set, no model file
    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND UNIX AND EXISTS "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_row_top.cpp")
      add_executable(q4_real_row_top "${_q4_root}/tests/qwen4moe/gpu_real/q4_real_row_top.cpp")
      target_include_directories(q4_real_row_top PRIVATE "${_q4_root}/tests/qwen4moe" "${_q4_root}/tests/qwen4moe/gpu")
      target_link_libraries(q4_real_row_top PRIVATE ${_q4_backend_libs} q4_core)
      add_test(NAME q4_gpu_test_row_top_device COMMAND q4_real_row_top --skip-if-no-device
               WORKING_DIRECTORY "${_q4_root}")
      set_tests_properties(q4_gpu_test_row_top_device PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    # The Metal twins: each tests/qwen4moe/metal/test_<name>_metal.{mm,cpp} on the Mac's GPU, linking q4_metal
    # (q4_metal_test_<name>); without an Apple7 GPU under macOS 27 a test skips (exit 77). Run from the repository root
    # (the tiny models of bench/qwen4moe).
    if(TARGET q4_metal)
      file(GLOB _q4_metal_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/metal/test_*.mm"
                                                  "${_q4_root}/tests/qwen4moe/metal/test_*.cpp")
      foreach(_t ${_q4_metal_tests})
        get_filename_component(_n "${_t}" NAME_WE)
        string(REGEX REPLACE "_metal$" "" _n "${_n}")
        set(_tg q4_metal_${_n})
        if(NOT TARGET ${_tg})
          add_executable(${_tg} "${_t}")
          target_include_directories(${_tg} PRIVATE "${_q4_src}/gpu" "${_q4_root}/tests/qwen4moe/gpu"
                                     "${_q4_root}/tests/qwen4moe")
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
    if(MAYA_ENABLE_SYCL)
      file(GLOB _q4_sycl_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/sycl/test_*.cpp")
      foreach(_t ${_q4_sycl_tests})
        get_filename_component(_n "${_t}" NAME_WE)
        string(REGEX REPLACE "_sycl$" "" _n "${_n}")
        foreach(_sg 16 32)
          set(_tg q4_sycl_${_n}_sg${_sg})
          if(NOT TARGET ${_tg})
            add_executable(${_tg} "${_t}")
            target_compile_definitions(${_tg} PRIVATE Q4_SYCL_SG=${_sg})
            target_compile_options(${_tg} PRIVATE -fsycl ${_q4_fp_device} -fsycl-targets=${_q4_sycl_targets})
            target_link_options(${_tg} PRIVATE -fsycl -fsycl-targets=${_q4_sycl_targets} ${_q4_fp_device_link})
            target_include_directories(${_tg} PRIVATE "${_q4_src}/gpu" "${_q4_src}/sycl" "${_q4_root}/tests/qwen4moe/gpu"
                                       "${_q4_root}/tests/qwen4moe")
            target_link_libraries(${_tg} PRIVATE q4_core)
            if(_n STREQUAL "test_fitq" AND _sg EQUAL 16 AND TARGET q4_sycl_fitq_xmx)
              target_compile_definitions(${_tg} PRIVATE Q4_SYCL_HAS_XMX=1)
              target_sources(${_tg} PRIVATE $<TARGET_OBJECTS:q4_sycl_fitq_xmx>)
            endif()
            add_test(NAME ${_tg} COMMAND ${_tg} WORKING_DIRECTORY "${_q4_root}")
            set_tests_properties(${_tg} PROPERTIES SKIP_RETURN_CODE 77)
            if(_n STREQUAL "test_same_bits" OR _n STREQUAL "test_backend")
              set_tests_properties(${_tg} PROPERTIES TIMEOUT 3600)
            endif()
          endif()
        endforeach()
      endforeach()
    endif()
  endif()
endif()
