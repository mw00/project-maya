# Maya engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `maya_artifact` (no CUDA dependency), `tests`.  `maya_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(maya VERSION 0.1.27 LANGUAGES CXX)

# the older -DSTRATA_X spelling of the build options still works (as MAYA_X, with a deprecation note)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/maya_old_names.cmake)
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line.  Exclude IntelLLVM (-fsycl): /Zi embeds full debug metadata into SPIR-V
# device code (~4.5x larger .obj and >10 min IGC JIT / ocloc stalls on Windows Arc GPUs).
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM" AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(MAYA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
if(MAYA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# x86 gets the AVX-512/AVX2 expert kernels; other architectures (aarch64: DGX Spark / Grace) take the
# portable fallbacks and ggml-cpu's own NEON dot products for the native packs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
  set(MAYA_CPU_X86 ON)
else()
  set(MAYA_CPU_X86 OFF)
endif()
# The non-x86 branch below is not ARM-only: Power (ppc64le, IBM AC922) also takes the portable helpers, but its
# ggml-cpu flags are not ARM's (-march=armv8.6-a is rejected by GCC on POWER).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64|powerpc|power")
  set(MAYA_CPU_PPC64 ON)
else()
  set(MAYA_CPU_PPC64 OFF)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  set(MAYA_CPU_ARM64 ON)
else()
  set(MAYA_CPU_ARM64 OFF)
endif()
if(NOT MAYA_CPU_X86 AND NOT MSVC)
  # ggml-cpu's reference sums must not be re-associated by the compiler (parity with the x86 kernels' order).
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(MAYA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
option(MAYA_ENABLE_HIP "Build the HIP targets for gfx1100 wave32 hardware" OFF)
# the Qwen4 MoE engine alone (docs/QWEN4MOE_PLAN.md, section 4): cmake/qwen4moe.cmake, then none of the other targets
option(MAYA_QWEN4MOE_ONLY "Build only maya-qwen4moe (the Qwen4 MoE engine)" OFF)
if(MAYA_QWEN4MOE_ONLY)
  include(cmake/qwen4moe.cmake)
  return()
endif()
# the NemoChonk engine alone (CPU-only setup without GPU toolkits): cmake/nemochonk.cmake, then no other target
option(MAYA_NEMOCHONK_ONLY "Build only maya-nemochonk (the NemoChonk engine)" OFF)
if(MAYA_NEMOCHONK_ONLY)
  include(cmake/nemochonk.cmake)
  return()
endif()
option(MAYA_PREFILL_MMQ "Build the GGML MMQ prompt path for HIP (a HIP build needs it)" OFF)
if(MAYA_PREFILL_MMQ AND NOT MAYA_ENABLE_HIP)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_ENABLE_HIP=ON")
endif()
# the GLM prompt path (src/core/glm_prefill.cu, always in maya_engine) multiplies its experts with MMQ, so a HIP
# build without it does not link (found by @boxwrench in #17)
if(MAYA_ENABLE_HIP AND NOT MAYA_PREFILL_MMQ)
  message(FATAL_ERROR "A HIP build needs -DMAYA_PREFILL_MMQ=ON: the GLM prompt path multiplies its experts with "
                      "MMQ (./maya.sh --backend hip sets it)")
endif()
if(MAYA_ENABLE_CUDA AND MAYA_ENABLE_HIP)
  message(FATAL_ERROR "MAYA_ENABLE_CUDA and MAYA_ENABLE_HIP are separate backends; enable only one")
endif()
if(MAYA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# Intel GPUs: the CUDA-shaped kernel sources through include/maya/sycl_compat with oneAPI DPC++ (icx /
# icpx -fsycl, Level Zero).  Today: the compat layer's own GPU test, maya-ik2's kernels and their two unit tests.
option(MAYA_ENABLE_SYCL "Build the Intel GPU (SYCL) targets" OFF)
if(MAYA_ENABLE_SYCL)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    message(FATAL_ERROR "MAYA_ENABLE_SYCL is its own backend; enable only one of CUDA, HIP and SYCL")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "MAYA_ENABLE_SYCL needs the oneAPI DPC++ compiler (-DCMAKE_CXX_COMPILER=icx on Windows, icpx on Linux)")
  endif()
  add_library(maya_sycl_runtime INTERFACE)
  target_include_directories(maya_sycl_runtime INTERFACE include include/maya/sycl_compat)
  target_compile_definitions(maya_sycl_runtime INTERFACE MAYA_USE_SYCL=1)
  target_compile_options(maya_sycl_runtime INTERFACE -fsycl)
  target_link_options(maya_sycl_runtime INTERFACE -fsycl)
  # (the compiler's default is fast math: every engine result is compared with a reference, so keep IEEE rules;
  #  no contraction: with it on, the B580 fused some a*b+c and not others - a fused step is written as fmaf;
  #  F16C: the host side of the FP16 conversions, cuda_fp16.h)
  if(MSVC)
    target_compile_options(maya_sycl_runtime INTERFACE /fp:precise /clang:-ffp-contract=off /clang:-mf16c)
  else()
    target_compile_options(maya_sycl_runtime INTERFACE -fp-model=precise -ffp-contract=off -mf16c)
  endif()
  # (measured on an Arc B580: the driver's own float division is not rounded to nearest - 27% of random quotients a
  #  bit off the CPU's; this asks the driver's compiler for IEEE division and square root in every kernel)
  target_link_options(maya_sycl_runtime INTERFACE
                      "SHELL:-Xsycl-target-backend=spir64 \"-cl-fp32-correctly-rounded-divide-sqrt\"")
  # maya-ik2's kernels and their unit tests (the .cu sources as C++; a kernel a device image: only what a run uses is
  # compiled by the driver)
  # oneMKL, when it is installed (optional): its SYCL gemm is the engine's product path (MAYA_SYCL_GEMM=mkl names it).  Not found, or
  # -DMAYA_SYCL_ONEMKL=OFF: the compat layer's own product kernels alone - the build never needs oneMKL.
  option(MAYA_SYCL_ONEMKL "Intel GPUs: link oneMKL's SYCL BLAS when it is installed" ON)
  if(MAYA_SYCL_ONEMKL)
    find_path(MAYA_MKL_INCLUDE oneapi/mkl/blas.hpp HINTS ENV MKLROOT PATH_SUFFIXES include)
    set(_maya_mkl_libs "")
    foreach(_l mkl_sycl_blas mkl_intel_ilp64 mkl_tbb_thread mkl_core)
      find_library(MAYA_MKL_${_l} NAMES ${_l}_dll ${_l} HINTS ENV MKLROOT PATH_SUFFIXES lib lib/intel64)
      list(APPEND _maya_mkl_libs "${MAYA_MKL_${_l}}")
    endforeach()
    if(MAYA_MKL_INCLUDE AND NOT "${_maya_mkl_libs}" MATCHES "NOTFOUND")
      message(STATUS "Intel GPUs: oneMKL found (${MAYA_MKL_INCLUDE}) - the product path where its libraries are found at run time")
      if(NOT WIN32)
        # (Linux: a program linked against oneMKL does not start without its .so files, so the engine links none of
        #  it.  oneMKL's calls are a small library of our own beside the engine, libmaya-onemkl.so, which the engine
        #  loads before its first product when oneMKL's libraries are found - in a folder mkl beside the engine, on
        #  the library path, in MKLROOT's lib or in the folder noted here - and runs its own kernels when not.)
        set(_maya_mkl_so "")
        foreach(_l mkl_core mkl_tbb_thread mkl_intel_ilp64 mkl_sycl_blas)
          get_filename_component(_maya_mkl_real "${MAYA_MKL_${_l}}" REALPATH)
          get_filename_component(_maya_mkl_lib "${_maya_mkl_real}" DIRECTORY)
          file(GLOB _maya_mkl_f "${_maya_mkl_lib}/lib${_l}.so.[0-9]*")
          if(_maya_mkl_f)
            list(GET _maya_mkl_f 0 _maya_mkl_f)
            get_filename_component(_maya_mkl_f "${_maya_mkl_f}" NAME)
            string(APPEND _maya_mkl_so "${_maya_mkl_f}:")
          endif()
        endforeach()
        add_library(maya-onemkl SHARED src/platform/sycl_onemkl_shim.cpp)
        target_include_directories(maya-onemkl SYSTEM PRIVATE "${MAYA_MKL_INCLUDE}")
        target_compile_definitions(maya-onemkl PRIVATE MAYA_SYCL_ONEMKL=1 MKL_ILP64)
        target_link_libraries(maya-onemkl PRIVATE maya_sycl_runtime ${_maya_mkl_libs})
        set_target_properties(maya-onemkl PROPERTIES CXX_STANDARD 20 CXX_VISIBILITY_PRESET hidden SKIP_BUILD_RPATH ON
                              LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
        target_compile_definitions(maya_sycl_runtime INTERFACE
                                   "MAYA_SYCL_ONEMKL_SHIM=\"libmaya-onemkl.so\""
                                   "MAYA_SYCL_ONEMKL_SO=\"${_maya_mkl_so}\""
                                   "MAYA_SYCL_ONEMKL_LIB=\"${_maya_mkl_lib}\"")
        target_link_libraries(maya_sycl_runtime INTERFACE ${CMAKE_DL_LIBS})
      else()
      target_include_directories(maya_sycl_runtime SYSTEM INTERFACE "${MAYA_MKL_INCLUDE}")
      target_compile_definitions(maya_sycl_runtime INTERFACE MAYA_SYCL_ONEMKL=1 MKL_ILP64)
      target_link_libraries(maya_sycl_runtime INTERFACE ${_maya_mkl_libs})
      endif()
      if(WIN32)
        # (Windows: oneMKL's DLL is linked delay-loaded - an engine built with oneMKL starts without its DLLs and
        #  without their folder on PATH; they are loaded before the first product, from the folder noted here
        #  when they are neither beside the engine nor on PATH)
        get_filename_component(_maya_mkl_root "${MAYA_MKL_INCLUDE}" DIRECTORY)
        file(GLOB _maya_mkl_dll "${_maya_mkl_root}/bin/mkl_sycl_blas.[0-9]*.dll")
        if(_maya_mkl_dll)
          list(GET _maya_mkl_dll 0 _maya_mkl_dll)
          get_filename_component(_maya_mkl_dll_name "${_maya_mkl_dll}" NAME)
          target_compile_definitions(maya_sycl_runtime INTERFACE
                                     "MAYA_SYCL_ONEMKL_DLL=\"${_maya_mkl_dll_name}\""
                                     "MAYA_SYCL_ONEMKL_BIN=\"${_maya_mkl_root}/bin\"")
          target_link_options(maya_sycl_runtime INTERFACE "LINKER:/DELAYLOAD:${_maya_mkl_dll_name}")
          target_link_libraries(maya_sycl_runtime INTERFACE delayimp)
        endif()
      endif()
    else()
      message(STATUS "Intel GPUs: oneMKL not found - the compat layer's own product kernels")
    endif()
  endif()
  set(_ik2_sycl_cu src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu tests/ik2_kernels_test.cu tests/ik2_off_test.cu
                   src/ik2/ik2_main.cu src/ik2/ik2_draft.cu)
  set_source_files_properties(${_ik2_sycl_cu} PROPERTIES LANGUAGE CXX)
  if(MSVC)
    set_source_files_properties(${_ik2_sycl_cu} PROPERTIES COMPILE_OPTIONS "/TP")
  else()
    set_source_files_properties(${_ik2_sycl_cu} PROPERTIES COMPILE_OPTIONS "-xc++")
  endif()
  target_compile_options(maya_sycl_runtime INTERFACE -fsycl-device-code-split=per_kernel)
  target_link_options(maya_sycl_runtime INTERFACE -fsycl-device-code-split=per_kernel)
  add_library(ik2_kernels STATIC src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu)
  target_include_directories(ik2_kernels PUBLIC include src/ik2 third_party/ggml)
  target_link_libraries(ik2_kernels PUBLIC maya_sycl_runtime)
  set_target_properties(ik2_kernels PROPERTIES CXX_STANDARD 20)
  add_executable(ik2_kernels_test tests/ik2_kernels_test.cu)
  target_link_libraries(ik2_kernels_test PRIVATE ik2_kernels)
  set_target_properties(ik2_kernels_test PROPERTIES CXX_STANDARD 20)
  add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)
  # (the offload path's exact lane and the GPU fetch, as the NVIDIA build's test below)
  add_executable(ik2_off_test tests/ik2_off_test.cu src/ik2/ik2_lane.cpp src/hy4/hy4_lane.cpp src/ds4/ds4_iq_cpu.cpp
                              src/ds4/ds4_gguf_cpu.cpp)
  target_include_directories(ik2_off_test PRIVATE include src/hy4 third_party/ggml)
  target_link_libraries(ik2_off_test PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads)
  target_compile_definitions(ik2_off_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  set_target_properties(ik2_off_test PROPERTIES CXX_STANDARD 20)
  add_test(NAME ik2_off_test COMMAND ik2_off_test)
  # maya-ik2 itself: one Intel GPU and the offload path (the experts in RAM, a tier of them in VRAM).  The BLAS calls
  # are the compat layer's own kernels (include/maya/sycl_compat/cublas_v2.h); no second GPU, no graphs.
  add_executable(maya-ik2 src/ik2/ik2_main.cu src/ik2/ik2_draft.cu src/ik2/ik2_cpu.cpp src/ik2/ik2_lane.cpp
                          src/hy4/hy4_lane.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
  target_include_directories(maya-ik2 PRIVATE include src/hy4 src/mm3 third_party/ggml)
  target_link_libraries(maya-ik2 PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads maya_spec)
  if(TARGET maya-onemkl)   # (Linux: the oneMKL library beside the engine is built with it)
    add_dependencies(maya-ik2 maya-onemkl)
  endif()
  target_compile_definitions(maya-ik2 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  set_target_properties(maya-ik2 PROPERTIES CXX_STANDARD 20)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_compat_test.cpp")
    add_executable(sycl_compat_test tests/sycl_compat_test.cpp)
    target_link_libraries(sycl_compat_test PRIVATE maya_sycl_runtime)
    if(TARGET maya-onemkl)
      add_dependencies(sycl_compat_test maya-onemkl)
    endif()
    set_target_properties(sycl_compat_test PROPERTIES CXX_STANDARD 20)
    add_test(NAME sycl_compat_test COMMAND sycl_compat_test)
  endif()
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_maya_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_maya_tests_default ON)
endif()
option(MAYA_BUILD_TESTS "Build the test suite" ${_maya_tests_default})
option(MAYA_WERROR "Treat compiler warnings as errors" OFF)

# Apple Silicon: maya-metal (GLM-5.3-Flash through ggml's Metal backend, cmake/metal_backend.cmake) and nothing else
option(DS4_CUDA_PEER_AR "DeepSeek TP2: build the exact peer-VRAM prompt all-reduce on CUDA (run time: MAYA_DS4_HIP_PEER_AR)" ON)
if(DS4_CUDA_PEER_AR)
  add_compile_definitions(DS4_CUDA_PEER_AR=1)
endif()
option(MAYA_ENABLE_METAL "Build maya-metal for Apple Silicon (GLM-5.3-Flash on the Metal GPU)" OFF)
if(MAYA_ENABLE_METAL)   # (the CUDA / AMD options do not apply to this build)
  include(cmake/metal_backend.cmake)
  return()
endif()
# Intel GPUs, the GLM engine.  After the Metal build's return() above on purpose: a Metal configure never reads a
# line that names the GLM engine's sources (tools/test_metal_build_inputs.py checks exactly that).
if(MAYA_ENABLE_SYCL)
  # ---- the GLM engine (`maya`) on Intel, in steps.  Its kernels spell launches and shared arrays the CUDA way, so
  # this build compiles a copy in which those two are the compat layer's forms (tools/intel_src_pass.py: line for
  # line, nothing else changes); the NVIDIA and AMD builds read the sources untouched.  The copy is made when the
  # build is configured, and again whenever one of the sources changes.
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(_glm_sycl_src ${CMAKE_BINARY_DIR}/intel_src)
  set(_glm_sycl_dirs src/core src/kernels/cuda src/prefill src/program src/platform include/maya/kernels
      include/maya/core)
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/intel_src_pass.py
                          --root ${CMAKE_CURRENT_SOURCE_DIR} --out ${_glm_sycl_src} ${_glm_sycl_dirs}
                  RESULT_VARIABLE _glm_sycl_pass)
  if(NOT _glm_sycl_pass EQUAL 0)
    message(FATAL_ERROR "Intel GPUs: tools/intel_src_pass.py failed on the GLM engine's sources")
  endif()
  foreach(_d IN LISTS _glm_sycl_dirs)
    file(GLOB _glm_sycl_in ${CMAKE_CURRENT_SOURCE_DIR}/${_d}/*)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_glm_sycl_in})
  endforeach()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/intel_src_pass.py)
  # (names under src/ -> the copy's files, compiled as C++)
  function(maya_glm_sycl_sources out)
    set(_l)
    foreach(_f IN LISTS ARGN)
      set(_p ${_glm_sycl_src}/src/${_f})
      set_source_files_properties(${_p} PROPERTIES LANGUAGE CXX GENERATED TRUE)
      if(_f MATCHES "\\.cu$")
        if(MSVC)
          set_source_files_properties(${_p} PROPERTIES COMPILE_OPTIONS "/TP")
        else()
          set_source_files_properties(${_p} PROPERTIES COMPILE_OPTIONS "-xc++")
        endif()
      endif()
      list(APPEND _l ${_p})
    endforeach()
    set(${out} ${_l} PARENT_SCOPE)
  endfunction()
  # (every GLM target: the copy's headers before the sources' own, the sources' folders for what the copy's files
  #  include from beside them, and include/maya/sycl_compat/glm/maya_glm_sycl.h in front of every source - what the
  #  GLM engine needs beyond the compat layer, kept out of the Inkling engine's build)
  add_library(glm_sycl_base INTERFACE)
  target_include_directories(glm_sycl_base INTERFACE include/maya/sycl_compat/glm ${_glm_sycl_src}/include include
                             third_party/ggml src/core src/kernels/cuda src/prefill)
  target_link_libraries(glm_sycl_base INTERFACE maya_sycl_runtime)
  # (a block's run-time sized shared array: the compat layer's fixed size is 32 KB; the GLM decode's split attention
  #  asks 34 KB and its wider form 40 KB - CUDA's own limit without an opt-in is 48 KB)
  target_compile_definitions(glm_sycl_base INTERFACE MAYA_SYCL_DYN_SHARED_BYTES=40960)
  if(MSVC)
    target_compile_options(glm_sycl_base INTERFACE /FImaya_glm_sycl.h)
  else()
    target_compile_options(glm_sycl_base INTERFACE -include maya_glm_sycl.h)
  endif()
  # step 1: a layer's kernels against the reference's dumps of the toy model (data/glm5-synth.gguf)
  maya_glm_sycl_sources(_glm_sycl_layer kernels/cuda/glm_dsa.cu kernels/cuda/glm_ffn.cu kernels/cuda/glm_hc.cu
                        kernels/cuda/glm_kda.cu kernels/cuda/router_sigmoid.cu)
  add_library(glm_sycl_layer STATIC ${_glm_sycl_layer})
  target_link_libraries(glm_sycl_layer PUBLIC glm_sycl_base)
  set_target_properties(glm_sycl_layer PROPERTIES CXX_STANDARD 20)
  add_executable(glm_layer_parity src/kernels/glm_layer_parity.cpp)
  target_link_libraries(glm_layer_parity PRIVATE glm_sycl_layer)
  set_target_properties(glm_layer_parity PROPERTIES CXX_STANDARD 20)
  add_test(NAME glm_layer_parity COMMAND glm_layer_parity --selftest)
  set_tests_properties(glm_layer_parity PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # step 2: the engine's libraries (as maya_core / maya_kernels / maya_engine / maya_prefill below, from the copy).
  # Not in `all` until every file compiles for Intel; EXL3 is not part of the Intel build yet.
  maya_glm_sycl_sources(_glm_sycl_core core/device.cu core/pinned.cu platform/memory.cpp core/graph.cpp core/weights.cpp
                        core/layout.cpp)
  add_library(glm_sycl_core STATIC EXCLUDE_FROM_ALL ${_glm_sycl_core})
  target_link_libraries(glm_sycl_core PUBLIC maya_plan glm_sycl_base)
  set(_glm_sycl_kernel_names dequant_s2 s2_gemv s_gemv s2_gemv_quads router_top10 router_sigmoid
      quantize_act rope sampler s2_gemv_q8 s2_expert_grouped shared_expert gr gdn glm_hc glm_kda glm_ffn glm_dsa qsa
      elementwise bf16_gemv native_mmvq native_bf16 native_gr_norm native_moe native_gdn native_gr_postops
      native_router native_gdn_preprocess native_qsa native_rope native_ple_postops native_flash_attn
      native_qsa_indexer native_qsa_score ple kv_q8 kv_stream kv_q4 fused_gr cvec qsa_decode_attn qsa_prompt_attn
      fused_gdn dequant_bf16 qsa_select verify_kernels iq_kernels glm_fast glm_batch glm_kv_stream)
  set(_glm_sycl_kernel_files)
  foreach(_k IN LISTS _glm_sycl_kernel_names)
    list(APPEND _glm_sycl_kernel_files kernels/cuda/${_k}.cu)
  endforeach()
  maya_glm_sycl_sources(_glm_sycl_kernels ${_glm_sycl_kernel_files} platform/direct_file.cpp)
  # (EXL3 is not part of the Intel build yet: its entry points answer "not here", src/platform/sycl_glm_exl3_none.cpp)
  add_library(glm_sycl_kernels STATIC EXCLUDE_FROM_ALL ${_glm_sycl_kernels} src/kernels/ngram.cpp
                                                       src/ngram/ple_reader.cpp src/platform/sycl_glm_exl3_none.cpp
                                                       src/platform/sycl_glm_prompt_attn.cpp
                                                       src/platform/sycl_glm_prompt_attn_xmx.cpp
                                                       src/platform/sycl_glm_mv_q4k.cpp
                                                       src/platform/sycl_glm_mv_q6k.cpp
                                                       src/platform/sycl_ds4_mv_q6k.cpp
                                                       src/platform/sycl_glm_hc_wide.cpp
                                                       src/kernels/cuda/glm_v100_stub.cpp)
  # (the prompt attention's Intel form reads the latent rows as the engine's kernel does: the copy's glm_lat8.cuh)
  set_source_files_properties(src/platform/sycl_glm_prompt_attn.cpp PROPERTIES
                              INCLUDE_DIRECTORIES ${_glm_sycl_src}/src/kernels/cuda)
  # (DeepSeek's Q6_K product in the vector API reads the launcher's job header, and its compatibility header for the
  #  door's declaration)
  set_source_files_properties(src/platform/sycl_ds4_mv_q6k.cpp PROPERTIES
                              INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src/ds4;${CMAKE_CURRENT_SOURCE_DIR}/include/maya/sycl_compat/ds4")
  target_link_libraries(glm_sycl_kernels PUBLIC glm_sycl_core maya_artifact)
  # (the prompt attention on the matrix units against its reference and its rate: built by name, as the engines are
  #  - tests/sycl_prompt_attn_parity.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_prompt_attn_parity.cpp")
    add_executable(sycl_prompt_attn_parity EXCLUDE_FROM_ALL tests/sycl_prompt_attn_parity.cpp)
    target_link_libraries(sycl_prompt_attn_parity PRIVATE glm_sycl_kernels)
    set_target_properties(sycl_prompt_attn_parity PROPERTIES CXX_STANDARD 20)
  endif()
  # (mv()'s Q4_K product in the vector API against mv()'s own kernel, bit for bit: built by name, as the engines are
  #  - tests/sycl_mv_q4k_parity.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_mv_q4k_parity.cpp")
    add_executable(sycl_mv_q4k_parity EXCLUDE_FROM_ALL tests/sycl_mv_q4k_parity.cpp)
    target_link_libraries(sycl_mv_q4k_parity PRIVATE glm_sycl_kernels)
    set_target_properties(sycl_mv_q4k_parity PROPERTIES CXX_STANDARD 20)
  endif()
  # (mv()'s Q6_K product in the vector API against mv()'s own kernel, bit for bit: built by name, as the engines are
  #  - tests/sycl_mv_q6k_parity.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_mv_q6k_parity.cpp")
    add_executable(sycl_mv_q6k_parity EXCLUDE_FROM_ALL tests/sycl_mv_q6k_parity.cpp)
    target_link_libraries(sycl_mv_q6k_parity PRIVATE glm_sycl_kernels)
    set_target_properties(sycl_mv_q6k_parity PROPERTIES CXX_STANDARD 20)
  endif()
  # (hc()'s hyper-connections in three wide launches against hc()'s own kernel, bit for bit: built by name, as the
  #  engines are - tests/sycl_hc_wide_parity.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_hc_wide_parity.cpp")
    add_executable(sycl_hc_wide_parity EXCLUDE_FROM_ALL tests/sycl_hc_wide_parity.cpp)
    target_link_libraries(sycl_hc_wide_parity PRIVATE glm_sycl_kernels)
    set_target_properties(sycl_hc_wide_parity PROPERTIES CXX_STANDARD 20)
  endif()
  # (the prompt path's FP16 form of Q5_K against the tree's scalar dequantizer, bit for bit: built by name, as the
  #  engines are - tests/sycl_q5k_f16_parity.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_q5k_f16_parity.cpp")
    add_executable(sycl_q5k_f16_parity EXCLUDE_FROM_ALL tests/sycl_q5k_f16_parity.cpp)
    target_link_libraries(sycl_q5k_f16_parity PRIVATE glm_sycl_engine)
    set_target_properties(sycl_q5k_f16_parity PROPERTIES CXX_STANDARD 20)
  endif()
  # (the prompt's copy stream's records through the CUDA-shaped calls: built by name, as the engines are -
  #  tests/sycl_copy_stream_test.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_copy_stream_test.cpp")
    add_executable(sycl_copy_stream_test EXCLUDE_FROM_ALL tests/sycl_copy_stream_test.cpp)
    target_link_libraries(sycl_copy_stream_test PRIVATE glm_sycl_core)
    set_target_properties(sycl_copy_stream_test PROPERTIES CXX_STANDARD 20)
  endif()
  # (what a running kernel sees of the host's stores and the host of the kernel's: the reads the engine's waits for
  #  the host's answers stand on - built by name, as the engines are; tests/sycl_host_doorbell.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_host_doorbell.cpp")
    add_executable(sycl_host_doorbell EXCLUDE_FROM_ALL tests/sycl_host_doorbell.cpp)
    target_link_libraries(sycl_host_doorbell PRIVATE glm_sycl_base)
    set_target_properties(sycl_host_doorbell PROPERTIES CXX_STANDARD 20)
  endif()
  # (the RAM tier's pages held for the card and the processor lane, taken, read whole by the card and freed - built by
  #  name, as the engines are; tests/sycl_held_memory.cpp needs a GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_held_memory.cpp")
    add_executable(sycl_held_memory EXCLUDE_FROM_ALL tests/sycl_held_memory.cpp)
    target_link_libraries(sycl_held_memory PRIVATE glm_sycl_base)
    set_target_properties(sycl_held_memory PROPERTIES CXX_STANDARD 20)
  endif()
  # (the devices MAYA_GLM_INTEL_DEVICES offers the engine, in one context: a copy and an event's wait from one card to
  #  another - built by name, as the engines are; tests/sycl_two_devices.cpp needs two GPUs named by the setting)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_two_devices.cpp")
    add_executable(sycl_two_devices EXCLUDE_FROM_ALL tests/sycl_two_devices.cpp)
    target_link_libraries(sycl_two_devices PRIVATE glm_sycl_base)
    set_target_properties(sycl_two_devices PROPERTIES CXX_STANDARD 20)
  endif()
  maya_glm_sycl_sources(_glm_sycl_engine core/layer.cpp core/session.cpp core/expert_source.cpp
                        core/remote_experts.cpp core/glm_helper_link.cpp core/expert_cache.cpp core/native_head.cpp
                        core/native_dense.cpp core/verify.cpp core/mtp.cpp core/glm_model.cu core/glm_fast_path.cu
                        core/glm_prefill.cu core/glm_multi.cu core/glm_rows.cu core/glm_window.cu core/glm_dflash.cu
                        core/glm_mtp.cu core/glm_mtp_rows.cu core/glm_ablate.cu core/glm_tp.cu
                        # (what cmake/glm_dsa.d adds to maya_engine on a GPU build)
                        core/glm_residual.cu core/glm_dsa_fast.cu core/glm_dsa_fast_plan.cpp core/glm_dsa_ref.cu
                        core/glm_dsa_ref_host.cpp core/glm_dsa_split.cpp core/glm_dsa_cpu_fast_twin.cpp
                        core/glm_state_layout.cpp core/glm_state_bind.cpp core/glm_dsa_mixer.cu
                        core/glm_tier_plan.cpp core/glm_tier_lane.cpp core/glm_tier_numa.cu
                        core/glm_dsa_prompt_plan.cpp core/glm_prefill_dsa.cu core/glm_dsa_cpu_volta_twin.cpp
                        core/glm_dsa_spec.cpp core/glm_dsa_prefill_stream_plan.cpp core/glm_dsa_prefill_share.cpp
                        core/glm_dsa_prefill_stream.cpp core/glm_pool_classes.cpp core/glm_prompt_cache.cpp
                        core/glm_ngram_draft.cpp core/glm_prompt_cache_engine.cpp core/glm_prompt_cache_model.cu
                        core/glm_guards_host.cpp core/glm_mtp_state.cpp core/glm_heat_evict.cpp
                        core/glm_mtp_state_model.cu core/glm_maya_sync.cpp core/glm_req_knobs.cpp
                        core/glm_warm_seq.cpp core/glm_warm_seq_model.cu
                        kernels/cuda/glmd_fast.cu kernels/cuda/glmd_mixer.cu kernels/cuda/glmd_batch.cu
                        kernels/cuda/glmd_volta_mla.cu kernels/cuda/glmd_volta_idx.cu kernels/cuda/glmd_graph.cu
                        kernels/cuda/glmd_dec.cu kernels/cuda/glmd_guards.cu
                        # (cmake/glm_dsa.cmake's own lists)
                        kernels/cuda/glmd_stub.cu kernels/cuda/glmd_ref.cu core/glm_dsa_cpu_ref.cpp
                        core/glm_dsa_geometry.cpp core/glm_geometry_check.cpp)
  # (the batched prompt path multiplies its experts by the FP16 route on Intel, src/platform/sycl_glm_prompt_f16.cpp, or
  # by 8-bit tile products when asked: src/platform/sycl_glm_prompt_q8.cpp)
  add_library(glm_sycl_engine STATIC EXCLUDE_FROM_ALL ${_glm_sycl_engine} src/platform/sycl_glm_prompt_f16.cpp
              src/platform/sycl_glm_prompt_q8.cpp)
  if(WIN32)
    target_link_libraries(glm_sycl_engine PRIVATE dxgi)
  endif()
  target_link_libraries(glm_sycl_engine PUBLIC glm_sycl_core glm_sycl_kernels maya_kernels_cpu)
  maya_glm_sycl_sources(_glm_sycl_prefill prefill/gemm.cu prefill/kernels.cu prefill/prefill.cpp)
  add_library(glm_sycl_prefill STATIC EXCLUDE_FROM_ALL ${_glm_sycl_prefill})
  target_link_libraries(glm_sycl_prefill PUBLIC glm_sycl_engine)
  # (s2_gemv_fast.cu is not in the list: its code table is filled at run time in constant memory - no Intel form yet)
  foreach(_t glm_sycl_layer glm_sycl_core glm_sycl_kernels glm_sycl_engine glm_sycl_prefill)
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 20)
    # (first on the list, before the folders the other libraries bring: the GLM headers and the copy's)
    target_include_directories(${_t} BEFORE PRIVATE include/maya/sycl_compat/glm ${_glm_sycl_src}/include)
  endforeach()
  maya_glm_sycl_sources(_glm_sycl_model_test core/glm_model_test.cpp)
  add_executable(glm_model_test EXCLUDE_FROM_ALL ${_glm_sycl_model_test})
  target_link_libraries(glm_model_test PRIVATE glm_sycl_engine glm_sycl_prefill)
  set_target_properties(glm_model_test PROPERTIES CXX_STANDARD 20)
  # step 3: the program itself
  maya_glm_sycl_sources(_glm_sycl_maya program/generate.cpp)
  add_executable(maya EXCLUDE_FROM_ALL ${_glm_sycl_maya})
  target_include_directories(maya BEFORE PRIVATE include/maya/sycl_compat/glm ${_glm_sycl_src}/include)
  target_link_libraries(maya PRIVATE glm_sycl_engine glm_sycl_prefill maya_spec)
  set_target_properties(maya PROPERTIES CXX_STANDARD 20)
  # (the setup builds this engine by name alone: without the dependency nothing builds libmaya-onemkl.so beside it, and
  #  the engine runs the compat layer's own kernels - never oneMKL's)
  if(TARGET maya-onemkl)
    add_dependencies(maya maya-onemkl)
  endif()
  # The GLM engine has over a thousand kernels: split into a device image a kernel (the build's default: the driver
  # compiles only what a run uses) the link's split step alone takes more than an hour.  per_source makes an image a
  # source file - a link of minutes, and the driver compiles a file's kernels together at the first use of one.
  set(MAYA_SYCL_GLM_SPLIT "per_source" CACHE STRING "Intel GPUs, the GLM engine: device images per_source or per_kernel")
  foreach(_t glm_model_test maya)
    # (as a link item: after the runtime target's own split option on the link line - the last one is taken)
    target_link_libraries(${_t} PRIVATE "-fsycl-device-code-split=${MAYA_SYCL_GLM_SPLIT}")
  endforeach()
  # ---- Hy4-Flash's engine (`maya-hy4`) on Intel: its GPU sources (src/hy4, and src/ds4's ds4_iq / ds4_lt it runs on)
  # through the same pass into the same copy; its CPU lane (hy4_lane.cpp, ds4_iq_cpu.cpp, ds4_gguf_cpu.cpp) from the
  # sources as they are, as maya-ik2's Intel build takes it.  One GPU; not in `all` yet.
  # (src/hy4 whole; of src/ds4 the two GPU files maya-hy4 builds and the headers beside them)
  file(GLOB _hy4_sycl_ds4 RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} src/ds4/*.h src/ds4/*.hpp src/ds4/*.cuh src/ds4/*.inc)
  set(_hy4_sycl_in src/hy4 src/ds4/ds4_iq.cu src/ds4/ds4_lt.cu ${_hy4_sycl_ds4})
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/intel_src_pass.py
                          --root ${CMAKE_CURRENT_SOURCE_DIR} --out ${_glm_sycl_src} ${_hy4_sycl_in}
                  RESULT_VARIABLE _hy4_sycl_pass)
  if(NOT _hy4_sycl_pass EQUAL 0)
    message(FATAL_ERROR "Intel GPUs: tools/intel_src_pass.py failed on maya-hy4's sources")
  endif()
  file(GLOB _hy4_sycl_dep ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4/*)
  list(TRANSFORM _hy4_sycl_in PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_sycl_dep} ${_hy4_sycl_in})
  maya_glm_sycl_sources(_hy4_sycl_gpu hy4/hy4_main.cpp hy4/hy4_model.cu hy4/hy4_vision.cu hy4/hy4_kernels.cu
                        hy4/hy4_tp.cpp ds4/ds4_iq.cu ds4/ds4_lt.cu)
  # (the CPU lane's files as maya-ik2's Intel build compiles them: no GPU header in front;
  #  src/platform/memory.cpp provides maya::platform::lock_resident for --pin-experts/--pin-engram)
  add_library(hy4_sycl_cpu OBJECT EXCLUDE_FROM_ALL src/hy4/hy4_lane.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp
              src/platform/memory.cpp)
  target_include_directories(hy4_sycl_cpu PRIVATE include src/hy4 src/mm3 third_party/ggml)
  target_link_libraries(hy4_sycl_cpu PRIVATE maya_sycl_runtime maya_kernels_cpu)
  target_compile_definitions(hy4_sycl_cpu PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  set_target_properties(hy4_sycl_cpu PROPERTIES CXX_STANDARD 20)
  # (the CPU lane kernels' build: a hash of their sources, as the NVIDIA / AMD build names it - maya-hy4 remembers per
  #  PC whether its 4-bit expert copies pay by this too, and its route key reads "unknown" without it)
  file(GLOB _hy4_sycl_lane src/hy4/hy4_lane.cpp src/hy4/hy4_lane.hpp src/hy4/hy4_lane_wave.hpp src/ds4/ds4_iq_cpu.* src/ds4/ds4_iq512_kern.inc
       src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc include/maya/kernels/cpu/iq*.hpp)
  list(SORT _hy4_sycl_lane)
  set(_hy4_sycl_lane_sum "")
  foreach(_f IN LISTS _hy4_sycl_lane)
    file(MD5 "${_f}" _h)
    string(APPEND _hy4_sycl_lane_sum "${_h}")
  endforeach()
  string(MD5 _hy4_sycl_lane_sum "${_hy4_sycl_lane_sum}")
  string(SUBSTRING "${_hy4_sycl_lane_sum}" 0 12 _hy4_sycl_lane_sum)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_sycl_lane})
  target_compile_definitions(hy4_sycl_cpu PRIVATE HY4_LANE_KERNELS=k${_hy4_sycl_lane_sum})
  # (MAYA_HY4_SYCL_TARGETS, e.g. "intel_gpu_bmg_g21" or "spir64,intel_gpu_bmg_g21": maya-hy4's kernels compiled ahead
  #  of time for those Arc chips too - no driver JIT compile at first answer; empty: SPIR-V only, JIT at run time)
  set(MAYA_HY4_SYCL_TARGETS "" CACHE STRING "Intel GPUs, maya-hy4: -fsycl-targets (empty = spir64, JIT)")
  add_executable(maya-hy4 EXCLUDE_FROM_ALL ${_hy4_sycl_gpu} $<TARGET_OBJECTS:hy4_sycl_cpu>)
  # (the copy's headers and the Intel headers first; include/maya/sycl_compat/hy4/maya_hy4_sycl.h in front of every
  #  source: the GLM engine's Intel header and what maya-hy4 needs beyond it)
  target_include_directories(maya-hy4 BEFORE PRIVATE include/maya/sycl_compat/hy4 include/maya/sycl_compat/glm
                                                     ${_glm_sycl_src}/include)
  target_include_directories(maya-hy4 PRIVATE include src/hy4 src/mm3 third_party/ggml)
  target_compile_definitions(maya-hy4 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_SYCL_DYN_SHARED_BYTES=40960)
  if(MSVC)
    target_compile_options(maya-hy4 PRIVATE /FImaya_hy4_sycl.h)
  else()
    target_compile_options(maya-hy4 PRIVATE -include maya_hy4_sycl.h)
  endif()
  target_link_libraries(maya-hy4 PRIVATE maya_sycl_runtime maya_kernels_cpu maya_spec Threads::Threads
                                         "-fsycl-device-code-split=${MAYA_SYCL_GLM_SPLIT}")
  if(MAYA_HY4_SYCL_TARGETS)
    target_compile_options(maya-hy4 PRIVATE -fsycl-targets=${MAYA_HY4_SYCL_TARGETS})
    target_link_options(maya-hy4 PRIVATE -fsycl-targets=${MAYA_HY4_SYCL_TARGETS})
    string(REPLACE "," ";" _hy4_aot_list "${MAYA_HY4_SYCL_TARGETS}")
    foreach(_t IN LISTS _hy4_aot_list)
      if(NOT _t STREQUAL "spir64")
        target_link_options(maya-hy4 PRIVATE
                            "SHELL:-Xsycl-target-backend=${_t} \"-options -cl-fp32-correctly-rounded-divide-sqrt\"")
      endif()
    endforeach()
  endif()
  if(WIN32)
    target_link_libraries(maya-hy4 PRIVATE dxgi)
  endif()
  if(TARGET maya-onemkl)
    add_dependencies(maya-hy4 maya-onemkl)
  endif()
  set_target_properties(maya-hy4 PROPERTIES CXX_STANDARD 20)
  # maya-hy4's kernel tests (no model: the kernels against their own references; the CUDA build's tests, read as C++)
  maya_glm_sycl_sources(_hy4_sycl_k hy4/hy4_kernels.cu)
  maya_glm_sycl_sources(_hy4_sycl_iq ds4/ds4_iq.cu)
  set(_hy4_sycl_tests tests/hy4_kernels_test.cu tests/hy4_experts_test.cu tests/hy4_ablate_test.cu)
  set_source_files_properties(${_hy4_sycl_tests} PROPERTIES LANGUAGE CXX)
  if(MSVC)
    set_source_files_properties(${_hy4_sycl_tests} PROPERTIES COMPILE_OPTIONS "/TP")
  else()
    set_source_files_properties(${_hy4_sycl_tests} PROPERTIES COMPILE_OPTIONS "-xc++")
  endif()
  add_executable(hy4_kernels_test EXCLUDE_FROM_ALL tests/hy4_kernels_test.cu ${_hy4_sycl_k})
  add_executable(hy4_ablate_test EXCLUDE_FROM_ALL tests/hy4_ablate_test.cu ${_hy4_sycl_k})
  add_executable(hy4_experts_test EXCLUDE_FROM_ALL tests/hy4_experts_test.cu ${_hy4_sycl_k} ${_hy4_sycl_iq}
                                  $<TARGET_OBJECTS:hy4_sycl_cpu>)
  foreach(_t hy4_kernels_test hy4_ablate_test hy4_experts_test)
    target_include_directories(${_t} BEFORE PRIVATE include/maya/sycl_compat/hy4 include/maya/sycl_compat/glm
                                                    ${_glm_sycl_src}/include)
    target_include_directories(${_t} PRIVATE include src/hy4 src/mm3 third_party/ggml)
    target_compile_definitions(${_t} PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_SYCL_DYN_SHARED_BYTES=40960
                                           MAYA_HY4_SYCL_LEGACY_SYNC)
    if(MSVC)
      target_compile_options(${_t} PRIVATE /FImaya_hy4_sycl.h)
    else()
      target_compile_options(${_t} PRIVATE -include maya_hy4_sycl.h)
    endif()
    target_link_libraries(${_t} PRIVATE maya_sycl_runtime maya_kernels_cpu Threads::Threads
                                        "-fsycl-device-code-split=${MAYA_SYCL_GLM_SPLIT}")
    if(MAYA_HY4_SYCL_TARGETS)
      target_compile_options(${_t} PRIVATE -fsycl-targets=${MAYA_HY4_SYCL_TARGETS})
      target_link_options(${_t} PRIVATE -fsycl-targets=${MAYA_HY4_SYCL_TARGETS})
      string(REPLACE "," ";" _hy4_aot_list "${MAYA_HY4_SYCL_TARGETS}")
      foreach(_aot IN LISTS _hy4_aot_list)
        if(NOT _aot STREQUAL "spir64")
          target_link_options(${_t} PRIVATE
                              "SHELL:-Xsycl-target-backend=${_aot} \"-options -cl-fp32-correctly-rounded-divide-sqrt\"")
        endif()
      endforeach()
    endif()
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 20)
  endforeach()
  # ---- DeepSeek-V4.1-Flash's engine (`maya-ds4`) on Intel: src/ds4 whole through the same pass into the same copy
  # (its GPU files; the CPU lane and the other host files from the sources as they are), the EXL3 kernels from the GLM
  # copy above (src/kernels/cuda/exl3*.cu: the GLM Intel build leaves them out, maya-ds4 runs them), the sampler and
  # the decode window's grouping from the GLM engine's Intel kernels.  One GPU; not in `all`.
  file(GLOB _ds4_sycl_in RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} src/ds4/*.cu)
  list(REMOVE_ITEM _ds4_sycl_in "src/ds4/ds4_fitq.cu" "src/ds4/ds4_sm120a.cu")
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/intel_src_pass.py
                          --root ${CMAKE_CURRENT_SOURCE_DIR} --out ${_glm_sycl_src} ${_ds4_sycl_in}
                  RESULT_VARIABLE _ds4_sycl_pass)
  if(NOT _ds4_sycl_pass EQUAL 0)
    message(FATAL_ERROR "Intel GPUs: tools/intel_src_pass.py failed on maya-ds4's sources")
  endif()
  file(GLOB _ds4_sycl_dep ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4/*)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_ds4_sycl_dep})
  # (the tests' copies too: their kernels and launches the CUDA way, as the engine's)
  # (a glob of the names: a source tree without its tests gets the engine alone)
  file(GLOB _ds4_sycl_tests RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} tests/ds4_gguf_test.cu tests/exl3_test.cu
       tests/ds4_route_count_test.cu tests/ds4_multi_attn_test.cu tests/ds4_topk_order.cu)
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/intel_src_pass.py
                          --root ${CMAKE_CURRENT_SOURCE_DIR} --out ${_glm_sycl_src} ${_ds4_sycl_tests}
                  RESULT_VARIABLE _ds4_sycl_pass)
  if(NOT _ds4_sycl_pass EQUAL 0)
    message(FATAL_ERROR "Intel GPUs: tools/intel_src_pass.py failed on maya-ds4's tests")
  endif()
  list(TRANSFORM _ds4_sycl_tests PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/ OUTPUT_VARIABLE _ds4_sycl_tdep)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_ds4_sycl_tdep})
  # (the host files: no GPU header in front - the CPU lane's rows and DS4_LANE_PARITY's rows as the other builds
  #  compile them; the pack reader, the host all-reduce, the pool's network part)
  add_library(ds4_sycl_cpu OBJECT EXCLUDE_FROM_ALL src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp
              src/ds4/ds4_fitq_cpu.cpp src/ds4/ds4_lane_parity.cpp src/ds4/ds4_host_ar.cpp src/ds4/ds4_packinfo.cpp
              src/ds4/ds4_part_net.cpp)
  target_include_directories(ds4_sycl_cpu PRIVATE include src/ds4 third_party/ggml ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_link_libraries(ds4_sycl_cpu PRIVATE maya_sycl_runtime maya_kernels_cpu)
  set_target_properties(ds4_sycl_cpu PROPERTIES CXX_STANDARD 20)
  if(MSVC)
    set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
  else()
    set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  # (the commit and the release `maya-ds4 --version` names: cmake/build_id.cmake, as the NVIDIA / AMD build)
  set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version's build id (empty: git's commit, or the BUILD_ID file)")
  add_custom_target(maya_build_id
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h
    VERBATIM)
  add_dependencies(ds4_sycl_cpu maya_build_id)
  # (every GPU source: the copy's headers and the Intel headers first, include/maya/sycl_compat/ds4/maya_ds4_sycl.h in
  #  front - the GLM engine's Intel header and what maya-ds4 needs beyond it; no peer all-reduce on Intel, one GPU:
  #  the directory's DS4_CUDA_PEER_AR=1 taken away, so every "AMD or the CUDA peer all-reduce" condition reads false in
  #  the copy - tools/intel_src_pass.py KEEP_AMD)
  add_library(ds4_sycl_base INTERFACE)
  target_include_directories(ds4_sycl_base BEFORE INTERFACE include/maya/sycl_compat/ds4 include/maya/sycl_compat/glm
                                                            ${_glm_sycl_src}/include)
  target_include_directories(ds4_sycl_base INTERFACE include src/ds4 src/kernels/cuda third_party/ggml
                                                     ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_compile_definitions(ds4_sycl_base INTERFACE MAYA_SYCL_DYN_SHARED_BYTES=40960)
  # (no strict aliasing: the kernels read a 16-byte load's bytes as halves / BF16 words through a cast, as CUDA code
  #  does - with type-based aliasing on, the device compiler may read them before the load lands)
  if(MSVC)
    target_compile_options(ds4_sycl_base INTERFACE /FImaya_ds4_sycl.h /UDS4_CUDA_PEER_AR /clang:-fno-strict-aliasing)
  else()
    target_compile_options(ds4_sycl_base INTERFACE "SHELL:-include maya_ds4_sycl.h" -UDS4_CUDA_PEER_AR -fno-strict-aliasing)
  endif()
  target_link_libraries(ds4_sycl_base INTERFACE maya_sycl_runtime maya_kernels_cpu Threads::Threads)
  if(WIN32 AND MAYA_CPU_X86 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    # Windows icx can omit the runtime for ds4_host_ar's __builtin_cpu_supports
    # when linking with -fsycl. Use the builtins from the selected compiler.
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /nologo -print-resource-dir
                    OUTPUT_VARIABLE _ds4_resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE _ds4_resource_rc)
    file(TO_CMAKE_PATH "${_ds4_resource_dir}" _ds4_resource_dir)
    set(_ds4_builtins "${_ds4_resource_dir}/lib/windows/clang_rt.builtins-x86_64.lib")
    if(_ds4_resource_rc EQUAL 0 AND EXISTS "${_ds4_builtins}")
      target_link_libraries(ds4_sycl_base INTERFACE "${_ds4_builtins}")
    endif()
  endif()
  # (MAYA_DS4_SYCL_TARGETS, e.g. "spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10": maya-ds4's kernels compiled ahead of time for
  #  those Arc chips too - no driver compile at the first answer; empty: SPIR-V only, compiled by the driver at run time)
  set(MAYA_DS4_SYCL_TARGETS "" CACHE STRING "Intel GPUs, maya-ds4: -fsycl-targets (empty = spir64, JIT)")
  if(MAYA_DS4_SYCL_TARGETS)
    target_compile_options(ds4_sycl_base INTERFACE -fsycl-targets=${MAYA_DS4_SYCL_TARGETS})
    target_link_options(ds4_sycl_base INTERFACE -fsycl-targets=${MAYA_DS4_SYCL_TARGETS})
    string(REPLACE "," ";" _ds4_aot_list "${MAYA_DS4_SYCL_TARGETS}")
    foreach(_t IN LISTS _ds4_aot_list)   # (each Arc target: IEEE division and square root, as the JIT's spir64 above)
      if(NOT _t STREQUAL "spir64")
        target_link_options(ds4_sycl_base INTERFACE
                            "SHELL:-Xsycl-target-backend=${_t} \"-options -cl-fp32-correctly-rounded-divide-sqrt\"")
      endif()
    endforeach()
  endif()
  # (the kernel files the engine and its tests share)
  maya_glm_sycl_sources(_ds4_sycl_k ds4/ds4_kernels.cu ds4/ds4_gguf.cu ds4/ds4_iq.cu ds4/ds4_lt.cu
                        kernels/cuda/exl3.cu kernels/cuda/exl3_legacy.cu)
  add_library(ds4_sycl_kern OBJECT EXCLUDE_FROM_ALL ${_ds4_sycl_k})
  target_link_libraries(ds4_sycl_kern PRIVATE ds4_sycl_base)
  maya_glm_sycl_sources(_ds4_sycl_eng ds4/ds4_model.cu ds4/ds4_vision.cu)
  # (the main program reads CUDA's runtime header: built as the GPU sources, from the source as it is - no launch in it)
  add_executable(maya-ds4 EXCLUDE_FROM_ALL ${_ds4_sycl_eng} src/ds4/ds4_main.cpp src/ds4/ds4_fitq_stub.cpp
                                           $<TARGET_OBJECTS:ds4_sycl_kern> $<TARGET_OBJECTS:ds4_sycl_cpu>)
  add_dependencies(maya-ds4 maya_build_id)
  target_link_libraries(maya-ds4 PRIVATE ds4_sycl_base glm_sycl_kernels maya_spec)
  if(MAYA_DS4_SYCL_TARGETS)
    # (ahead of time: the two GLM kernel files maya-ds4 calls - its sampler and glm_fast's window grouping - compiled for
    #  the same targets here, so no kernel of maya-ds4 is left to the driver's run-time compile; their objects come
    #  before glm_sycl_kernels' own, which are then not pulled from it)
    maya_glm_sycl_sources(_ds4_glm_aot kernels/cuda/sampler.cu kernels/cuda/glm_fast.cu)
    add_library(ds4_sycl_glm_aot OBJECT EXCLUDE_FROM_ALL ${_ds4_glm_aot})
    target_link_libraries(ds4_sycl_glm_aot PRIVATE glm_sycl_core maya_artifact)
    set_target_properties(ds4_sycl_glm_aot PROPERTIES CXX_STANDARD 20)
    target_include_directories(ds4_sycl_glm_aot BEFORE PRIVATE include/maya/sycl_compat/glm ${_glm_sycl_src}/include)
    target_compile_options(ds4_sycl_glm_aot PRIVATE -fsycl-targets=${MAYA_DS4_SYCL_TARGETS}
                                                   "-fsycl-device-code-split=${MAYA_SYCL_GLM_SPLIT}")
    target_sources(maya-ds4 PRIVATE $<TARGET_OBJECTS:ds4_sycl_glm_aot>)
  endif()
  if(WIN32)
    target_link_libraries(maya-ds4 PRIVATE dxgi)
  endif()
  if(TARGET maya-onemkl)
    add_dependencies(maya-ds4 maya-onemkl)
  endif()
  # maya-ds4's kernel tests (no model: the GGUF / EXL3 kernels against their CPU references, the routes' count, the
  # multi attention - the CUDA build's tests, from the copy)
  set(_ds4_sycl_tnames ${_ds4_sycl_tests})
  list(TRANSFORM _ds4_sycl_tnames REPLACE "^tests/(.*)\\.cu$" "\\1")
  foreach(_t IN LISTS _ds4_sycl_tnames)
    set(_ds4_sycl_tsrc ${_glm_sycl_src}/tests/${_t}.cu)
    set_source_files_properties(${_ds4_sycl_tsrc} PROPERTIES LANGUAGE CXX GENERATED TRUE
                                COMPILE_OPTIONS "$<IF:$<BOOL:${MSVC}>,/TP,-xc++>")
    if(_t STREQUAL "ds4_topk_order")
      add_executable(${_t} EXCLUDE_FROM_ALL ${_ds4_sycl_tsrc} ${_glm_sycl_src}/src/ds4/ds4_kernels.cu
                                            $<TARGET_OBJECTS:ds4_sycl_cpu>)
      target_link_libraries(${_t} PRIVATE ds4_sycl_base)
    else()
      add_executable(${_t} EXCLUDE_FROM_ALL ${_ds4_sycl_tsrc} $<TARGET_OBJECTS:ds4_sycl_kern> $<TARGET_OBJECTS:ds4_sycl_cpu>)
      target_link_libraries(${_t} PRIVATE ds4_sycl_base glm_sycl_kernels)
    endif()
    add_dependencies(${_t} maya_build_id)
    target_compile_definitions(${_t} PRIVATE MAYA_DS4_SYCL_LEGACY_SYNC)
  endforeach()
  if(TARGET ds4_multi_attn_test)
    target_compile_definitions(ds4_multi_attn_test PRIVATE MAYA_DS4_SYCL_UNDEF_DLGS)
  endif()
  foreach(_t maya-ds4 ${_ds4_sycl_tnames})
    target_link_libraries(${_t} PRIVATE "-fsycl-device-code-split=${MAYA_SYCL_GLM_SPLIT}")
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 20)
  endforeach()
  set_target_properties(ds4_sycl_kern PROPERTIES CXX_STANDARD 20)
endif()

if(MAYA_ENABLE_CUDA)
  # The default has to be set BEFORE enable_language(CUDA): that call fills CMAKE_CUDA_ARCHITECTURES with nvcc's own
  # default (sm_75 on CUDA 13) when it is unset, so a check after it never fires. A plain `cmake -S . -B build`
  # then built for sm_75 without a word, and on an RTX 3090 (sm_86) that build loaded and answered short chats but
  # gave wrong answers past a couple of thousand tokens of context.
  # The default is `native`: the GPUs of the building PC (cards below compute capability 6.0 are left out below).
  # A named architecture or a CUDAARCHS environment variable (CMake's own way, read by enable_language) is kept.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  # "native" builds for every GPU in the PC that CUDA_VISIBLE_DEVICES leaves visible - at configure time and again at
  # build time (nvcc -arch=native), so a display card beside the GPUs (a Quadro P400 or a GTX 1060 next to V100s, sm_61)
  # was compiled for too and could stop the build (#56). It becomes the list of those cards' own architectures here:
  # below sm_60 is left out, and so is Pascal when a Volta or newer card is there (a Pascal-only PC keeps it:
  # experimental); none left is an error that says why. The cache keeps "native", so a later configure looks again.
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_found)
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(_base MATCHES "^[0-9]+$")
        list(APPEND _found "${_base}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _found)
    set(_volta OFF)
    foreach(_base IN LISTS _found)
      if(NOT _base LESS 70)
        set(_volta ON)
      endif()
    endforeach()
    set(_kept)
    set(_left)
    foreach(_base IN LISTS _found)
      if(_base LESS 60 OR (_volta AND _base LESS 70))
        list(APPEND _left "sm_${_base}")
      else()
        list(APPEND _kept "${_base}")
      endif()
    endforeach()
    if(NOT _kept)
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES=native, but none of this PC's GPUs (${CMAKE_CUDA_ARCHITECTURES_NATIVE}) is one Maya "
        "builds for (compute capability 6.0 or newer): name the architecture, e.g. -DCMAKE_CUDA_ARCHITECTURES=70.")
    endif()
    if(_left)
      list(JOIN _left ", " _left_s)
      message(STATUS "Maya: CMAKE_CUDA_ARCHITECTURES=native left out ${_left_s} (a display card beside the GPUs)")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_kept}")
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Developed on sm_120 (RTX 50) and Volta (sm_70: GLM, maya-ds4 and maya-mm3 run on V100s); GLM also builds for
    # Pascal (sm_6x, experimental - maya.py's MIN_CC).  Below sm_60 is refused.  maya-mm3 is built for sm_70 and
    # newer only (its kernels take more than Pascal's 4 KB of parameters: _mm3_archs below).
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR
        "Maya needs an NVIDIA GPU of compute capability 6.0 or newer (Pascal experimental, Volta / V100 and the "
        "RTX 20 / 30 / 40 / 50 series), but CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.")
    endif()
  endforeach()
  message(STATUS "Maya: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # Pascal (sm_6x - a "native" build on a Tesla P40, as maya.py's arch_setting() asks for below sm_75): GP102 / GP104
  # cache global loads in L2 only unless the code is compiled to cache them in L1 as well, and the decode's GEMVs - many
  # small loads of weights, scales and the q8_1 activations every warp of a block reads - starve there (Maya-L's Q6_K
  # dense GEMV ran at a quarter of a P40's bandwidth or less).  -dlcm=ca caches them in L1, as Volta and newer do by
  # default: two P40s, decode 9.7 -> 16.9 tok/s with Maya-L and 9.4 -> 28.0 with Maya-S24, the same answers (#212).
  # A build for sm_70 and newer only is unchanged.
  set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_maya_archs MATCHES "native")
    set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^6[0-9]$")
      string(APPEND CMAKE_CUDA_FLAGS " -Xptxas -dlcm=ca")
      message(STATUS "Maya: Pascal (sm_${_base}): global loads cached in L1 (-Xptxas -dlcm=ca)")
      break()
    endif()
  endforeach()
  # CMake links CUDA code with the static runtime (CMAKE_CUDA_RUNTIME_LIBRARY's default); on Windows the same runtime
  # must be named here too - MSVC's linker refuses cudart_static.lib and cudart.lib (the DLL's) in one program,
  # where Linux's takes the first of the duplicates
  if(WIN32)
    set(_maya_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_maya_gpu_runtime_target CUDA::cudart)
  endif()
  set(_maya_gpu_blas_target CUDA::cublas CUDA::cublasLt)
  set(_maya_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(MAYA_ENABLE_HIP)
  set(_maya_gpu_runtime_target maya_hip_runtime)
  set(_maya_gpu_blas_target roc::hipblas)
  set(_maya_gpu_include_directories ${MAYA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(maya_warnings INTERFACE)
target_compile_options(maya_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(MAYA_WERROR)
  target_compile_options(maya_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- maya_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(maya_artifact INTERFACE)
target_include_directories(maya_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_artifact INTERFACE maya_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE maya_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE maya_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE MAYA_DEQUANT_SELFTEST)
if(MAYA_BUILD_TESTS)
  add_executable(ds4_embedding_f16_test tests/ds4_embedding_f16_test.cpp)
  target_include_directories(ds4_embedding_f16_test PRIVATE src/ds4)
  target_link_libraries(ds4_embedding_f16_test PRIVATE maya_warnings)
  add_test(NAME ds4_embedding_f16_test COMMAND ds4_embedding_f16_test)
  add_executable(exl3_hip_scalar_policy_test tests/exl3_hip_scalar_policy_test.cpp)
  add_test(NAME exl3_hip_scalar_policy_test COMMAND exl3_hip_scalar_policy_test)
  # Unit test for GLM link-mode helper health tracking and fault injection (CPU only)
  add_executable(glm_helper_health_test tests/glm_helper_health_test.cpp)
  add_test(NAME glm_helper_health_test COMMAND glm_helper_health_test)
  add_executable(ds4_path_policy_test tests/ds4_path_policy_test.cpp)
  add_test(NAME ds4_path_policy_test COMMAND ds4_path_policy_test)
  add_executable(ds4_tp_kind_test tests/ds4_tp_kind_test.cpp)
  add_test(NAME ds4_tp_kind_test COMMAND ds4_tp_kind_test)
  add_executable(ds4_draft_placement_test tests/ds4_draft_placement_test.cpp)
  add_test(NAME ds4_draft_placement_test COMMAND ds4_draft_placement_test)
  add_executable(ds4_draft_vram_test tests/ds4_draft_vram_test.cpp)
  target_link_libraries(ds4_draft_vram_test PRIVATE maya_warnings)
  add_test(NAME ds4_draft_vram_test COMMAND ds4_draft_vram_test)
  add_executable(ds4_markov_q8_rule_test tests/ds4_markov_q8_rule_test.cpp)
  target_link_libraries(ds4_markov_q8_rule_test PRIVATE maya_warnings)
  add_test(NAME ds4_markov_q8_rule_test COMMAND ds4_markov_q8_rule_test)
  add_executable(ds4_rhelper_shm_test tests/ds4_rhelper_shm_test.cpp)
  target_link_libraries(ds4_rhelper_shm_test PRIVATE maya_warnings)
  if(UNIX AND NOT APPLE)
    target_link_libraries(ds4_rhelper_shm_test PRIVATE rt)
  endif()
  add_test(NAME ds4_rhelper_shm_test COMMAND ds4_rhelper_shm_test)
  add_executable(ds4_prefill_stats_test tests/ds4_prefill_stats_test.cpp)
  add_test(NAME ds4_prefill_stats_test COMMAND ds4_prefill_stats_test)
  # DeepSeek's FLy approximate verification rule: the deferral, its guard and its settings (src/ds4/ds4_fly.hpp; no GPU)
  add_executable(ds4_fly_test tests/ds4_fly_test.cpp)
  target_include_directories(ds4_fly_test PRIVATE src/ds4)
  add_test(NAME ds4_fly_test COMMAND ds4_fly_test)
  # maya-ds4's CPU worker pool: every job once, one caller and two at once (src/ds4/ds4_pool.hpp; no GPU)
  add_executable(ds4_pool_test tests/ds4_pool_test.cpp)
  target_include_directories(ds4_pool_test PRIVATE include)
  target_link_libraries(ds4_pool_test PRIVATE Threads::Threads)
  add_test(NAME ds4_pool_test COMMAND ds4_pool_test 5000)
  # maya-ds4's chunk all-reduce scratch sizing and group-wide MoE slab-AR agreement (src/ds4/ds4_ar_plan.hpp; no GPU)
  add_executable(ds4_ar_plan_test tests/ds4_ar_plan_test.cpp)
  add_test(NAME ds4_ar_plan_test COMMAND ds4_ar_plan_test)
  # maya-ds4's hybrid CPU prefill + HostReducer yield, error wakeup, and next-run reset state machine (no GPU)
  add_executable(ds4_cpu_prefill_state_test tests/ds4_cpu_prefill_state_test.cpp)
  target_link_libraries(ds4_cpu_prefill_state_test PRIVATE Threads::Threads)
  add_test(NAME ds4_cpu_prefill_state_test COMMAND ds4_cpu_prefill_state_test)
  # maya-ds4's MAYA_DS4_LANE_WAVE=1 small-ne row-block wave balancer (src/ds4/ds4_lane_wave.hpp; no GPU)
  add_executable(ds4_lane_wave_test tests/ds4_lane_wave_test.cpp)
  add_test(NAME ds4_lane_wave_test COMMAND ds4_lane_wave_test)
  # maya-ds4's mv_any dispatch: mixed EXL3 and dense batches launch each kernel with its jobs (src/ds4/ds4_mv_any.hpp;
  # no GPU)
  add_executable(ds4_mv_any_test tests/ds4_mv_any_test.cpp)
  add_test(NAME ds4_mv_any_test COMMAND ds4_mv_any_test)
  # maya-ds4's CPU-lane IQ activation quantization mode and block slicing (src/ds4/ds4_lane_quant.hpp; no GPU)
  add_executable(ds4_lane_quant_test tests/ds4_lane_quant_test.cpp)
  add_test(NAME ds4_lane_quant_test COMMAND ds4_lane_quant_test)
  # maya-ds4's MAYA_DS4_INDEX_TC_MIN_N key-row threshold policy (src/ds4/ds4_index_tc_policy.hpp; no GPU)
  add_executable(ds4_index_tc_policy_test tests/ds4_index_tc_policy_test.cpp)
  add_test(NAME ds4_index_tc_policy_test COMMAND ds4_index_tc_policy_test)
  # maya-ds4's multi-GPU YOCO split-chunk remote KV/index staging and DS4_YOCO_CONE opt-in guard (no GPU)
  add_executable(ds4_yoco_plan_test tests/ds4_yoco_plan_test.cpp)
  target_link_libraries(ds4_yoco_plan_test PRIVATE maya_warnings)
  add_test(NAME ds4_yoco_plan_test COMMAND ds4_yoco_plan_test)
  # maya-ds4's Windows multi-processor-group CPU pinning and NUMA core discovery (src/ds4/ds4_os.hpp; no GPU)
  add_executable(ds4_os_test tests/ds4_os_test.cpp)
  target_include_directories(ds4_os_test PRIVATE include)
  target_link_libraries(ds4_os_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME ds4_os_test COMMAND ds4_os_test)
  # maya-hy4's --kv auto and its pictures' room: what is tried, in which order (src/hy4/hy4_plan.hpp; no GPU)
  add_executable(hy4_plan_test tests/hy4_plan_test.cpp)
  add_test(NAME hy4_plan_test COMMAND hy4_plan_test)
  # maya-hy4's HY4_LEND: a lent slot's address, why lending is off, the prompt carve's staging slots, which lent
  # records a prompt carve keeps (src/hy4/hy4_lend.hpp; no GPU)
  add_executable(hy4_lend_test tests/hy4_lend_test.cpp)
  add_test(NAME hy4_lend_test COMMAND hy4_lend_test)
  # maya-hy4's 4-bit latent KV host codec: row widths, E2M1/E4M3/RQ4 quantization, H256 rotation (no GPU)
  add_executable(hy4_kv_quant_test tests/hy4_kv_quant_test.cpp)
  add_test(NAME hy4_kv_quant_test COMMAND hy4_kv_quant_test)
  # maya-hy4's streamed KV host writers across TP members and parallel slots (no GPU)
  add_executable(hy4_kv_slot_host_test tests/hy4_kv_slot_host_test.cpp)
  add_test(NAME hy4_kv_slot_host_test COMMAND hy4_kv_slot_host_test)
  # maya-ik2's offload tier: whole layers by visits a byte, the pools sized in that order, the decode mode's estimate
  # (src/ik2/ik2_tier.hpp; no GPU)
  add_executable(ik2_tier_test tests/ik2_tier_test.cpp)
  add_test(NAME ik2_tier_test COMMAND ik2_tier_test)
  # maya-hy4's HY4_EG_POPULATE: a mapping's pages walked on every platform (src/mm3/mm3_os.hpp; no GPU, #1069)
  add_executable(hy4_populate_test tests/hy4_populate_test.cpp)
  target_include_directories(hy4_populate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_populate_test COMMAND hy4_populate_test)
  add_executable(hy4_eg_threads_test tests/hy4_eg_threads_test.cpp)
  add_test(NAME hy4_eg_threads_test COMMAND hy4_eg_threads_test)
  # maya-hy4's Engram O_DIRECT + bounded row LRU cache (src/hy4/hy4_engram_io.hpp; no GPU)
  add_executable(hy4_engram_io_test tests/hy4_engram_io_test.cpp)
  if(UNIX AND NOT APPLE)
    target_link_libraries(hy4_engram_io_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME hy4_engram_io_test COMMAND hy4_engram_io_test)
  # maya-hy4's rings after rewinds: a resume is taken only where its window's rows are still held (src/hy4/hy4_ring.hpp;
  # no GPU, #1091)
  add_executable(hy4_ring_test tests/hy4_ring_test.cpp)
  add_test(NAME hy4_ring_test COMMAND hy4_ring_test)
  # maya-hy4's HY4_PSTREAM: the passes, the order their copies and kernels are queued in, the swaps (src/hy4/hy4_pstream.hpp;
  # no GPU)
  add_executable(hy4_pstream_test tests/hy4_pstream_test.cpp)
  add_test(NAME hy4_pstream_test COMMAND hy4_pstream_test)
  # maya-hy4's HY4_TP_PSTREAM: coalesced direct H2D copy planner over TP pinned RAM (src/hy4/hy4_tp_pstream.hpp; no GPU)
  add_executable(hy4_tp_pstream_test tests/hy4_tp_pstream_test.cpp)
  add_test(NAME hy4_tp_pstream_test COMMAND hy4_tp_pstream_test)
  # maya-hy4's HY4_TP_PSTREAM_MAX_GB: whole-layer pinned expert budget across TP ranks (no GPU)
  add_executable(hy4_pstream_cap_test tests/hy4_pstream_cap_test.cpp)
  add_test(NAME hy4_pstream_cap_test COMMAND hy4_pstream_cap_test)
  # maya-hy4's restore points: a prompt that leaves the sequence beyond the rings reads from the latest point before it,
  # every row it reads right (src/hy4/hy4_snap.hpp; no GPU)
  add_executable(hy4_snap_test tests/hy4_snap_test.cpp)
  add_test(NAME hy4_snap_test COMMAND hy4_snap_test)
  # maya-hy4's tensor-parallel Summer: immediate first dispatch after construction must not miss gen=1 (src/hy4/hy4_tp.cpp;
  # no GPU)
  add_executable(hy4_tp_summer_test tests/hy4_tp_summer_test.cpp src/hy4/hy4_tp.cpp)
  target_compile_definitions(hy4_tp_summer_test PRIVATE HY4_TP_HOST_ONLY)
  find_package(Threads REQUIRED)
  target_link_libraries(hy4_tp_summer_test PRIVATE Threads::Threads)
  add_test(NAME hy4_tp_summer_test COMMAND hy4_tp_summer_test)
  # maya-hy4's TP scratch must fit each member's and helper's widest routed expert (no GPU)
  add_executable(hy4_tp_sffe_test tests/hy4_tp_sffe_test.cpp)
  add_test(NAME hy4_tp_sffe_test COMMAND hy4_tp_sffe_test)
  # maya-hy4's prompt attn_flash vs attn_f16_ok type-safety guard (no GPU)
  add_executable(hy4_attn_flash_guard_test tests/hy4_attn_flash_guard_test.cpp)
  add_test(NAME hy4_attn_flash_guard_test COMMAND hy4_attn_flash_guard_test)
  # maya-hy4's prompt FP8 attention opt-in policy, Deq format tag, and cuBLASLt key separation (no GPU)
  add_executable(hy4_attn_fp8_guard_test tests/hy4_attn_fp8_guard_test.cpp)
  add_test(NAME hy4_attn_fp8_guard_test COMMAND hy4_attn_fp8_guard_test)
  # maya-hy4's per-slot DFly2/2.1 draft CUDA/HIP graph cache key and pointer validation (src/hy4/hy4_dfly_graph.hpp; no GPU)
  add_executable(hy4_dfly_graph_test tests/hy4_dfly_graph_test.cpp)
  add_test(NAME hy4_dfly_graph_test COMMAND hy4_dfly_graph_test)
  # maya-hy4's TP thread affinity intersection (src/hy4/hy4_tp_affinity.hpp; no GPU)
  add_executable(hy4_tp_affinity_test tests/hy4_tp_affinity_test.cpp)
  if(UNIX AND NOT APPLE)
    target_link_libraries(hy4_tp_affinity_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME hy4_tp_affinity_test COMMAND hy4_tp_affinity_test)
  add_executable(hy4_lane_wave_test tests/hy4_lane_wave_test.cpp)
  add_test(NAME hy4_lane_wave_test COMMAND hy4_lane_wave_test)
  # maya-hy4's HY4_LANE_SMALL_FAST: small-batch CPU lane row chunking and NUMA node/worker planning (src/hy4/hy4_lane_plan.hpp;
  # no GPU)
  add_executable(hy4_lane_plan_test tests/hy4_lane_plan_test.cpp)
  add_test(NAME hy4_lane_plan_test COMMAND hy4_lane_plan_test)
  add_executable(hy4_ix_p2p_guard_test tests/hy4_ix_p2p_guard_test.cpp)
  add_test(NAME hy4_ix_p2p_guard_test COMMAND hy4_ix_p2p_guard_test)
  add_executable(hy4_ix_split_test tests/hy4_ix_split_test.cpp)
  add_test(NAME hy4_ix_split_test COMMAND hy4_ix_split_test)

  add_executable(hy4_route_guard_test tests/hy4_route_guard_test.cpp)
  target_include_directories(hy4_route_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME hy4_route_guard_test COMMAND hy4_route_guard_test)
  add_executable(hy4_load_threads_test tests/hy4_load_threads_test.cpp)
  add_test(NAME hy4_load_threads_test COMMAND hy4_load_threads_test)
  # maya-hy4's slot_load with DFly2 shadow KV and non-shadow cache rebind (src/hy4/hy4_slot_dfly2.hpp; no GPU)
  add_executable(hy4_slot_dfly2_test tests/hy4_slot_dfly2_test.cpp)
  add_test(NAME hy4_slot_dfly2_test COMMAND hy4_slot_dfly2_test)
  # hy4::Lane::parallel_for thread safety under concurrent callers (e.g. Ling 2-GPU stage_worker threads)
  add_executable(hy4_lane_concurrent_test tests/hy4_lane_concurrent_test.cpp src/hy4/hy4_lane.cpp
                                          src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
  target_include_directories(hy4_lane_concurrent_test PRIVATE include src/hy4 third_party/ggml)
  target_link_libraries(hy4_lane_concurrent_test PRIVATE maya_kernels_cpu Threads::Threads)
  target_compile_definitions(hy4_lane_concurrent_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  add_test(NAME hy4_lane_concurrent_test COMMAND hy4_lane_concurrent_test)
  # maya-hy4's HY4_TP_FFN0_FAST: mode parsing and shared-expert overlap mutual-exclusion invariants (src/hy4/hy4_tp_ffn0.hpp;
  # no GPU)
  add_executable(hy4_tp_ffn0_test tests/hy4_tp_ffn0_test.cpp)
  add_test(NAME hy4_tp_ffn0_test COMMAND hy4_tp_ffn0_test)
  # maya-hy4's HY4_TP_STAGE_SLOTS: bounded per-GPU TP stage buffer sizing and pass splitting (src/hy4/hy4_tp_stage_slots.hpp; no GPU)
  add_executable(hy4_tp_stage_slots_test tests/hy4_tp_stage_slots_test.cpp)
  add_test(NAME hy4_tp_stage_slots_test COMMAND hy4_tp_stage_slots_test)
  # maya-hy4's HY4_TP_STAGE_REUSE: partial-hit slot append in TP stage buffers (src/hy4/hy4_stage_reuse.hpp; no GPU)
  add_executable(hy4_stage_reuse_test tests/hy4_stage_reuse_test.cpp)
  add_test(NAME hy4_stage_reuse_test COMMAND hy4_stage_reuse_test)
  # maya-hy4's HY4_TP_HOT: between-request expert swap planning and ownership invariants across TP ranks (src/hy4/hy4_tp_hot.hpp; no GPU)
  add_executable(hy4_tp_hot_test tests/hy4_tp_hot_test.cpp)
  add_test(NAME hy4_tp_hot_test COMMAND hy4_tp_hot_test)
  add_executable(ds4_pcie_test tests/ds4_pcie_test.cpp)
  add_test(NAME ds4_pcie_test COMMAND ds4_pcie_test)
  # the engines' VRAM reserve held for the whole run: the measured figure, the default reserve's rule (#1026)
  add_executable(vram_late_test tests/vram_late_test.cpp)
  add_test(NAME vram_late_test COMMAND vram_late_test)
  add_executable(ds4_ram_slice_test tests/ds4_ram_slice_test.cpp)
  add_test(NAME ds4_ram_slice_test COMMAND ds4_ram_slice_test)
  # maya-ds4 --serve's watchdog: it fires on a request that stopped moving, never on a long one still moving (#539)
  add_executable(ds4_watchdog_test tests/ds4_watchdog_test.cpp)
  add_test(NAME ds4_watchdog_test COMMAND ds4_watchdog_test)
  # DS4_LENT_RAM_GB's failure paths: a failed copy into the RAM copies drops them and the lend goes on (#884)
  add_executable(ds4_lent_fallback_test tests/ds4_lent_fallback_test.cpp)
  target_include_directories(ds4_lent_fallback_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  add_test(NAME ds4_lent_fallback_test COMMAND ds4_lent_fallback_test)
  # maya-ds4's restore points: the one a prompt goes back to, the ones a read keeps (marks= / shared=), the cases
  add_executable(ds4_marks_test tests/ds4_marks_test.cpp)
  target_link_libraries(ds4_marks_test PRIVATE maya_warnings)
  add_test(NAME ds4_marks_test COMMAND ds4_marks_test)
  # maya-ds4's kept conversations (slots): the token and picture-mark checks on a slot's bytes
  add_executable(ds4_slot_check_test tests/ds4_slot_check_test.cpp)
  target_link_libraries(ds4_slot_check_test PRIVATE maya_warnings)
  add_test(NAME ds4_slot_check_test COMMAND ds4_slot_check_test)
  add_executable(ds4_engram_check_test tests/ds4_engram_check_test.cpp)
  target_link_libraries(ds4_engram_check_test PRIVATE maya_warnings)
  add_test(NAME ds4_engram_check_test COMMAND ds4_engram_check_test)
  # maya-ds4's log-probabilities (GEN logprobs=): the reference, the penalties, ties, the kernel's pieces, the LP line
  add_executable(ds4_logprobs_test tests/ds4_logprobs_test.cpp)
  target_link_libraries(ds4_logprobs_test PRIVATE maya_warnings)
  add_test(NAME ds4_logprobs_test COMMAND ds4_logprobs_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE maya_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # --ablate's direction loader: what it takes and what it refuses (synthetic GGUFs: no model, no GPU)
  add_executable(ds4_ablate_test tests/ds4_ablate_test.cpp)
  target_link_libraries(ds4_ablate_test PRIVATE maya_artifact)
  add_test(NAME ds4_ablate_test COMMAND ds4_ablate_test)
  # ... and maya-mm3's, which takes a control vector only
  add_executable(mm3_ablate_test tests/mm3_ablate_test.cpp)
  target_link_libraries(mm3_ablate_test PRIVATE maya_artifact)
  add_test(NAME mm3_ablate_test COMMAND mm3_ablate_test)
  # maya-ds4's trunk expert placement (src/ds4/ds4_place.hpp): the shipped profile on the 2.25bpw EXL3 pack's experts
  # gives the slots and statics a real load printed, the functions match the engine's own code, and DS4_RECENT_FIT=1 /
  # 2 keep a recent slot in every layer of 3 or more slots within the budget (host code only, no model, no GPU)
  add_executable(ds4_place_test tests/ds4_place_test.cpp)
  target_link_libraries(ds4_place_test PRIVATE maya_warnings)
  add_test(NAME ds4_place_test COMMAND ds4_place_test ${CMAKE_CURRENT_SOURCE_DIR}/data/expert-profile-ds4.bin)
  add_executable(ds4_adapt_test tests/ds4_adapt_test.cpp)
  target_link_libraries(ds4_adapt_test PRIVATE maya_warnings)
  add_test(NAME ds4_adapt_test COMMAND ds4_adapt_test)
  add_executable(ds4_check_policy_test tests/ds4_check_policy_test.cpp)
  target_link_libraries(ds4_check_policy_test PRIVATE maya_warnings)
  add_test(NAME ds4_check_policy_test COMMAND ds4_check_policy_test)
  # maya-ds4's room for the CPU lane's copies on their NUMA node (src/ds4/ds4_os.hpp): what a node short of free
  # memory releases of its file cache first, the node's meminfo read, the no-ops (host code only, no model, no GPU)
  find_package(Threads REQUIRED)
  # ablate_capture.hpp (#1760): sync + D2H copy happen before taking the capture file mutex (no TP deadlock)
  add_executable(ds4_ablate_capture_test tests/ds4_ablate_capture_test.cpp)
  target_link_libraries(ds4_ablate_capture_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_ablate_capture_test COMMAND ds4_ablate_capture_test)
  add_executable(ds4_node_room_test tests/ds4_node_room_test.cpp)
  target_include_directories(ds4_node_room_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds4_node_room_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_node_room_test COMMAND ds4_node_room_test)
  # the helper link's exchange (src/core/glm_helper_link.cpp): /proc/buddyinfo's free 2 MB blocks read aright, the
  # exchange made in huge pages where the machine has them, and its two ends' sharing of the pages (host code, no GPU).
  # Not on macOS: the exchange is made in huge pages on Linux only, and the test expects the mapping
  if(UNIX AND NOT APPLE)
    add_executable(glm_helper_link_test tests/core/glm_helper_link_test.cpp src/core/glm_helper_link.cpp)
    target_include_directories(glm_helper_link_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(glm_helper_link_test PRIVATE maya_warnings)
    add_test(NAME glm_helper_link_test COMMAND glm_helper_link_test)
    set_tests_properties(glm_helper_link_test PROPERTIES TIMEOUT 60)
  endif()
  # Engram RAM read-ahead and ordered locking using virtual ranges (no GPU or locked memory).
  add_executable(ds4_engram_pin_test tests/ds4_engram_pin_test.cpp)
  target_link_libraries(ds4_engram_pin_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_engram_pin_test COMMAND ds4_engram_pin_test)
  set_tests_properties(ds4_engram_pin_test PROPERTIES TIMEOUT 60)
endif()
# maya-ds4's Engram reader: a batch read ahead (a prompt's next part's rows) waits behind the others, every read the
# file's bytes (src/ds4/ds4_engram_io.hpp; a file in the temp folder, host code only)
if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_engram_reader_test.cpp")
  add_executable(ds4_engram_reader_test EXCLUDE_FROM_ALL tests/ds4_engram_reader_test.cpp)
  target_link_libraries(ds4_engram_reader_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_engram_reader_test COMMAND ds4_engram_reader_test)
endif()
# maya-ds4 --parallel, DS4_MULTI_ATTN: a multi step's window buffers side by side and the attention's launches over them
# (src/ds4/ds4_multi_attn.hpp; host code only, so a build without the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_multi_attn_plan_test.cpp")
  add_executable(ds4_multi_attn_plan_test EXCLUDE_FROM_ALL tests/ds4_multi_attn_plan_test.cpp)
  target_link_libraries(ds4_multi_attn_plan_test PRIVATE maya_warnings)
  add_test(NAME ds4_multi_attn_plan_test COMMAND ds4_multi_attn_plan_test)
endif()
# DeepSeek's prompt-path and memory rules (src/ds4/ds4_prompt_mem.hpp; pure functions, CPU only, so a build without
# the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_prompt_mem_test.cpp")
  add_executable(ds4_prompt_mem_test EXCLUDE_FROM_ALL tests/ds4_prompt_mem_test.cpp)
  target_link_libraries(ds4_prompt_mem_test PRIVATE maya_warnings)
  add_test(NAME ds4_prompt_mem_test COMMAND ds4_prompt_mem_test)
endif()
# DeepSeek CPU-row startup selection policy and native-experts OFF symbol (no GPU or ggml dependency).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_cpu_prepare_rows_test.cpp")
  add_executable(ds4_cpu_prepare_rows_test EXCLUDE_FROM_ALL tests/ds4_cpu_prepare_rows_test.cpp)
  target_link_libraries(ds4_cpu_prepare_rows_test PRIVATE maya_warnings)
  add_test(NAME ds4_cpu_prepare_rows_test COMMAND ds4_cpu_prepare_rows_test)
  add_executable(ds4_cpu_prepare_stub_test EXCLUDE_FROM_ALL tests/ds4_cpu_prepare_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
  target_compile_definitions(ds4_cpu_prepare_stub_test PRIVATE DS4_CPU_PREPARE_STUB_TEST=1)
  target_link_libraries(ds4_cpu_prepare_stub_test PRIVATE maya_warnings)
  add_test(NAME ds4_cpu_prepare_stub_test COMMAND ds4_cpu_prepare_stub_test)
endif()
# DeepSeek down_kernel PAIR (MAYA_IQ_DN_PAIR) dispatch policy and bit-exact reduction tree check (CPU only).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_iq_dn_pair_test.cpp")
  add_executable(ds4_iq_dn_pair_test EXCLUDE_FROM_ALL tests/ds4_iq_dn_pair_test.cpp)
  target_include_directories(ds4_iq_dn_pair_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ds4")
  target_link_libraries(ds4_iq_dn_pair_test PRIVATE maya_warnings)
  add_test(NAME ds4_iq_dn_pair_test COMMAND ds4_iq_dn_pair_test)
endif()
# DeepSeek RDNA3/4 DS4_IQ1_RDNA_PF auto/opt-in selection policy (CPU only).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_rdna_pf_select_test.cpp")
  add_executable(ds4_rdna_pf_select_test tests/ds4_rdna_pf_select_test.cpp)
  target_include_directories(ds4_rdna_pf_select_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ds4")
  target_link_libraries(ds4_rdna_pf_select_test PRIVATE maya_warnings)
  add_test(NAME ds4_rdna_pf_select_test COMMAND ds4_rdna_pf_select_test)
endif()
# DeepSeek topk_merge_kernel per-device dynamic shared memory cap policy and 32K/52K/128K merge parity (CPU only).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_topk_policy_test.cpp")
  add_executable(ds4_topk_policy_test EXCLUDE_FROM_ALL tests/ds4_topk_policy_test.cpp)
  target_include_directories(ds4_topk_policy_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ds4")
  target_link_libraries(ds4_topk_policy_test PRIVATE maya_warnings)
  add_test(NAME ds4_topk_policy_test COMMAND ds4_topk_policy_test)
endif()
# MAYA_HIPBLASLT_TUNING's table list: ':' on Linux, ';' on Windows with drive letters kept (host code only, so a
# build without HIP builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hipblaslt_table_list_test.cpp")
  add_executable(hipblaslt_table_list_test EXCLUDE_FROM_ALL tests/hipblaslt_table_list_test.cpp)
  target_include_directories(hipblaslt_table_list_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  target_link_libraries(hipblaslt_table_list_test PRIVATE maya_warnings)
  add_test(NAME hipblaslt_table_list_test COMMAND hipblaslt_table_list_test)
endif()
# the engine's start-up line of the GLM settings set in the environment (include/maya/platform/env_report.hpp; host
# code only, so a build without the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_report_test.cpp")
  add_executable(env_report_test EXCLUDE_FROM_ALL tests/env_report_test.cpp)
  target_include_directories(env_report_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_report_test PRIVATE maya_warnings)
  add_test(NAME env_report_test COMMAND env_report_test)
endif()
# the NO_* on/off switches (include/maya/platform/env_switch.hpp, #860: =0 / off / false / no is off); host code only
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_switch_test.cpp")
  add_executable(env_switch_test EXCLUDE_FROM_ALL tests/env_switch_test.cpp)
  target_include_directories(env_switch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_switch_test PRIVATE maya_warnings)
  add_test(NAME env_switch_test COMMAND env_switch_test)
endif()
# the drafting decode's stall report (include/maya/platform/stall_watch.hpp, #860); host code only
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stall_watch_test.cpp")
  add_executable(stall_watch_test EXCLUDE_FROM_ALL tests/stall_watch_test.cpp)
  target_include_directories(stall_watch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  find_package(Threads REQUIRED)
  target_link_libraries(stall_watch_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME stall_watch_test COMMAND stall_watch_test)
endif()

# ---- idle_gate_test --------------------------------------------------------
# The gate an idle engine's service threads sleep on, and a request's line wakes (maya/platform/idle_gate.hpp):
# host code only, like env_report_test above.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/idle_gate_test.cpp")
  add_executable(idle_gate_test EXCLUDE_FROM_ALL tests/idle_gate_test.cpp)
  target_include_directories(idle_gate_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(idle_gate_test PRIVATE maya_warnings)
  find_package(Threads)
  if(Threads_FOUND)
    target_link_libraries(idle_gate_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME idle_gate_test COMMAND idle_gate_test)
endif()

# ---- maya_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(maya_plan INTERFACE)
target_include_directories(maya_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_plan INTERFACE maya_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE maya_plan)

# ---- maya_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  add_library(maya_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp)
  target_include_directories(maya_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(maya_core PUBLIC maya_plan maya_warnings ${_maya_gpu_runtime_target})

  add_executable(strata-device src/core/device_main.cpp)
  target_link_libraries(strata-device PRIVATE maya_core)

  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE maya_core maya_kernels)

  add_executable(strata-concurrent src/core/concurrent_main.cpp)
  target_include_directories(strata-concurrent PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(strata-concurrent PRIVATE maya_core maya_kernels ${_maya_gpu_runtime_target})

  add_executable(strata-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(strata-overlap PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(strata-overlap PRIVATE maya_core maya_kernels ${_maya_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND strata-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "maya: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- maya_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `maya_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(maya_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/router_sigmoid.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/glm_hc.cu
                          src/kernels/cuda/glm_kda.cu
                          src/kernels/cuda/glm_ffn.cu
                          src/kernels/cuda/glm_dsa.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/glm_fast.cu
                          src/kernels/cuda/glm_batch.cu
                          src/kernels/cuda/exl3.cu
                          src/kernels/cuda/exl3_legacy.cu
                          src/kernels/cuda/glm_kv_stream.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  if(MAYA_ENABLE_HIP)
    target_sources(maya_kernels PRIVATE src/kernels/cuda/glm_hip_rdna.cu src/kernels/cuda/glm_hip_mailbox.cu src/kernels/cuda/glm_hip_hc.cu src/kernels/cuda/glm_hip_down.cu src/kernels/cuda/glm_hip_kda.cu src/kernels/cuda/glm_hip_mla.cu)
  endif()
  # Dedicated Volta (sm_70) GLM kernel library: compiled ONLY for sm_70 when 70 is in the CUDA arch list (CUDA < 13);
  # all other builds (RTX sm_75+, CUDA 13+, HIP) link the plain C++ no-op stub so non-Volta SASS is untouched.
  set(_maya_has_sm70 OFF)
  if(MAYA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    foreach(_a IN LISTS _maya_archs)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(_base STREQUAL "70" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
        set(_maya_has_sm70 ON)
        break()
      endif()
    endforeach()
  endif()
  if(_maya_has_sm70)
    add_library(maya_glm_v100 STATIC src/kernels/cuda/glm_v100.cu)
    target_include_directories(maya_glm_v100 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                             PRIVATE third_party/ggml src/kernels/cuda)
    target_link_libraries(maya_glm_v100 PUBLIC ${_maya_gpu_runtime_target} PRIVATE maya_kernels)
    set_target_properties(maya_glm_v100 PROPERTIES CUDA_ARCHITECTURES "70")
    message(STATUS "Maya: Volta (sm_70) dedicated GLM kernels enabled (maya_glm_v100)")
  else()
    add_library(maya_glm_v100 STATIC src/kernels/cuda/glm_v100_stub.cpp)
    target_include_directories(maya_glm_v100 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  target_link_libraries(maya_kernels PUBLIC maya_core maya_artifact maya_glm_v100)
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    add_executable(glm_layer_graph_test tests/glm_layer_graph_test.cu)
    target_link_libraries(glm_layer_graph_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_layer_graph_test COMMAND glm_layer_graph_test)
    set_tests_properties(glm_layer_graph_test PROPERTIES TIMEOUT 60)
    # the EXL3 kernels against the scalar CPU reference (random matrices, no model)
    add_executable(exl3_test tests/exl3_test.cu)
    target_link_libraries(exl3_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_test(NAME exl3_test COMMAND exl3_test)
    set_tests_properties(exl3_test PROPERTIES TIMEOUT 120)
    if(MAYA_ENABLE_HIP)
      # exl3_test exercises the default. Check explicit enable and rollback too, including mixed-row fallback.
      add_test(NAME exl3_mv1_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=1 $<TARGET_FILE:exl3_test>)
      add_test(NAME exl3_mv_generic_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=0 $<TARGET_FILE:exl3_test>)
      set_tests_properties(exl3_mv1_test exl3_mv_generic_test PROPERTIES TIMEOUT 120)
    endif()
    if(NOT MAYA_ENABLE_HIP)
      # v1.1.8's kernels with the FP32 weight decode (MAYA_GLM_EXL3_DECODE=legacy-f32): every case as with the FP16
      # decode; and the legacy cases' outputs (exl3_test --dump-legacy) bit for bit the FP16 decode's.  The FP32 decode
      # is built for sm_6x only: on sm_70+ legacy-f32 runs the FP16 kernels, which these check too.  The bits test writes
      # its dumps to a directory of its own under exl3_dump (removed when it passes): runs at once do not collide
      add_test(NAME exl3_legacy_f32_test
               COMMAND ${CMAKE_COMMAND} -E env MAYA_GLM_EXL3_DECODE=legacy-f32 $<TARGET_FILE:exl3_test>)
      add_test(NAME exl3_legacy_f32_bits
               COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:exl3_test> -DOUT=${CMAKE_CURRENT_BINARY_DIR}/exl3_dump
                       -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/exl3_dump_compare.cmake)
      set_tests_properties(exl3_legacy_f32_test PROPERTIES TIMEOUT 120)
      set_tests_properties(exl3_legacy_f32_bits PROPERTIES TIMEOUT 300)
    endif()
    # the same decoders against exllamav3 itself (tools/exl3_exllamav3_fixture.py's tiles): the same bits
    add_test(NAME exl3_exllamav3 COMMAND exl3_test --exllamav3 ${CMAKE_CURRENT_SOURCE_DIR}/data/exl3-exllamav3)
    set_tests_properties(exl3_exllamav3 PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' MoE pieces (the fused wait / fetch, the rows' CPU-lane waits, a group's experts each once)
  # against the per-row kernels (random Q8_0 experts, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_moe_rows_test tests/glm_moe_rows_test.cu)
    target_link_libraries(glm_moe_rows_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_moe_rows_test COMMAND glm_moe_rows_test)
    set_tests_properties(glm_moe_rows_test PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' one-launch kernels (hc_rows, kda_layers over the rows, mv_nt) against the per-row kernels, bitwise
  # (random inputs, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_rows_kernels_test tests/glm_rows_kernels_test.cu)
    target_link_libraries(glm_rows_kernels_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_kernels_test COMMAND glm_rows_kernels_test)
    set_tests_properties(glm_rows_kernels_test PROPERTIES TIMEOUT 120)
    # the rows' DSA attention in one launch (MAYA_GLM_ROWS_ATTN) against mla() a row, resident and streamed caches
    add_executable(glm_rows_attn_test tests/glm_rows_attn_test.cu)
    target_link_libraries(glm_rows_attn_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_attn_test COMMAND glm_rows_attn_test)
    set_tests_properties(glm_rows_attn_test PROPERTIES TIMEOUT 300)
  endif()
  # the tensor-parallel slice reads' byte math against tp_compact (no GPU, no model files)
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    add_executable(glm_tp_slice_test tests/glm_tp_slice_test.cu)
    target_include_directories(glm_tp_slice_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_maya_gpu_include_directories})
    target_link_libraries(glm_tp_slice_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_tp_slice_test PRIVATE maya_prefill)
    endif()
    add_test(NAME glm_tp_slice_test COMMAND glm_tp_slice_test)
    set_tests_properties(glm_tp_slice_test PROPERTIES TIMEOUT 120)
  endif()
  # the INT8 latent records' FP16 reads against the plain conversion, every code x every scale (GPU, no model)
  if(MAYA_BUILD_TESTS)
    add_executable(glm_lat8_test tests/glm_lat8_test.cu)
    target_link_libraries(glm_lat8_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME glm_lat8_test COMMAND glm_lat8_test)
    set_tests_properties(glm_lat8_test PROPERTIES TIMEOUT 60)
  endif()
  # __dp4a as the kernels see it (sm_60: kernels/dp4a.hpp's vmad fallback) against the byte-wise form (GPU, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(dp4a_sm60_test tests/dp4a_sm60_test.cu)
    target_link_libraries(dp4a_sm60_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME dp4a_sm60_test COMMAND dp4a_sm60_test)
    set_tests_properties(dp4a_sm60_test PROPERTIES TIMEOUT 60)
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DMAYA_PARITY_PROMPT_ATTN=ON
  if(MAYA_BUILD_TESTS OR MAYA_PARITY_PROMPT_ATTN)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  endif()
  # the Volta grouped-WMMA prompt experts (MAYA_PF_WMMA) against a double reference over the same FP16 weights
  # (GPU, synthetic, no model); skips with 77 below sm_70
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
    target_include_directories(pf_wmma_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(pf_wmma_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
    # (its double reference is the long part: ~1 min on a 3 GHz desktop CPU since it reads the FP16 values once;
    # the bound leaves room for a slower CPU under ctest -j)
    set_tests_properties(pf_wmma_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(maya_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(MAYA_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  elseif(MAYA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # EXL3: multiply-adds fused where the source writes them, not after inlining - otherwise a kernel's rounding
    # depends on where the compiler inlined its GEMV, and a verify window's bits stop matching the token path's
    set_source_files_properties(src/kernels/cuda/exl3.cu PROPERTIES COMPILE_OPTIONS "-ffp-contract=on")
  endif()

  set(MAYA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(MAYA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(MAYA_ENABLE_CUDA AND MAYA_ORACLE_SOURCE_DIR AND MAYA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${MAYA_ORACLE_SOURCE_DIR}/ggml/include" ${_maya_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "MAYA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${MAYA_ORACLE_BUILD_DIR}/ggml/src" "${MAYA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${MAYA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${MAYA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- maya_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `maya_core`, because it calls kernels and `maya_kernels`
  # already links `maya_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(maya_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp src/core/glm_helper_link.cpp
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp
    src/core/glm_model.cu src/core/glm_fast_path.cu src/core/glm_prefill.cu src/core/glm_multi.cu src/core/glm_rows.cu
    src/core/glm_window.cu src/core/glm_dflash.cu src/core/glm_mtp.cu src/core/glm_mtp_rows.cu src/core/glm_ablate.cu
    src/core/glm_tp.cu)
  target_include_directories(maya_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(maya_engine PUBLIC maya_core maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
  if(WIN32 AND MAYA_ENABLE_CUDA)
    target_link_libraries(maya_engine PRIVATE dxgi)
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the DFlash2 drafter against a CPU float forward of the same GGUF (glm_dflash_test <draft.gguf>; needs a GPU)
    add_executable(glm_dflash_test tests/glm_dflash_test.cu)
    target_include_directories(glm_dflash_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_dflash_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_dflash_test PRIVATE maya_prefill)
    endif()
    # --ablate on the GLM engine (src/core/glm_ablate.hpp): the projection against a CPU reference, the runs of a
    # step's rows against one launch, untouched rows untouched (a few MB of GPU; none: skipped, exit 77)
    add_executable(glm_ablate_test tests/glm_ablate_test.cu)
    target_include_directories(glm_ablate_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_ablate_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_ablate_test PRIVATE maya_prefill)
    endif()
    add_test(NAME glm_ablate_test COMMAND glm_ablate_test)
    set_tests_properties(glm_ablate_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    # the fast path's multi-column GEMV: every column against the single-column call, and its time (needs a GPU)
    # (AMD builds its own glm_mv_bench from tests/hip/)
    add_executable(glm_mv_bench tests/glm_mv_bench.cu)
    target_include_directories(glm_mv_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_bench PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_executable(glm_pack_graph_test tests/glm_pack_graph_test.cpp)
    target_include_directories(glm_pack_graph_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_pack_graph_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # Full-pack diagnostic: compare batched prefill with the token-at-a-time reference on one GPU.
    add_executable(glm_prefill_probe tests/glm_prefill_probe.cpp)
    target_include_directories(glm_prefill_probe PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_prefill_probe PRIVATE maya_engine ${_maya_gpu_runtime_target})
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE maya_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()
  # the expert cache's tail lent to the on-demand vision encoder and taken back (needs a GPU: 77 skips)
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_cache_lend_test.cpp")
    enable_testing()
    add_executable(expert_cache_lend_test tests/core/expert_cache_lend_test.cpp)
    target_include_directories(expert_cache_lend_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(expert_cache_lend_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    add_test(NAME expert_cache_lend_test COMMAND expert_cache_lend_test)
    # RUN_SERIAL: it checks the card's free VRAM (cudaMemGetInfo) before and after each lend, which any other test on
    # the GPU moves - under ctest -j4 "the free VRAM is back where it was" failed on another test's allocations
    set_tests_properties(expert_cache_lend_test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  # --expert-profile-save's profile (rank_learned_profile, write_expert_profile) and the profile header's version
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the EXL3 prompt
  # experts' tensor-core switch by chunk length (exl3_mma_rows): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); where a read cuts to
  # keep its system prompt's state (prefix_cut): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the pieces a prompt is
  # read in between decode steps (prefill_pieces): CPU only
  foreach(_t expert_profile_save_test expert_profile_version_test split_groups_test exl3_mma_rows_test prefix_cut_test mtp_rows_test prefill_pieces_test)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/${_t}.cpp")
      enable_testing()
      add_executable(${_t} tests/core/${_t}.cpp)
      # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
      target_link_libraries(${_t} PRIVATE maya_engine maya_prefill)
      add_test(NAME ${_t} COMMAND ${_t})
      set_tests_properties(${_t} PROPERTIES TIMEOUT 60)
    endif()
  endforeach()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(maya_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
  target_include_directories(maya_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_maya_gpu_include_directories})
  target_link_libraries(maya_prefill PUBLIC maya_engine ${_maya_gpu_blas_target} ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(maya_prefill PRIVATE MAYA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(maya_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  add_executable(maya src/program/generate.cpp)
  target_include_directories(maya PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(maya PRIVATE maya_engine maya_prefill maya_spec ${_maya_gpu_runtime_target})

  # DeepSeek-V4.1-Flash (EXL3, tools/ds4/pack.py; or a GGUF, tools/ds4/pack_gguf.py): its own engine over the kernel
  # libraries (src/ds4)
  # (CUDA, or HIP through include/maya/hip_compat as the GLM engine; Linux and Windows)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(maya-ds4 src/ds4/ds4_main.cpp src/ds4/ds4_model.cu src/ds4/ds4_kernels.cu src/ds4/ds4_vision.cu
                              src/ds4/ds4_gguf.cu src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp
                              src/ds4/ds4_fitq_cpu.cpp src/ds4/ds4_lane_parity.cpp
                              src/ds4/ds4_lt.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_packinfo.cpp
                              src/ds4/ds4_part_net.cpp)
    if(MAYA_ENABLE_HIP)
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_fitq_stub.cpp)
    else()
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_fitq.cu)
    endif()
    # DS4_LANE_PARITY's CPU rows: each float operation the one written (the device's _rn intrinsics' roundings), so no
    # multiply-add is fused behind the source's back (GCC contracts by default where FMA is on: the AVX2 rows' target)
    if(MSVC)
      set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
    else()
      set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    target_include_directories(maya-ds4 PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    # the commit and the release `maya-ds4 --version` and --verbose name, written at every build (cmake/build_id.cmake:
    # git's commit, a source archive's BUILD_ID file, or -DMAYA_BUILD_ID=...; the release from VERSION)
    set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version's build id (empty: git's commit, or the BUILD_ID file)")
    add_custom_target(maya_build_id
      COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
              -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
      BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h
      VERBATIM)
    add_dependencies(maya-ds4 maya_build_id)
    target_include_directories(maya-ds4 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(maya-ds4 PRIVATE maya_kernels maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                          ${_maya_gpu_blas_target})
    # Isolated arch-accelerated Blackwell (sm_120a / sm_121a) static library for native MXFP4/block-scaled kernels.
    if(MAYA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
      set(_ds4_sm12x_a "")
      foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "-.*$" "" _base "${_a}")
        if(_base STREQUAL "120" OR _base STREQUAL "120a")
          list(APPEND _ds4_sm12x_a "120a-real")
        elseif(_base STREQUAL "121" OR _base STREQUAL "121a")
          list(APPEND _ds4_sm12x_a "121a-real")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _ds4_sm12x_a)
      if(_ds4_sm12x_a)
        add_library(maya_ds4_sm120a STATIC src/ds4/ds4_sm120a.cu)
        target_include_directories(maya_ds4_sm120a PRIVATE ${_maya_gpu_include_directories} include src/ds4)
        set_target_properties(maya_ds4_sm120a PROPERTIES CUDA_ARCHITECTURES "${_ds4_sm12x_a}")
        target_link_libraries(maya-ds4 PRIVATE maya_ds4_sm120a)
        target_compile_definitions(maya-ds4 PRIVATE MAYA_DS4_HAS_SM120A=1)
        message(STATUS "Maya: maya-ds4 native Blackwell kernels enabled (CUDA_ARCHITECTURES=${_ds4_sm12x_a})")
      endif()
    endif()
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's dense GEMMs: ds4_lt.cu)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(maya-ds4 PRIVATE roc::hipblaslt)
    endif()
    if(DS4_CUDA_PEER_AR AND NOT MAYA_ENABLE_HIP)
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
      add_executable(ds4_peer_allreduce_test EXCLUDE_FROM_ALL tests/ds4_peer_allreduce_test.cu
                     src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_peer_calibrate.cu)
      target_include_directories(ds4_peer_allreduce_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
      target_link_libraries(ds4_peer_allreduce_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
      # (local, 2026-12-01) a TP2 decode window's all-reduce latency: host / ar2 / peer transports, and exactness
      add_executable(ds4_ar_decode_latency EXCLUDE_FROM_ALL tests/ds4_ar_decode_latency.cu
                     src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_peer_calibrate.cu)
      target_include_directories(ds4_ar_decode_latency PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
      target_link_libraries(ds4_ar_decode_latency PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    endif()
    if(MAYA_ENABLE_HIP)
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
      target_link_libraries(maya-ds4 PRIVATE maya_mmq)
    endif()
    add_executable(ds4_fitq_test tests/ds4_fitq_test.cpp src/ds4/ds4_fitq_cpu.cpp)
    target_include_directories(ds4_fitq_test PRIVATE include src/ds4)
    target_link_libraries(ds4_fitq_test PRIVATE Threads::Threads)
    enable_testing()
    add_test(NAME ds4_fitq_test COMMAND ds4_fitq_test)
    if(NOT MAYA_ENABLE_HIP)
      add_executable(ds4_fitq_gpu_test tests/ds4_fitq_gpu_test.cu src/ds4/ds4_fitq.cu src/ds4/ds4_fitq_cpu.cpp)
      target_include_directories(ds4_fitq_gpu_test PRIVATE ${_maya_gpu_include_directories} src/ds4)
      target_link_libraries(ds4_fitq_gpu_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target}
                            ${_maya_gpu_blas_target} Threads::Threads)
    endif()
    if(NOT WIN32)   # mmap / mbind (NUMA)
      add_executable(ds4_cpu_bench tests/ds4_cpu_bench.cpp)
      target_link_libraries(ds4_cpu_bench PRIVATE maya_kernels_cpu)
      # the CPU lane's EXL3 experts: flow against steps bit for bit, and their time (no GPU, no model)
      add_executable(ds4_cpu_flow_test tests/ds4_cpu_flow_test.cpp)
      target_link_libraries(ds4_cpu_flow_test PRIVATE maya_kernels_cpu)
    endif()
    # DS4_CPU_SPLIT_COLS: the CPU lane's EXL3 experts with a small call's pieces cut by columns against the uncut
    # schedule, bit for bit - K 2 and 2.5, 1-6 entries of 1-8 tokens, one and two parts, several thread counts, steps
    # and flow (synthetic weights, no GPU, no model; the EXL3 CPU kernels are x86 only).  It tests the kernels' tier this
    # CPU picks (printed); _avx2 holds an AVX-512 CPU on AVX2 (MAYA_FORCE_AVX2=1; without AVX-512 the same run twice).
    # Tier 2 (AVX-512 without VNNI) cannot be forced on a VNNI CPU.
    if(MAYA_BUILD_TESTS AND MAYA_CPU_X86 AND NOT WIN32)
      add_executable(ds4_cpu_split_test tests/ds4_cpu_split_test.cpp)
      target_link_libraries(ds4_cpu_split_test PRIVATE maya_kernels_cpu)
      enable_testing()
      add_test(NAME ds4_cpu_split_test COMMAND ds4_cpu_split_test)
      add_test(NAME ds4_cpu_split_test_avx2 COMMAND ds4_cpu_split_test)
      set_tests_properties(ds4_cpu_split_test_avx2 PROPERTIES ENVIRONMENT MAYA_FORCE_AVX2=1)
      set_tests_properties(ds4_cpu_split_test ds4_cpu_split_test_avx2 PROPERTIES TIMEOUT 600)
    endif()
    # the CPU lane's MXFP4 rows: every tier this CPU runs (and ggml-cpu's dot) at the experts' real size (no GPU)
    add_executable(ds4_mx_bench tests/ds4_mx_bench.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_link_libraries(ds4_mx_bench PRIVATE maya_kernels_cpu)
    add_executable(ds4_mx_ssse3_test tests/ds4_mx_ssse3_test.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_link_libraries(ds4_mx_ssse3_test PRIVATE maya_kernels_cpu)
    add_executable(ds4_mx_fma_test tests/ds4_mx_fma_test.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_link_libraries(ds4_mx_fma_test PRIVATE maya_kernels_cpu)
    if(NOT MSVC)
      target_compile_options(ds4_mx_fma_test PRIVATE -ffp-contract=off)
    endif()
    if(MSVC)
      set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
    else()
      set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    enable_testing()
    add_test(NAME ds4_mx_ssse3 COMMAND ds4_mx_ssse3_test)
    set_tests_properties(ds4_mx_ssse3 PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    add_test(NAME ds4_mx_ssse3_fast COMMAND ds4_mx_ssse3_test)
    set_tests_properties(ds4_mx_ssse3_fast PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77
                         ENVIRONMENT "DS4_MX_SSSE3=1;DS4_MX_FAST_FMA=1")
    foreach(_s 0 1)
      set(_tier scalar)
      if(_s EQUAL 1)
        set(_tier ssse3)
      endif()
      foreach(_f 0 1)
        add_test(NAME ds4_mx_fma_s${_s}_f${_f} COMMAND ds4_mx_fma_test)
        set_tests_properties(ds4_mx_fma_s${_s}_f${_f} PROPERTIES TIMEOUT 180
                             ENVIRONMENT "DS4_MX_TIER=${_tier};DS4_MX_SSSE3=${_s};DS4_MX_FAST_FMA=${_f};DS4_MX_FMA_UNGUARDED=0")
        add_test(NAME ds4_mx_fma_unguarded_s${_s}_f${_f} COMMAND ds4_mx_fma_test --dispatch)
        set_tests_properties(ds4_mx_fma_unguarded_s${_s}_f${_f} PROPERTIES TIMEOUT 30
                             ENVIRONMENT "DS4_MX_TIER=${_tier};DS4_MX_SSSE3=${_s};DS4_MX_FAST_FMA=${_f};DS4_MX_FMA_UNGUARDED=1")
      endforeach()
      add_test(NAME ds4_mx_fma_default_s${_s}
               COMMAND ${CMAKE_COMMAND} -E env --unset=DS4_MX_FAST_FMA
                       DS4_MX_TIER=${_tier} DS4_MX_SSSE3=${_s} DS4_MX_FMA_UNGUARDED=0 $<TARGET_FILE:ds4_mx_fma_test>)
      add_test(NAME ds4_mx_fma_unguarded_default_s${_s}
               COMMAND ${CMAKE_COMMAND} -E env --unset=DS4_MX_FAST_FMA
                       DS4_MX_TIER=${_tier} DS4_MX_SSSE3=${_s} DS4_MX_FMA_UNGUARDED=1 $<TARGET_FILE:ds4_mx_fma_test> --dispatch)
      set_tests_properties(ds4_mx_fma_default_s${_s} ds4_mx_fma_unguarded_default_s${_s} PROPERTIES TIMEOUT 180)
    endforeach()
    # AVX1 must match std::fma even when unguarded FMA is requested for scalar/SSSE3.
    add_test(NAME ds4_mx_fma_avx1 COMMAND ds4_mx_fma_test --require-avx1)
    set_tests_properties(ds4_mx_fma_avx1 PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77
                         ENVIRONMENT "DS4_MX_TIER=avx1;DS4_MX_SSSE3=0;DS4_MX_FAST_FMA=1;DS4_MX_FMA_UNGUARDED=1")
    add_executable(ds4_mx_ro_test tests/ds4_mx_ro_test.cpp)
    if(NOT MSVC)
      target_compile_options(ds4_mx_ro_test PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME ds4_mx_ro COMMAND ds4_mx_ro_test 4000000)
    set_tests_properties(ds4_mx_ro PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # DS4_LANE_PARITY's CPU rows against the CPU lane's ggml rows, one thread (built by name)
    add_executable(ds4_par_bench EXCLUDE_FROM_ALL tests/ds4_par_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp
                                 src/ds4/ds4_lane_parity.cpp)
    target_include_directories(ds4_par_bench PRIVATE third_party/ggml)
    target_link_libraries(ds4_par_bench PRIVATE maya_kernels_cpu)
    # the CPU lane's time an expert by format, as the PCIe lane's calibration times it (no GPU), and the split it plans
    add_executable(ds4_lane_bench tests/ds4_lane_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_lane_bench PRIVATE third_party/ggml)
    target_link_libraries(ds4_lane_bench PRIVATE maya_kernels_cpu)
    # the CPU lane's exact AVX-512 rows without VBMI (src/ds4/ds4_iq512_kern.inc: IQ2_XS, IQ3_XXS, IQ1_M) bit for bit
    # against ggml-cpu's dot, one thread, no GPU: forced on (any CPU with AVX-512 F/BW/VL/DQ and BMI2), and this CPU's
    # default choice; --bench times the rows
    enable_testing()
    add_executable(ds4_iq512_rows_test tests/ds4_iq512_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq512_rows_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq512_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq512_rows COMMAND ds4_iq512_rows_test)
    set_tests_properties(ds4_iq512_rows PROPERTIES ENVIRONMENT DS4_IQ512=1 TIMEOUT 120)
    add_test(NAME ds4_iq512_rows_default COMMAND ds4_iq512_rows_test)
    set_tests_properties(ds4_iq512_rows_default PROPERTIES TIMEOUT 120)
    # the CPU lane's own rows for AVX without AVX2 (Sandy / Ivy Bridge: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) bit for bit
    # against ggml-cpu's dot, one thread, no GPU: forced on from one token, and this CPU's default choice; --bench
    add_executable(ds4_iq_avx1_rows_test tests/ds4_iq_avx1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq_avx1_rows_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq_avx1_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq_avx1_rows COMMAND ds4_iq_avx1_rows_test)
    set_tests_properties(ds4_iq_avx1_rows PROPERTIES ENVIRONMENT DS4_IQ_OWN=1 TIMEOUT 300)
    add_test(NAME ds4_iq_avx1_rows_default COMMAND ds4_iq_avx1_rows_test)
    set_tests_properties(ds4_iq_avx1_rows_default PROPERTIES TIMEOUT 300)
    # the i-quant pieces on the host (no GPU): IQ1_M's code table (ds4_iq1_codes.hpp, the persistent device kernels'
    # decode) and IQ1_S's codes against ggml's own values bit for bit, IQ4_NL experts on the CPU lane against ggml-cpu's
    # dot bit for bit
    add_executable(ds4_iq_host_test tests/ds4_iq_host_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq_host_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq_host_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq_host_test COMMAND ds4_iq_host_test)
    # the CPU lane's IQ2_XXS / IQ2_S rows' Zen 3 AVX2 form (form 4 / 14: one index load a chunk, the grid by scalar
    # table loads) against form 1 / 11 and ggml-cpu's dot, bit for bit; one thread, no GPU; exits 77 without AVX2 + FMA
    add_executable(ds4_iq2v_rows_test tests/ds4_iq2v_rows_test.cpp)
    target_include_directories(ds4_iq2v_rows_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq2v_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq2v_rows_test COMMAND ds4_iq2v_rows_test)
    set_tests_properties(ds4_iq2v_rows_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_executable(ds4_reader_cpus_test tests/ds4_reader_cpus_test.cpp)
    target_include_directories(ds4_reader_cpus_test PRIVATE src)
    add_test(NAME ds4_reader_cpus_test COMMAND ds4_reader_cpus_test)
    # the GGUF kernels (BF16 matrices, MXFP4 experts) against a double-precision reference, and the packed KV caches
    # against the BF16 rows bit for bit (needs a GPU, no model)
    add_executable(ds4_gguf_test tests/ds4_gguf_test.cu src/ds4/ds4_gguf.cu src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq.cu
                                 src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_kernels.cu src/ds4/ds4_lane_parity.cpp
                                 src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_gguf_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    if(NOT MSVC)   # (its host side computes exp_portable too: no fused multiply-adds there either, as ds4_lane_parity.cpp)
      target_compile_options(ds4_gguf_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
    endif()
    target_link_libraries(ds4_gguf_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(ds4_gguf_test PRIVATE maya_mmq)
    endif()
    # The light threshold is cached on first use. Each case needs a fresh process.
    foreach(_limit IN ITEMS default fast 0 4 8 16)
      set(_mx_limit "${_limit}")
      set(_mx_fast 0)
      if(_limit STREQUAL "default" OR _limit STREQUAL "fast")
        set(_mx_limit "")
        if(_limit STREQUAL "fast")
          set(_mx_fast 1)
        endif()
      endif()
      add_test(NAME ds4_mx_coverage_${_limit} COMMAND ds4_gguf_test --mx-coverage)
      set_tests_properties(ds4_mx_coverage_${_limit} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60
        ENVIRONMENT "DS4_IQ_LIGHT_MAX=${_mx_limit};DS4_PROMPT_FAST=${_mx_fast};MAYA_DS4_NO_LIGHT=0")
    endforeach()
    # route_publish's count (issue #501): a host-free layer's routes counted on the device, the picks bit for bit as
    # without it (needs a GPU, no model)
    add_executable(ds4_route_count_test tests/ds4_route_count_test.cu src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_route_count_test PRIVATE ${_maya_gpu_include_directories} include)
    target_link_libraries(ds4_route_count_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME ds4_route_count COMMAND ds4_route_count_test)
    set_tests_properties(ds4_route_count PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # DS4_MULTI_ATTN: a multi step's attention for all its rows in one launch a step against each conversation's run
    # alone (attn_core's launches), bit for bit on random rings and caches - decode rows, verify windows, drafter
    # blocks (needs a GPU, no model; built by name)
    add_executable(ds4_multi_attn_test EXCLUDE_FROM_ALL tests/ds4_multi_attn_test.cu src/ds4/ds4_kernels.cu
                                       src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_multi_attn_test PRIVATE ${_maya_gpu_include_directories} include)
    target_link_libraries(ds4_multi_attn_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    # ds4_topk_order: single-pass + segmented topk (32K/52K/128K/200K, k=512 & 2048) against exact host reference
    add_executable(ds4_topk_order EXCLUDE_FROM_ALL tests/ds4_topk_order.cu src/ds4/ds4_kernels.cu
                                  src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_topk_order PRIVATE ${_maya_gpu_include_directories} include src/ds4)
    target_link_libraries(ds4_topk_order PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    # DS4_INDEX_TC: the indexer's scores on the tensor cores (RDNA 3: WMMAs) against the CUDA cores' kernel, and their
    # times (needs a GPU, no model; built by name, run with DS4_INDEX_TC=1 - on CUDA it is opt-in, on RDNA 3 the default)
    add_executable(ds4_index_score_tc EXCLUDE_FROM_ALL tests/ds4_index_score_tc.cu src/ds4/ds4_kernels.cu
                                      src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_index_score_tc PRIVATE ${_maya_gpu_include_directories} include src/ds4)
    target_link_libraries(ds4_index_score_tc PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_packinfo_test.cpp")
      # maya-ds4 --pack-info on packs written for it (healthy, dead, short, a type no kernel takes, a drafter its
      # metadata leaves out, a profile of another size): host code only, no GPU
      enable_testing()
      add_executable(ds4_packinfo_test tests/ds4_packinfo_test.cpp src/ds4/ds4_packinfo.cpp)
      add_test(NAME ds4_packinfo_test COMMAND ds4_packinfo_test)
      set_tests_properties(ds4_packinfo_test PROPERTIES TIMEOUT 60)
    endif()
  endif()

  # MiniMax-M3.1-Flash (EXL3, tools/mm3/pack.py): its own engine (src/mm3), with its own copy of the EXL3 device kernels
  # (swigluoai) - none of the other engines' code but maya-ds4's OS helpers (src/ds4/ds4_os.hpp).  CUDA and AMD (HIP),
  # on Linux and Windows.  CUDA: sm_70 and newer only - its EXL3 kernels take more than the 4 KB of parameters before Volta allows
  # (a "native" build on a PC with an older display card beside its GPUs - a Quadro P400 - leaves that card out).
  set(_mm3_archs)
  set(_mm3_filter OFF)
  if(MAYA_ENABLE_CUDA AND _maya_archs)
    set(_mm3_filter ON)
    foreach(_a IN LISTS _maya_archs)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+$")
        set(_mm3_filter OFF)   # ("all" / "all-major": as CMake gives them)
      elseif(NOT _base LESS 70)
        list(APPEND _mm3_archs "${_a}")
      endif()
    endforeach()
    if(_mm3_filter AND NOT _mm3_archs)
      message(STATUS "Maya: maya-mm3 not built - it needs sm_70 or newer, arch ${_maya_archs}")
    endif()
  endif()
  # maya-ik2: Inkling 2 (thinkingmachines/Inkling-2-Small, docs/INKLING2.md) from unsloth's GGUFs in place.  CUDA on
  # Linux only (its host tables are mmap'd and pinned in place), Volta on: Ampere's kernels (mma.sync m16n8k16,
  # cp.async), Turing's (m16n8k8) and Volta's own (mma.m8n8k4) - CUDA 12.x for sm_70; Hopper's prefill attention takes
  # wgmma, so a 90 in the list builds 90a.  "all" / "all-major": the compiler's list (CMake's) from sm_70 on.
  # Its kernels - the ops the other engines do not have - and their test against a double reference (no model).
  set(_ik2_archs "")
  set(_ik2_filter OFF)
  if(MAYA_ENABLE_CUDA AND _maya_archs)
    set(_ik2_filter ON)
    set(_ik2_in "${_maya_archs}")
    if(_ik2_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
      set(_ik2_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
    elseif(_ik2_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
      set(_ik2_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
    endif()
    foreach(_a IN LISTS _ik2_in)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+a?$")
        set(_ik2_filter OFF)   # (anything else: as CMake gives it)
      elseif(_base STREQUAL "90")
        list(APPEND _ik2_archs "90a")
      elseif(NOT _base LESS 70)
        list(APPEND _ik2_archs "${_a}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _ik2_archs)
    if(_ik2_filter AND NOT _ik2_archs)
      message(STATUS "Maya: maya-ik2 not built - it needs sm_70 or newer, arch ${_maya_archs}")
    endif()
  endif()
  # (Windows + NVIDIA: built by default since v1.1.74 - @cobra91's MSVC port; Windows + AMD as well, below;
  #  MAYA_IK2_WINDOWS=OFF leaves it out on Windows)
  option(MAYA_IK2_WINDOWS "Build maya-ik2 on Windows (NVIDIA and AMD)" ON)
  if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND WIN32 AND NOT MAYA_IK2_WINDOWS)
    message(STATUS "Maya: maya-ik2 not built on Windows (MAYA_IK2_WINDOWS=OFF)")
  endif()
  # (AMD: HIP through include/maya/hip_compat as the other engines - every arch of the HIP list, wave64 CDNA through
  #  the compat layer's 32-lane halves; on Windows too, with ROCm's clang as the other HIP engines there)
  set(_ik2_hip OFF)
  if(MAYA_ENABLE_HIP AND (NOT WIN32 OR MAYA_IK2_WINDOWS))
    set(_ik2_hip ON)
  endif()
  if((MAYA_ENABLE_CUDA AND (NOT WIN32 OR MAYA_IK2_WINDOWS) AND (_ik2_archs OR NOT _ik2_filter)) OR _ik2_hip)
    # (ik2_off.cu: the offload token path's GPU fetch - a tier of the experts in VRAM, the rest copied in by the GPU)
    add_library(ik2_kernels STATIC src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu)
    if(NOT _ik2_hip)   # (EXL3 experts, src/ik2/ik2_exl3.cu - maya-ik2's own copy of the EXL3 kernels: NVIDIA for now)
      target_sources(ik2_kernels PRIVATE src/ik2/ik2_exl3.cu)
      set_source_files_properties(src/ik2/ik2_exl3.cu PROPERTIES INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_definitions(ik2_kernels PUBLIC IK2_EXL3=1)
    endif()
    # (third_party/ggml: ggml's IQ3_XXS grid and IQ4_XS values, src/ik2/ik2_iq_tables.h)
    target_include_directories(ik2_kernels PUBLIC ${_maya_gpu_include_directories} include src/ik2 third_party/ggml)
    target_link_libraries(ik2_kernels PUBLIC ${_maya_gpu_runtime_target})
    # the engine: the experts in pinned host memory, a cache of them in VRAM; one GPU, or two (IK2_EP=1 / IK2_TP=1)
    # (the offload path's CPU lane, ik2_lane.cpp: its rows in ik2_exact.h's arithmetic on maya-hy4's lane threads -
    #  hy4_lane.cpp and what it needs from maya-ds4's CPU rows, built here as maya-hy4 builds them)
    set(_ik2_lane_sources src/ik2/ik2_lane.cpp src/hy4/hy4_lane.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
    if(MSVC)
      set_source_files_properties(src/ik2/ik2_lane.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    else()
      set_source_files_properties(src/ik2/ik2_lane.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    add_executable(maya-ik2 src/ik2/ik2_main.cu src/ik2/ik2_draft.cu src/ik2/ik2_cpu.cpp ${_ik2_lane_sources})
    target_include_directories(maya-ik2 PRIVATE include src/hy4 src/mm3 third_party/ggml)
    target_link_libraries(maya-ik2 PRIVATE ik2_kernels maya_kernels_cpu ${_maya_gpu_blas_target} Threads::Threads
                          maya_spec)
    target_compile_definitions(maya-ik2 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
    # (--drafting auto's remembered choice is this build's: maya-ds4's maya_build_id.h, written at every build)
    if(TARGET maya_build_id)
      add_dependencies(maya-ik2 maya_build_id)
      target_include_directories(maya-ik2 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    endif()
    if(_ik2_hip)   # (AMD: the prompt's FP16 GEMMs on hipBLASLt, each shape's kernel measured and kept - ds4_lt.cu)
      target_sources(maya-ik2 PRIVATE src/ds4/ds4_lt.cu)
      target_include_directories(maya-ik2 PRIVATE src/ds4)
      if(MAYA_HIPBLASLT_AVAILABLE)
        set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
        target_link_libraries(maya-ik2 PRIVATE roc::hipblaslt)
      endif()
    endif()
    set(_ik2_targets ik2_kernels maya-ik2)
    if(MAYA_BUILD_TESTS)
      add_executable(ik2_kernels_test tests/ik2_kernels_test.cu)
      target_link_libraries(ik2_kernels_test PRIVATE ik2_kernels)
      add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)
      set_tests_properties(ik2_kernels_test PROPERTIES TIMEOUT 300)
      list(APPEND _ik2_targets ik2_kernels_test)
      if(_ik2_hip)   # (AMD: ik2_rdna_iq.inc's expert kernels against the generic ones, bit for bit)
        add_executable(ik2_rdna_iq_test tests/ik2_rdna_iq_test.cu)
        target_link_libraries(ik2_rdna_iq_test PRIVATE ik2_kernels)
        add_test(NAME ik2_rdna_iq_test COMMAND ik2_rdna_iq_test)
        set_tests_properties(ik2_rdna_iq_test PROPERTIES TIMEOUT 900)
        list(APPEND _ik2_targets ik2_rdna_iq_test)
        # (AMD: ik2_rdna_pf.inc's prompt expert kernels against the kernel they stand in for, bit for bit)
        add_executable(ik2_rdna_pf_test tests/ik2_rdna_pf_test.cu)
        target_link_libraries(ik2_rdna_pf_test PRIVATE ik2_kernels)
        add_test(NAME ik2_rdna_pf_test COMMAND ik2_rdna_pf_test)
        set_tests_properties(ik2_rdna_pf_test PROPERTIES TIMEOUT 900)
        list(APPEND _ik2_targets ik2_rdna_pf_test)
        # (AMD: ik2_rdna_at.inc's prompt attention against the one-head kernel it stands in for, bit for bit)
        add_executable(ik2_rdna_at_test tests/ik2_rdna_at_test.cu)
        target_link_libraries(ik2_rdna_at_test PRIVATE ik2_kernels)
        add_test(NAME ik2_rdna_at_test COMMAND ik2_rdna_at_test)
        set_tests_properties(ik2_rdna_at_test PROPERTIES TIMEOUT 900)
        list(APPEND _ik2_targets ik2_rdna_at_test)
      endif()
      add_executable(ik2_cpu_test tests/ik2_cpu_test.cpp src/ik2/ik2_cpu.cpp src/hy4/hy4_lane.cpp
                                  src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
      target_include_directories(ik2_cpu_test PRIVATE include src/ik2 src/hy4 third_party/ggml)
      target_link_libraries(ik2_cpu_test PRIVATE maya_kernels_cpu Threads::Threads maya_warnings)
      target_compile_definitions(ik2_cpu_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
      add_test(NAME ik2_cpu_test COMMAND ik2_cpu_test)
      set_tests_properties(ik2_cpu_test PROPERTIES TIMEOUT 120)
      if(NOT _ik2_hip)   # (AMD: no offload path there yet - its lane test is NVIDIA's)
        # the offload path's exact lane: the GPU's rows against the CPU's forms (AVX-512, AVX2, the reference) bit for
        # bit, on random NVFP4 and Q8_0 experts; the staging plan and the GPU fetch
        add_executable(ik2_off_test tests/ik2_off_test.cu ${_ik2_lane_sources})
        target_include_directories(ik2_off_test PRIVATE include src/hy4 third_party/ggml)
        target_link_libraries(ik2_off_test PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads)
        target_compile_definitions(ik2_off_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
        if(NOT MSVC)   # (its host side computes the reference: no contraction there either)
          target_compile_options(ik2_off_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
        endif()
        add_test(NAME ik2_off_test COMMAND ik2_off_test)
        set_tests_properties(ik2_off_test PROPERTIES TIMEOUT 300 LABELS gpu)
        list(APPEND _ik2_targets ik2_off_test)
        # the hand-off through host memory both map (two GPUs): visits handed over the way the engine hands a layer's,
        # each against what the host works out, the slots used again and the numbers' wrap, and waits that run out of time
        add_executable(ik2_mail_test tests/ik2_mail_test.cu)
        target_link_libraries(ik2_mail_test PRIVATE ik2_kernels)
        add_test(NAME ik2_mail_test COMMAND ik2_mail_test)
        set_tests_properties(ik2_mail_test PROPERTIES TIMEOUT 300 LABELS gpu)
        list(APPEND _ik2_targets ik2_mail_test)
      endif()
    endif()
    if(_ik2_filter)
      set_property(TARGET ${_ik2_targets} PROPERTY CUDA_ARCHITECTURES ${_ik2_archs})
    endif()
  endif()
  if((MAYA_ENABLE_CUDA AND (_mm3_archs OR NOT _mm3_filter)) OR MAYA_ENABLE_HIP)
    # (a GGUF's weights - tools/mm3/pack_gguf.py, MiniMax's Maya quants: maya-ds4's ggml block-type kernels, src/ds4/ds4_iq,
    #  on the device and its CPU rows on the CPU lane - mm3_gguf.cu, mm3_cpu_gg.cpp)
    set(_mm3_gguf_sources src/mm3/mm3_gguf.cu src/mm3/mm3_gv.cu src/ds4/ds4_iq.cu src/ds4/ds4_lt.cu)   # (ds4_lt: mm3_gguf.cu's AMD GEMMs)
    set(_mm3_gguf_cpu_sources src/mm3/mm3_cpu_gg.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
    # (AMD (HIP) builds the same engine: the EXL3 kernels' HIP paths as the shared exl3.cu's, tensor parallel over
    #  peer copies, the DSpark draft and the vision tower through hipBLAS - include/maya/hip_compat)
    set(_mm3_nv_sources src/mm3/mm3_exl3.cu src/mm3/mm3_dspark.cu src/mm3/mm3_vision.cu src/mm3/mm3_tp.cu)
    add_executable(maya-mm3 src/mm3/mm3_main.cpp src/mm3/mm3_model.cu src/mm3/mm3_kernels.cu src/mm3/mm3_cpu.cpp
                            src/mm3/mm3_host.cpp ${_mm3_nv_sources} ${_mm3_gguf_sources} ${_mm3_gguf_cpu_sources})
    target_include_directories(maya-mm3 PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    # (the CPU lane: the shared CPU EXL3 kernels, used as they are; ggml-cpu's dots for a GGUF's experts)
    target_link_libraries(maya-mm3 PRIVATE maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                                           ${_maya_gpu_blas_target})
    # (ds4_iq.cu without the rest of maya-ds4: its dependent launch (src/ds4/ds4_pdl.cuh) and its AMD prompt experts'
    #  MMQ (MAYA_DS4_EXPERT_MMQ) left out - MiniMax's kernels launch as before)
    target_compile_definitions(maya-mm3 PRIVATE MAYA_DS4_IQ_ONLY)
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's dense GEMMs on AMD: ds4_lt.cu, measured)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(maya-mm3 PRIVATE roc::hipblaslt)
    endif()
    # Tencent's Hy4-flash (a GGUF set, tools/hy4/pack_gguf.py): its own engine (src/hy4) on maya-ds4's ggml block-type
    # kernels (src/ds4/ds4_iq) and maya-mm3's OS helpers; NVIDIA, and AMD on Linux
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      add_executable(maya-hy4 src/hy4/hy4_main.cpp src/hy4/hy4_model.cu src/hy4/hy4_vision.cu src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp src/hy4/hy4_tp.cpp
                              src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_lt.cu
                              src/platform/memory.cpp)   # (--pin-experts/--pin-engram: the engines' lock_resident)
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's FP16 GEMMs on AMD: ds4_lt.cu, measured)
        set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
        target_link_libraries(maya-hy4 PRIVATE roc::hipblaslt)
      endif()
      target_include_directories(maya-hy4 PRIVATE ${_maya_gpu_include_directories} include src/hy4 src/mm3
                                                  third_party/ggml)
      target_link_libraries(maya-hy4 PRIVATE maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target}
                                             Threads::Threads)
      if(MAYA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        set(_hy4_sm12x_a "")
        foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
          string(REGEX REPLACE "-.*$" "" _base "${_a}")
          if(_base STREQUAL "120" OR _base STREQUAL "120a")
            list(APPEND _hy4_sm12x_a "120a-real")
          elseif(_base STREQUAL "121" OR _base STREQUAL "121a")
            list(APPEND _hy4_sm12x_a "121a-real")
          endif()
        endforeach()
        list(REMOVE_DUPLICATES _hy4_sm12x_a)
        if(_hy4_sm12x_a)
          add_library(maya_hy4_sm120a STATIC src/hy4/hy4_sm120a.cu)
          target_include_directories(maya_hy4_sm120a PRIVATE ${_maya_gpu_include_directories} include src/hy4)
          set_target_properties(maya_hy4_sm120a PROPERTIES CUDA_ARCHITECTURES "${_hy4_sm12x_a}"
                                                           POSITION_INDEPENDENT_CODE ON)
          target_link_libraries(maya-hy4 PRIVATE maya_hy4_sm120a)
          target_compile_definitions(maya-hy4 PRIVATE MAYA_HY4_HAS_SM120A=1)
          message(STATUS "Maya: maya-hy4 native Blackwell NVFP4 kernels enabled (CUDA_ARCHITECTURES=${_hy4_sm12x_a})")
        endif()
      endif()
      # (DS4_IQ_MIN_FORMS: on AMD the K-quants' minimum term rounded one way in the token and the window kernels -
      #  ds4_iq.cu's kMinG ..; a verify window's rows are then the rows the tokens get one at a time)
      # (DS4_IQ_RDNA4_PF_AUTO: ds4_rdna_pf.inc's prompt kernels on RDNA 4 as on RDNA 3 - maya-ds4 keeps them off there, #2031)
      target_compile_definitions(maya-hy4 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS DS4_IQ_RDNA4_PF_AUTO)
      # the CPU lane kernels' build: a hash of their sources (maya-hy4 remembers per PC whether its 4-bit expert
      # copies pay, by this too - changed kernels are measured again); a change to one of them configures again
      file(GLOB _hy4_lane_src src/hy4/hy4_lane.cpp src/hy4/hy4_lane.hpp src/hy4/hy4_lane_wave.hpp src/ds4/ds4_iq_cpu.* src/ds4/ds4_iq512_kern.inc
           src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc include/maya/kernels/cpu/iq*.hpp)
      list(SORT _hy4_lane_src)
      set(_hy4_lane_sum "")
      foreach(_f IN LISTS _hy4_lane_src)
        file(MD5 "${_f}" _h)
        string(APPEND _hy4_lane_sum "${_h}")
      endforeach()
      string(MD5 _hy4_lane_sum "${_hy4_lane_sum}")
      string(SUBSTRING "${_hy4_lane_sum}" 0 12 _hy4_lane_sum)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_lane_src})
      set_property(SOURCE src/hy4/hy4_lane.cpp APPEND PROPERTY COMPILE_DEFINITIONS HY4_LANE_KERNELS=k${_hy4_lane_sum})
      # maya-hy4's CPU lane alone (no GPU, no model): a call's time / GB/s by expert format and a hash of its
      # outputs, to compare the lane's row forms bit for bit across runs (built by name)
      add_executable(hy4_lane_bench EXCLUDE_FROM_ALL tests/hy4_lane_bench.cpp src/hy4/hy4_lane.cpp src/ds4/ds4_iq_cpu.cpp
                                    src/ds4/ds4_gguf_cpu.cpp)
      target_include_directories(hy4_lane_bench PRIVATE include src/hy4 third_party/ggml)
      target_link_libraries(hy4_lane_bench PRIVATE maya_kernels_cpu Threads::Threads)
      target_compile_definitions(hy4_lane_bench PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
      if(MAYA_BUILD_TESTS)
        # maya-hy4's routed experts (no model): the token, window and prompt forms on ds4_iq's kernels against
        # per-matrix GEMVs, in Hy4-flash's types (Q4_K / Q6_K, and the MTP block's Q8_0)
        add_executable(hy4_experts_test tests/hy4_experts_test.cu src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp
                                        src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
        target_include_directories(hy4_experts_test PRIVATE ${_maya_gpu_include_directories} include src/hy4
                                                           third_party/ggml)
        target_link_libraries(hy4_experts_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
        target_compile_definitions(hy4_experts_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
        add_test(NAME hy4_experts_test COMMAND hy4_experts_test)
        # maya-hy4's own kernels (no model): hyper-connections, the latent cache and MLA attention with sinks, the
        # router, the indexer's pools / scores / picks, Engram - against double-precision host references
        add_executable(hy4_kernels_test tests/hy4_kernels_test.cu src/hy4/hy4_kernels.cu)
        target_include_directories(hy4_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
        target_link_libraries(hy4_kernels_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME hy4_kernels_test COMMAND hy4_kernels_test)
        # ... HY4_LEND's lent slots through group_experts' other two kernels (its choice is read from the environment)
        add_test(NAME hy4_kernels_test_lend_par COMMAND hy4_kernels_test lend)
        set_tests_properties(hy4_kernels_test_lend_par PROPERTIES ENVIRONMENT "HY4_GROUP_PAR2=0")
        add_test(NAME hy4_kernels_test_lend_serial COMMAND hy4_kernels_test lend)
        set_tests_properties(hy4_kernels_test_lend_serial PROPERTIES ENVIRONMENT "HY4_GROUP_SERIAL=1")
        add_executable(hy4_ablate_test tests/hy4_ablate_test.cu src/hy4/hy4_kernels.cu)
        target_include_directories(hy4_ablate_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
        target_link_libraries(hy4_ablate_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME hy4_ablate_test COMMAND hy4_ablate_test)
        set_tests_properties(hy4_ablate_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        if(MAYA_ENABLE_CUDA)
          add_executable(hy4_attn_fp8_kernels_test tests/hy4_attn_fp8_kernels_test.cu src/hy4/hy4_kernels.cu)
          target_include_directories(hy4_attn_fp8_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
          target_link_libraries(hy4_attn_fp8_kernels_test PRIVATE ${_maya_gpu_runtime_target})
          add_test(NAME hy4_attn_fp8_kernels_test COMMAND hy4_attn_fp8_kernels_test)
          set_tests_properties(hy4_attn_fp8_kernels_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endif()
        add_executable(hy4_vision_test tests/hy4_vision_test.cu)
        target_include_directories(hy4_vision_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
        target_link_libraries(hy4_vision_test PRIVATE ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target})
        add_test(NAME hy4_vision_test COMMAND hy4_vision_test)
        set_tests_properties(hy4_experts_test PROPERTIES TIMEOUT 300)
      endif()
    endif()
    if(MAYA_BUILD_TESTS)
      # maya-mm3's EXL3 kernels against the scalar CPU reference (random matrices, no model): exl3_test's cases with
      # swigluoai, the Volta / Turing tensor-core tiles and the FP16 GEMM path before sm_80
      add_executable(mm3_exl3_test tests/mm3_exl3_test.cu src/mm3/mm3_exl3.cu ${_mm3_gguf_sources})
      target_include_directories(mm3_exl3_test PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
      target_link_libraries(mm3_exl3_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target}
                            ${_maya_gpu_blas_target})
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
        target_link_libraries(mm3_exl3_test PRIVATE roc::hipblaslt)
      endif()
      target_compile_definitions(mm3_exl3_test PRIVATE MAYA_DS4_IQ_ONLY)
      add_test(NAME mm3_exl3_test COMMAND mm3_exl3_test)
      set_tests_properties(mm3_exl3_test PROPERTIES TIMEOUT 300)
      # the GGUF weights (no model): the dense types' values, rows and GEMVs against ggml's dequantize_row_*, the GEMMs,
      # the routed experts with swigluoai (gate and up of one type and of two) on the token / window / prompt paths
      # against a double reference and each other, and the CPU lane's GGUF experts against the device's
      add_executable(mm3_gguf_test tests/mm3_gguf_test.cu src/mm3/mm3_exl3.cu src/mm3/mm3_cpu.cpp
                                   ${_mm3_gguf_sources} ${_mm3_gguf_cpu_sources})
      target_include_directories(mm3_gguf_test PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
      target_link_libraries(mm3_gguf_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target}
                            ${_maya_gpu_blas_target})
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
        target_link_libraries(mm3_gguf_test PRIVATE roc::hipblaslt)
      endif()
      target_compile_definitions(mm3_gguf_test PRIVATE MAYA_DS4_IQ_ONLY)
      add_test(NAME mm3_gguf_test COMMAND mm3_gguf_test)
      set_tests_properties(mm3_gguf_test PROPERTIES TIMEOUT 600)
      # iq_mmvq's multi-column path against single-column calls: every supported IQ format and width, compared
      # in raw bits (no model).  The block index is outermost there, so a batch reads each weight block once.
      add_executable(iq_mmvq_parity_test tests/iq_mmvq_parity_test.cu)
      target_include_directories(iq_mmvq_parity_test PRIVATE ${_maya_gpu_include_directories} include)
      target_link_libraries(iq_mmvq_parity_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
      add_test(NAME iq_mmvq_parity_test COMMAND iq_mmvq_parity_test)
      set_tests_properties(iq_mmvq_parity_test PROPERTIES TIMEOUT 300)

      # the K / V caches in every format (BF16, INT8, FP8, FP4, mixed; rows rotated or not) and the sparse attention
      # over them: exact over the decoded rows, KV streaming the same bits, each format's error (no model)
      add_executable(mm3_kv_test tests/mm3_kv_test.cu src/mm3/mm3_kernels.cu)
      target_include_directories(mm3_kv_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
      target_link_libraries(mm3_kv_test PRIVATE ${_maya_gpu_runtime_target})
      add_test(NAME mm3_kv_test COMMAND mm3_kv_test)
      set_tests_properties(mm3_kv_test PROPERTIES TIMEOUT 600)
      if(NOT WIN32 OR MAYA_ENABLE_HIP)
        # maya-mm3's kernels against F64 host references: the candidates' top-k, the INT8 / rotated K / V attention and
        # its split, the sampled draft step, the pipeline's waits (no model)
        add_executable(mm3_kernels_test tests/mm3_kernels_test.cu src/mm3/mm3_kernels.cu)
        target_include_directories(mm3_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
        target_link_libraries(mm3_kernels_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME mm3_kernels_test COMMAND mm3_kernels_test)
        set_tests_properties(mm3_kernels_test PROPERTIES TIMEOUT 600)
        # the copies between two GPUs (src/mm3/mm3_link.cuh: peer only where tested, else the driver's, else host
        # memory) both ways in every mode, against the bytes written (no model; one GPU: skipped)
        add_executable(mm3_link_test tests/mm3_link_test.cu)
        target_include_directories(mm3_link_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
        target_link_libraries(mm3_link_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME mm3_link_test COMMAND mm3_link_test)
        set_tests_properties(mm3_link_test PROPERTIES TIMEOUT 300 LABELS gpu)
      endif()
      if(NOT WIN32)
        # the CPU lane's one-dispatch schedule against its four phases on random EXL3 sub-experts: the same bits
        # (its own stubs of expert_layout.cpp / pool.cpp: the shared CPU EXL3 kernels' source alone, not the library)
        add_executable(mm3_lane_test tests/mm3_lane_test.cpp src/mm3/mm3_cpu.cpp src/kernels/cpu/exl3_cpu.cpp)
        target_include_directories(mm3_lane_test PRIVATE include src/mm3)
        target_compile_options(mm3_lane_test PRIVATE -mavx2 -mfma -mf16c)
        target_link_libraries(mm3_lane_test PRIVATE Threads::Threads)
        add_test(NAME mm3_lane_test COMMAND mm3_lane_test)
        set_tests_properties(mm3_lane_test PROPERTIES TIMEOUT 600)
        # the sampler (mm3_sample.hpp): candidates' distributions, penalties, speculative sampling's exactness
        add_executable(mm3_sampler_test tests/mm3_sampler_test.cpp)
        target_include_directories(mm3_sampler_test PRIVATE include src/mm3)
        add_test(NAME mm3_sampler_test COMMAND mm3_sampler_test)
        set_tests_properties(mm3_sampler_test PROPERTIES TIMEOUT 300)
        # the CPU lane's arithmetic (mm3_lane_plan.hpp): default workers with / without SMT, decode's re-timing
        add_executable(mm3_lane_plan_test tests/mm3_lane_plan_test.cpp)
        target_include_directories(mm3_lane_plan_test PRIVATE src/mm3)
        add_test(NAME mm3_lane_plan_test COMMAND mm3_lane_plan_test)
        # --parallel's choice of conversation (mm3_slots.hpp): a short shared start never takes a long one's cache
        add_executable(mm3_slots_test tests/mm3_slots_test.cpp)
        target_include_directories(mm3_slots_test PRIVATE src/mm3)
        add_test(NAME mm3_slots_test COMMAND mm3_slots_test)
        # a router that picked no expert (mm3_wscan.hpp, #672): its input's statistics, the stored weights' NaN / Inf
        add_executable(mm3_wscan_test tests/mm3_wscan_test.cpp)
        target_include_directories(mm3_wscan_test PRIVATE src/mm3)
        add_test(NAME mm3_wscan_test COMMAND mm3_wscan_test)
      endif()
    endif()
    if(_mm3_filter)
      foreach(_t maya-mm3 mm3_exl3_test mm3_gguf_test mm3_kv_test mm3_kernels_test)
        if(TARGET ${_t})
          set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_mm3_archs}")
        endif()
      endforeach()
      message(STATUS "Maya: maya-mm3 for ${_mm3_archs}")
    endif()
  endif()
  # Ling-3.2-air (llama.cpp's bailingmoe3): its own engine (src/ling) on maya-ds4's ggml block-type GEMVs
  # (src/ds4/ds4_iq), maya-hy4's small kernels and maya_kernels' GLM KDA pieces; NVIDIA sm_70+ on Linux and Windows,
  # AMD (HIP, through include/maya/hip_compat as maya-hy4 / maya-ds4; the tensor-core MLA decode kernel is CUDA's
  # only) on Linux.  Windows + NVIDIA: built by default since v1.1.83 with MSVC + CUDA, as maya-ik2 and maya-hy4 -
  # MAYA_LING_WINDOWS=OFF leaves it out; its Windows OS layer: src/ling/ling_sys.hpp
  option(MAYA_LING_WINDOWS "Build maya-ling on Windows with NVIDIA" ON)
  set(_ling_os OFF)
  if(NOT WIN32 OR MAYA_LING_WINDOWS)
    set(_ling_os ON)
  endif()
  set(_ling_archs "")
  set(_ling_filter OFF)
  if(MAYA_ENABLE_CUDA AND _ling_os AND _maya_archs)
    set(_ling_filter ON)
    set(_ling_in "${_maya_archs}")
    if(_ling_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
      set(_ling_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
    elseif(_ling_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
      set(_ling_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
    endif()
    foreach(_a IN LISTS _ling_in)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+[a-z]?$")
        set(_ling_filter OFF)
      else()
        string(REGEX REPLACE "[^0-9].*$" "" _num "${_base}")
        if(NOT _num LESS 70)
          list(APPEND _ling_archs "${_a}")
        endif()
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _ling_archs)
    if(_ling_filter AND NOT _ling_archs)
      message(STATUS "Maya: maya-ling not built - it needs sm_70 or newer, arch ${_maya_archs}")
    endif()
  elseif(MAYA_ENABLE_CUDA AND NOT _ling_os)
    message(STATUS "Maya: maya-ling not built on Windows (MAYA_LING_WINDOWS=OFF)")
  endif()
  if(MAYA_ENABLE_HIP AND WIN32)
    message(STATUS "Maya: maya-ling not built for AMD on Windows for now")
  endif()
  if(_ling_os AND ((MAYA_ENABLE_CUDA AND (_ling_archs OR NOT _ling_filter)) OR (MAYA_ENABLE_HIP AND NOT WIN32)))
    add_executable(maya-ling src/ling/ling_main.cu src/ling/ling_model.cu src/ling/ling_kernels.cu src/ling/ling_vision.cu
                             src/ling/ling_parity.cpp
                             src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp
                             src/kernels/cuda/glmd_dec.cu src/kernels/cuda/glmd_batch.cu
                             src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_lane_parity.cpp
                             src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_lt.cu)
    if(MSVC)   # (no contraction either way: the CPU lane's rows must match the GPU's bit for bit)
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    else()
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    target_include_directories(maya-ling PRIVATE ${_maya_gpu_include_directories} include src/ling src/hy4
                                                 src/ds4 src/mm3 src/kernels/cuda third_party/ggml)
    target_link_libraries(maya-ling PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target}
                                            ${_maya_gpu_blas_target} Threads::Threads)
    # MAYA_LING_SWIGLU: the post-SiLU clamp (a negative limit) in the shared kernel sources (ds4_iq.cu, ds4_iq_cpu.cpp,
    # ds4_lane_parity.cpp, ds4_par_exp.h) - defined for this target ONLY, so every other engine compiles exactly the
    # sources it had before Ling
    target_compile_definitions(maya-ling PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
    if(_ling_filter)
      set_target_properties(maya-ling PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
    endif()
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (ds4_lt.cu's dense GEMMs on AMD, as maya-hy4's)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(maya-ling PRIVATE roc::hipblaslt)
    endif()
    if(MAYA_BUILD_TESTS)
      add_executable(ling_kernels_test tests/ling_kernels_test.cu src/ling/ling_kernels.cu)
      target_include_directories(ling_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/ling src/hy4)
      target_link_libraries(ling_kernels_test PRIVATE ${_maya_gpu_runtime_target})
      if(_ling_filter)
        set_target_properties(ling_kernels_test PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
      endif()
      add_test(NAME ling_kernels_test COMMAND ling_kernels_test)
      # the routed experts whose gate and up are of different types (Maya-M / Maya-L), ds4_iq.cu built as maya-ling
      # builds it: the token / window / prompt-set paths against a double reference on ggml's dequantized rows (no model)
      add_executable(ling_mixed_gu_test tests/ling_mixed_gu_test.cu src/ds4/ds4_iq.cu)
      target_include_directories(ling_mixed_gu_test PRIVATE ${_maya_gpu_include_directories} include src/ds4
                                                            third_party/ggml)
      target_link_libraries(ling_mixed_gu_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
      target_compile_definitions(ling_mixed_gu_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
      if(_ling_filter)
        set_target_properties(ling_mixed_gu_test PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
      endif()
      add_test(NAME ling_mixed_gu_test COMMAND ling_mixed_gu_test)
      set_tests_properties(ling_mixed_gu_test PROPERTIES TIMEOUT 600)
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND _ling_os)
    add_executable(ling_unit_test tests/ling_unit_test.cpp)
    target_include_directories(ling_unit_test PRIVATE include src/ling src/ds4)
    target_link_libraries(ling_unit_test PRIVATE Threads::Threads)
    add_test(NAME ling_unit_test COMMAND ling_unit_test)
  endif()

  if(MAYA_ENABLE_HIP)
    enable_testing()
    set(_maya_hip_tests)
    # Optional real-weight fixture test; see docs/EXL3-HELPER.md for the fixture format and invocation.
    add_executable(hip_ds4_exl3_helper EXCLUDE_FROM_ALL tests/hip/ds4_exl3_helper.cpp)
    target_link_libraries(hip_ds4_exl3_helper PRIVATE maya_kernels maya_hip_runtime)
    add_executable(ds4_peer_allreduce_test EXCLUDE_FROM_ALL tests/ds4_peer_allreduce_test.cu
                       src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_peer_calibrate.cu)
    target_include_directories(ds4_peer_allreduce_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    target_link_libraries(ds4_peer_allreduce_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(hip_expert_kernel_bench tests/hip/expert_kernel_bench.cpp)
    target_include_directories(hip_expert_kernel_bench PRIVATE third_party/ggml)
    target_link_libraries(hip_expert_kernel_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME hip_expert_kernel_parity COMMAND hip_expert_kernel_bench --parity-only)
    set_tests_properties(hip_expert_kernel_parity PROPERTIES TIMEOUT 120)
    # the dense GEMV (mv) at the decode shapes: the RDNA3 kernel against the originals, bit for bit
    add_executable(glm_mv_bench tests/hip/glm_mv_bench.cu)
    target_include_directories(glm_mv_bench PRIVATE third_party/ggml)
    target_link_libraries(glm_mv_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME glm_mv_parity COMMAND glm_mv_bench --parity-only)
    set_tests_properties(glm_mv_parity PROPERTIES TIMEOUT 120)
    # the decode attention's indexer scores and MLA split attention: the take-two kernels against the originals, bit for bit
    add_executable(glm_attn_bench tests/hip/glm_attn_bench.cu)
    target_link_libraries(glm_attn_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME glm_attn_parity COMMAND glm_attn_bench --parity-only)
    set_tests_properties(glm_attn_parity PROPERTIES TIMEOUT 120)
    add_executable(ds4_attention_layout_bench EXCLUDE_FROM_ALL tests/ds4_attention_layout_bench.cu src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_attention_layout_bench PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    target_link_libraries(ds4_attention_layout_bench PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(mm3_attn_bench EXCLUDE_FROM_ALL tests/hip/mm3_attn_bench.cu src/mm3/mm3_kernels.cu)
    target_include_directories(mm3_attn_bench PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    target_link_libraries(mm3_attn_bench PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE maya_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _maya_hip_tests hip_expert_cache_staging)
    # MAYA_GLM_EXPERT_HELPER=link: the GLM expert helper as a program of its own (a CUDA lead + this AMD GPU, Linux)
    add_executable(maya-glm-helper src/program/glm_helper_server.cpp)
    target_include_directories(maya-glm-helper PRIVATE third_party/ggml)
    target_link_libraries(maya-glm-helper PRIVATE maya_engine maya_prefill)
    add_executable(hip_glm_expert_helper tests/hip/glm_expert_helper.cpp)
    target_include_directories(hip_glm_expert_helper PRIVATE third_party/ggml)
    target_link_libraries(hip_glm_expert_helper PRIVATE maya_engine)
    add_test(NAME hip_glm_expert_helper COMMAND hip_glm_expert_helper)
    set_tests_properties(hip_glm_expert_helper PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE maya_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _maya_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _maya_hip_tests hip_handoff)
      add_executable(hip_glm_handoff tests/hip/glm_handoff.cpp)
      target_link_libraries(hip_glm_handoff PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_glm_handoff COMMAND hip_glm_handoff)
      list(APPEND _maya_hip_tests hip_glm_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/glm_peer_mailbox.cpp")
      add_executable(hip_glm_peer_mailbox tests/hip/glm_peer_mailbox.cpp)
      target_link_libraries(hip_glm_peer_mailbox PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_glm_peer_mailbox COMMAND hip_glm_peer_mailbox)
      list(APPEND _maya_hip_tests hip_glm_peer_mailbox)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/glm_prefill_attention.cpp")
      add_executable(hip_glm_prefill_attention tests/hip/glm_prefill_attention.cpp)
      target_link_libraries(hip_glm_prefill_attention PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_glm_prefill_attention COMMAND hip_glm_prefill_attention)
      list(APPEND _maya_hip_tests hip_glm_prefill_attention)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _maya_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _maya_hip_tests hip_prefill_native_batch)
    endif()
    if(MAYA_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE maya_prefill maya_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _maya_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(_maya_hip_tests)
      set_tests_properties(${_maya_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_executable(iq1_s_parity src/kernels/iq1_s_parity.cpp)
  target_include_directories(iq1_s_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(iq1_s_parity PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
  add_test(NAME iq1_s_parity COMMAND iq1_s_parity)
  # not a ctest: needs 2 GPUs + peer access; run by hand when a driver wedges on P2P (see NEXT-STEPS.md)
  add_executable(peer_probe src/kernels/peer_probe.cu)
  target_include_directories(peer_probe PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(peer_probe PRIVATE ${_maya_gpu_runtime_target})
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(glm_hc_parity src/kernels/glm_hc_parity.cpp)
  target_include_directories(glm_hc_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_hc_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_hc_parity COMMAND glm_hc_parity --selftest)

  add_executable(router_sigmoid_parity src/kernels/router_sigmoid_parity.cpp)
  target_include_directories(router_sigmoid_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(router_sigmoid_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME router_sigmoid_parity COMMAND router_sigmoid_parity --selftest)

  add_executable(glm_kda_parity src/kernels/glm_kda_parity.cpp)
  target_include_directories(glm_kda_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_kda_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_kda_parity COMMAND glm_kda_parity --selftest)

  add_executable(glm_ffn_parity src/kernels/glm_ffn_parity.cpp)
  target_include_directories(glm_ffn_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_ffn_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_ffn_parity COMMAND glm_ffn_parity --selftest)

  add_executable(glm_dsa_parity src/kernels/glm_dsa_parity.cpp)
  target_include_directories(glm_dsa_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_dsa_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_dsa_parity COMMAND glm_dsa_parity --selftest)

  # KV streaming of the DSA latent cache (glm_kv_stream.hpp): streamed vs resident attention, bitwise (GPU, synthetic)
  add_executable(glm_kv_stream_parity src/kernels/glm_kv_stream_parity.cpp)
  target_include_directories(glm_kv_stream_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_kv_stream_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_kv_stream_parity COMMAND glm_kv_stream_parity --selftest)

  add_executable(glm_layer_parity src/kernels/glm_layer_parity.cpp)
  target_include_directories(glm_layer_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_layer_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_layer_parity COMMAND glm_layer_parity --selftest)
  set_tests_properties(glm_layer_parity PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # On HIP the GLM prompt GEMMs can go through maya::prefill::Gemm (hipBLASLt), so the GLM binaries link
  # maya_prefill after maya_engine, as `strata` does.
  if(MAYA_ENABLE_HIP)
    set(_maya_gpu_glm_libs maya_engine maya_prefill)
  else()
    set(_maya_gpu_glm_libs maya_engine)
  endif()
  add_executable(glm_model_test src/core/glm_model_test.cpp)
  target_include_directories(glm_model_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_model_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  add_test(NAME glm_model_test COMMAND glm_model_test --selftest)
  set_tests_properties(glm_model_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # the 45-layer big fixture: its 1.2 GB GGUF is generated into the build tree by a ctest
  # fixture (far too large to commit); the f64 expectation IS committed (data/glm5-big-dumps)
  add_executable(glm_model_big_test src/core/glm_model_big_test.cpp)
  if(NOT WIN32)   # pread / unistd.h
    add_executable(glm_cpu_bench src/core/glm_cpu_bench.cpp)
    target_link_libraries(glm_cpu_bench PRIVATE maya_kernels_cpu)
  endif()
  # the unified-memory pool/RAM-tier sizing policy (host only)
  add_executable(glm_memory_test tests/glm_memory_test.cpp)
  add_test(NAME glm_memory_test COMMAND glm_memory_test)
  # Windows with an NVIDIA card: the pinning's margin under the process's budget and its steps down after a refused pin
  # (include/maya/core/win_pin_plan.hpp; host only, a pretended budget and refusal - runs on every system)
  add_executable(win_pin_plan_test tests/win_pin_plan_test.cpp)
  target_include_directories(win_pin_plan_test PRIVATE include)
  add_test(NAME win_pin_plan_test COMMAND win_pin_plan_test)
  # the devices of a layer split beside the expert helper (host only)
  add_executable(glm_split_devices_test tests/glm_split_devices_test.cpp)
  target_include_directories(glm_split_devices_test PRIVATE include)
  add_test(NAME glm_split_devices_test COMMAND glm_split_devices_test)
  # automatic Volta sm_70 TP=3 selection logic (host only)
  add_executable(glm_tp_auto_test tests/glm_tp_auto_test.cpp)
  target_include_directories(glm_tp_auto_test PRIVATE include)
  add_test(NAME glm_tp_auto_test COMMAND glm_tp_auto_test)
  # GLM Ampere safety opt-out policies (#1688, host only)
  add_executable(glm_ampere_safety_test tests/glm_ampere_safety_test.cpp)
  target_include_directories(glm_ampere_safety_test PRIVATE include)
  add_test(NAME glm_ampere_safety_test COMMAND glm_ampere_safety_test)
  add_executable(glm_pack_test src/core/glm_pack_test.cpp)
  target_include_directories(glm_pack_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_pack_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  target_include_directories(glm_model_big_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_model_big_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    add_test(NAME glm_model_big_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_big_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_gen PROPERTIES FIXTURES_SETUP glm5_big_gguf)
    add_test(NAME glm_model_big_test
             COMMAND glm_model_big_test ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_test PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                         FIXTURES_REQUIRED glm5_big_gguf)
  endif()

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `maya_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is checked INSIDE the
  # test: an absent file makes it a SKIP that names the file (exit 77), a truncated or incompatible one a failure.
  # A test that passes by finding nothing to compare is the failure mode this project keeps re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  set(MAYA_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${MAYA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${MAYA_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # an input that is not on the PC: skipped (77, the missing file named - never a pass); a broken one still fails
  set_tests_properties(ple_parity PROPERTIES SKIP_RETURN_CODE 77)

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
  add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
  target_include_directories(native_mmvq_multi PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(native_mmvq_multi PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE maya_core ${_maya_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(MAYA_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND strata-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND strata-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `maya_core` and not `maya_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE maya_core ${_maya_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(MAYA_ENABLE_CUDA AND MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(MAYA_ENABLE_CUDA)
    set(MAYA_CUDA_TESTS ON)
  endif()
endif()

# ---- maya_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `maya_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(maya_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(maya_spec PUBLIC include)
if(MAYA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE maya_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE maya_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE maya_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  # the cost-aware window (maya-ds4's DS4_DRAFT_COST=1): synthetic round times and acceptance, the lookup unchanged
  add_executable(draft_cost_test src/spec/draft_cost_test.cpp)
  target_link_libraries(draft_cost_test PRIVATE maya_spec)
  add_test(NAME draft_cost_test COMMAND draft_cost_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # the allocation failures the recovery recognizes: a prompt-path failure ends the request, not the process
  # (header-only, no library to link)
  add_executable(prefill_failure_test src/prefill/failure_test.cpp)
  target_include_directories(prefill_failure_test PRIVATE include)
  add_test(NAME prefill_failure_test COMMAND prefill_failure_test)
  # GLM event polling policy (#1696: immediate exit on completion, yield-only on Windows, 50 us backoff on POSIX)
  add_executable(glm_event_wait_test tests/glm_event_wait_test.cpp)
  target_include_directories(glm_event_wait_test PRIVATE include)
  add_test(NAME glm_event_wait_test COMMAND glm_event_wait_test)
endif()

set(_maya_cpu_sources src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
                        src/kernels/cpu/exl3_ref.cpp)
if(MAYA_CPU_X86)
  list(APPEND _maya_cpu_sources src/kernels/cpu/expert.cpp src/kernels/cpu/q2_avx2.cpp
       src/kernels/cpu/exl3_cpu.cpp)
else()
  list(APPEND _maya_cpu_sources src/kernels/cpu/portable.cpp)
endif()
add_library(maya_kernels_cpu STATIC ${_maya_cpu_sources})
target_include_directories(maya_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MAYA_CPU_X86 AND MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(MAYA_CPU_X86)
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  # A toolchain whose assembler has no VNNI (#535: Rocky Linux 9's GCC 11 + binutils 2.35, "unsupported instruction
  # `vpdpbusd'") builds the kernel with AVX512-BW's u8 x s8 dot products instead - the same sums (expert.cpp) - and
  # MAYA_CPU_VNNI_EMULATE=ON chooses that on any toolchain (tests)
  option(MAYA_CPU_VNNI_EMULATE "CPU expert kernel: AVX512-BW in place of VNNI's dot products" OFF)
  include(CheckCXXSourceCompiles)
  # ... and the GGUF experts' CPU rows (src/ds4/ds4_gguf_cpu.cpp) have an AVX-VNNI tier (VEX-encoded vpdpbusd), which
  # the same assemblers refuse: without it that tier is left out (MAYA_NO_AVXVNNI) and the AVX2 one runs in its place;
  # the same for the IQ2 / IQ3 rows' AVX-VNNI form (src/kernels/cpu/iq2v_rows.cpp, iq3v_rows.cpp: VEX vpdpwssd)
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mavxvnni")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_avx_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_TOOLCHAIN_AVXVNNI)
  unset(CMAKE_REQUIRED_FLAGS)
  if(NOT MAYA_TOOLCHAIN_AVXVNNI)
    message(STATUS "Maya: the assembler has no AVX-VNNI - the GGUF experts' CPU rows are built without that tier")
    add_compile_definitions(MAYA_NO_AVXVNNI)
  endif()
  set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_epi32(a, b, c); }
__m512i g(__m512i a, __m512i b, __m512i c) { return _mm512_dpbusd_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_CPU_VNNI_ASM)
  unset(CMAKE_REQUIRED_FLAGS)
  if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  else()
    if(NOT MAYA_CPU_VNNI_EMULATE)
      message(STATUS "Maya: the compiler or its assembler has no AVX512-VNNI - the CPU expert kernel uses AVX512-BW's "
                     "dot products (the same sums)")
    endif()
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma"
                                           COMPILE_DEFINITIONS "MAYA_CPU_DPBUSD_BW=1")
  endif()
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
find_package(Threads REQUIRED)
target_link_libraries(maya_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DMAYA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
option(MAYA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
set(MAYA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(MAYA_PREFILL_MMQ AND NOT MAYA_NATIVE_EXPERTS)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(MAYA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(MAYA_CPU_ARM64)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(NOT GGML_CPU_ARM_ARCH)
      set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "ggml-cpu ARM arch flags" FORCE)
    endif()
  elseif(MAYA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
    if(MAYA_CPU_X86 AND MAYA_WIN_CPU_FEATURES)
      string(TOLOWER "${MAYA_WIN_CPU_FEATURES}" _maya_wcf)
      string(REPLACE "," ";" _maya_wcf "${_maya_wcf}")
      if("avx512" IN_LIST _maya_wcf)
        set(GGML_AVX512 ON CACHE BOOL "" FORCE)
      endif()
    endif()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    if(MSVC AND MAYA_CPU_X86)
      # ggml-cpu's AVX2/FMA choice from the CPU itself, not from test programs Smart App Control can block
      include(cmake/win_cpu_guard.cmake)
      maya_win_cpu_guard_seed()
    endif()
  endif()
  if(MAYA_GGML_DIR)
    add_subdirectory(${MAYA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(strata_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(strata_llamacpp)
    if(NOT strata_llamacpp_POPULATED)
      FetchContent_Populate(strata_llamacpp)
    endif()
    add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  if(COMMAND maya_win_cpu_guard_check)
    maya_win_cpu_guard_check()
  endif()
  if(MAYA_CPU_PPC64 AND TARGET ggml-cpu)
    # ggml-cpu picks -mcpu from /proc/cpuinfo when GGML_NATIVE is on (a POWER9 host gets -mcpu=power9, which enables
    # the VSX paths its quants.c guards with __POWER9_VECTOR__); its `vector` keyword needs the GNU extensions the
    # file-scope CMAKE_CXX_EXTENSIONS OFF would otherwise take away
    set_target_properties(ggml-cpu PROPERTIES CXX_EXTENSIONS ON)
  endif()
  # part of maya_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  if(MAYA_CPU_X86)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                             src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx512.cpp
                                             src/kernels/cpu/iq_avx512_one.cpp src/kernels/cpu/iq2v_rows.cpp
                                             src/kernels/cpu/iq3v_rows.cpp src/kernels/cpu/iq1v_rows.cpp
                                             src/kernels/cpu/iq_avx1.cpp)
  else()
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp)
  endif()
  target_include_directories(maya_kernels_cpu PRIVATE third_party/ggml)
  if(MAYA_CPU_X86 AND MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # Match the non-MSVC no-contraction mode: IQ1_M's subnormal-scale parity checks need it too.
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # (the second-generation IQ2 rows: VEX encodings throughout - without /arch the compiler's own SSE code beside
    #  them cost a third of their speed on Golden Cove.  Their AVX-512 forms are compiled on their own under
    #  /arch:AVX512 (the *_z.cpp files, MAYA_IQV_SPLIT): under /arch:AVX2 they ran at about half their speed, so the
    #  CPU's pick took AVX2 forms that lose once every thread runs - Windows decode -40% on a 48-thread Xeon, #1235.
    #  The caller runs each form only where the CPU takes it)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/iq2v_rows_z.cpp src/kernels/cpu/iq3v_rows_z.cpp)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq2v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    # (the second-generation IQ3_XXS / IQ4_XS / 4-bit IQ2_XXS rows: the same, for the same reason)
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq3v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
  elseif(MAYA_CPU_X86)
    # (the second-generation IQ2 rows: each function's instruction set its own, no contraction)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
      set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    else()
      set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
                                  COMPILE_DEFINITIONS "MAYA_NO_AVX512VNNI=1")
    endif()
    # (no VNNI / VBMI needed - cpu_avx512bw_ok() is enough to run them; no FP contraction: their sums must take
    # ggml-cpu's float steps exactly, see iq_avx512.cpp)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # the 128-bit rows for AVX without AVX2 (Sandy / Ivy Bridge; run only where cpu_avx1_ok() says so): no FMA, no
    # contraction - ggml-cpu's __AVX__ dots multiply and add apart; F16C only in the instances CPUID allows
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-msse4.1;-mssse3;-mf16c;-ffp-contract=off")
    # the one-token IQ2_XXS rows: VBMI's multishift and BMI2's pdep (run only where cpu_avx512_ok() and BMI2 say so)
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
    # (AVX-512F/BW only: Skylake-SP Xeons have no VNNI, and this kernel does not need it)
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  target_link_libraries(maya_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(maya_kernels_cpu PUBLIC MAYA_NATIVE_EXPERTS=1)
  # DeepSeek's DSpark markov head as Q8_0 blocks (DS4_MARKOV_Q8, src/ds4/ds4_markov_q8.hpp) byte for byte against
  # ggml's quantize_row_q8_0_ref, a head group member's rows against the whole head's (no GPU)
  add_executable(ds4_markov_q8_test tests/ds4_markov_q8_test.cpp)
  target_include_directories(ds4_markov_q8_test PRIVATE include)
  target_link_libraries(ds4_markov_q8_test PRIVATE ggml-base)
  add_executable(ds4_mtp_cache_test tests/ds4_mtp_cache_test.cpp)
  target_include_directories(ds4_mtp_cache_test PRIVATE include)
  if(MAYA_BUILD_TESTS)
    add_test(NAME ds4_markov_q8_test COMMAND ds4_markov_q8_test)
    add_test(NAME ds4_mtp_cache_test COMMAND ds4_mtp_cache_test)
    # GLM's split-base expert rows (the CPU lane on a GGUF's own gate/up/down tensors) vs the contiguous blob path
    add_executable(native_split_test src/kernels/cpu/native_split_test.cpp)
    target_link_libraries(native_split_test PRIVATE maya_kernels_cpu)
    add_test(NAME native_split_test COMMAND native_split_test)
    # a native layer whose gate and up are of two types (Qwen3.8 UD-IQ1_S blk.18): layout, rows vs ggml-cpu, pack index
    add_executable(native_mixed_test src/kernels/cpu/native_mixed_test.cpp)
    target_link_libraries(native_mixed_test PRIVATE maya_kernels_cpu)
    add_test(NAME native_mixed_test COMMAND native_mixed_test)
    # the multi-token expert rows (iq_avx512 / iq_avx2) bit for bit against ggml-cpu's dot, and GLM's split rows for a
    # window of tokens against the same tokens one at a time
    if(MAYA_CPU_X86)   # (#471: x86-only kernels - native rows, the IQ1_S rows without pdep)
      add_executable(native_rows_exact_test src/kernels/cpu/native_rows_exact_test.cpp)
      target_link_libraries(native_rows_exact_test PRIVATE maya_kernels_cpu)
      add_test(NAME native_rows_exact_test COMMAND native_rows_exact_test)
      # the 128-bit rows for AVX without AVX2 (iq_avx1: IQ2_XXS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / Q4_K / Q5_K) bit for
      # bit against ggml-cpu's dot: edge
      # scales, subnormal sums, row ranges, the lane's split calls (passes with a note on any other CPU); --pack <dir>
      # adds a native pack's real expert rows, --bench times them against ggml's dot loop on one thread
      if(NOT WIN32)   # (pread)
        add_executable(iq_avx1_rows_test src/kernels/cpu/iq_avx1_rows_test.cpp)
        target_link_libraries(iq_avx1_rows_test PRIVATE maya_kernels_cpu)
        add_test(NAME iq_avx1_rows_test COMMAND iq_avx1_rows_test)
        set_tests_properties(iq_avx1_rows_test PROPERTIES TIMEOUT 300)
      endif()
      # DeepSeek's CPU-lane IQ1_S rows (src/ds4/ds4_iq_cpu.cpp) bit for bit against ggml-cpu's dot: the form without pdep
      # (AMD Zen / Zen+ / Zen 2's default) forced on any CPU, and the measured choice
      add_executable(ds4_iq1_rows_test tests/ds4_iq1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ds4_iq1_rows_test PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq1_rows_test PRIVATE maya_kernels_cpu)
      add_test(NAME ds4_iq1_rows_nopdep COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_nopdep PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=0)
      add_test(NAME ds4_iq1_rows_measured COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_measured PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=1)
      # maya-ling's CPU lane (the post-SiLU clamp: iq_cpu_gate_up / iq_cpu_q4x_gate_up with a negative limit, built with
      # MAYA_LING_SWIGLU as maya-ling builds that file) against ggml-cpu's dot, bit for bit.  No GPU.
      add_executable(ling_gu_clamp_test tests/ling_gu_clamp_test.cpp src/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ling_gu_clamp_test PRIVATE third_party/ggml)
      target_compile_definitions(ling_gu_clamp_test PRIVATE MAYA_LING_SWIGLU)
      target_link_libraries(ling_gu_clamp_test PRIVATE maya_kernels_cpu)
      add_test(NAME ling_gu_clamp_test COMMAND ling_gu_clamp_test)
      # the same rows' time an expert, 1 / 2 / 4 tokens, one thread and a pool (a bench, not a test: it includes the
      # source to reach the row forms)
      add_executable(ds4_iq1_bench tests/ds4_iq1_bench.cpp)
      target_include_directories(ds4_iq1_bench PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq1_bench PRIVATE maya_kernels_cpu)
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the dense GEMV for several conversations at once (mv_nt) against the one-conversation GEMV, bit for bit; the
    # second run with the generic kernel alone (synthetic weights from ggml's quantizers)
    add_executable(glm_mv_nt_test tests/glm_mv_nt_test.cu)
    target_include_directories(glm_mv_nt_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_nt_test PRIVATE maya_kernels ggml-base ${_maya_gpu_runtime_target})
    add_test(NAME glm_mv_nt_test COMMAND glm_mv_nt_test)
    add_test(NAME glm_mv_nt_generic COMMAND glm_mv_nt_test)
    set_tests_properties(glm_mv_nt_generic PROPERTIES ENVIRONMENT MAYA_GLM_MV_GENERIC=1)
    set_tests_properties(glm_mv_nt_test glm_mv_nt_generic PROPERTIES TIMEOUT 300)
  endif()
  if(MAYA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(MAYA_GGML_DIR)
      set(_maya_gg ${MAYA_GGML_DIR}/ggml)
    else()
      set(_maya_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    # The build-tree copy of ggml-cuda gets third_party/ggml/mmq-fused-swiglu.patch: fused expert SwiGLU and
    # explicit IQ1_S/IQ2_S/IQ3_S register-byte extraction. NVCC 13.2 on Windows can miscompile local byte-pointer
    # aliases into out-of-bounds codebook reads (covered by the independent CPU-dot regression).
    # Padded destination IDs in partial expert tiles are also guarded before loading shared memory.
    # The checkout stays untouched. The copy is redone when the checkout, its mmq.cuh or the patch changes. A checkout the patch
    # does not apply to builds from its own sources, and the prompt path keeps the separate SwiGLU kernel.
    set(_maya_mmq_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-fused-swiglu.patch)
    set(_maya_mmq_copy ${CMAKE_BINARY_DIR}/strata-ggml-cuda)
    file(SHA256 ${_maya_mmq_patch} _maya_mmq_patch_sha)
    file(SHA256 ${_maya_gg}/src/ggml-cuda/mmq.cuh _maya_mmq_src_sha)
    set(_maya_mmq_stamp "${_maya_gg}|${_maya_mmq_src_sha}|${_maya_mmq_patch_sha}")
    set(_maya_mmq_done "")
    if(EXISTS ${_maya_mmq_copy}/.strata-stamp)
      file(READ ${_maya_mmq_copy}/.strata-stamp _maya_mmq_done)
    endif()
    set(_maya_mmq_glu ON)
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      find_package(Git)
    endif()
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp AND NOT GIT_FOUND)
      # (a source zip without git - docs/WINDOWS.md offers one: the checkout's own MMQ sources, as for a patch that
      # does not apply)
      message(WARNING "git was not found to apply third_party/ggml/mmq-fused-swiglu.patch: the pinned MMQ sources are "
                      "built as they are, and the prompt path keeps the separate SwiGLU kernel")
      set(_maya_mmq_glu OFF)
    elseif(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      file(REMOVE_RECURSE ${_maya_mmq_copy})
      file(COPY ${_maya_gg}/src/ggml-cuda/ DESTINATION ${_maya_mmq_copy})
      # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
      # build tree)
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_maya_mmq_patch}
                      WORKING_DIRECTORY ${_maya_mmq_copy} RESULT_VARIABLE _maya_mmq_rc ERROR_VARIABLE _maya_mmq_err)
      if(_maya_mmq_rc EQUAL 0)
        file(WRITE ${_maya_mmq_copy}/.strata-stamp "${_maya_mmq_stamp}")
      else()
        message(WARNING "third_party/ggml/mmq-fused-swiglu.patch (made for the pinned ggml, third_party/ggml/VERSION.txt) "
                        "does not apply to ${_maya_gg}/src/ggml-cuda - its own MMQ sources are built and "
                        "the prompt path keeps the separate SwiGLU kernel:\n${_maya_mmq_err}")
        file(REMOVE_RECURSE ${_maya_mmq_copy})
        set(_maya_mmq_glu OFF)
      endif()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_maya_mmq_patch} ${_maya_gg}/src/ggml-cuda/mmq.cuh)
    if(_maya_mmq_glu)
      set(_maya_mmq ${_maya_mmq_copy})
    else()
      set(_maya_mmq ${_maya_gg}/src/ggml-cuda)
    endif()
    add_library(maya_mmq STATIC src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu ${_maya_mmq}/quantize.cu
                ${_maya_mmq}/convert.cu)
    if(_maya_mmq_glu)
      target_compile_definitions(maya_mmq PRIVATE MAYA_MMQ_GLU=1)
    endif()
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k q5_0)   # q8_0: the drafter's matrices (E-9); iq1_s, k-quants: GLM experts
      target_sources(maya_mmq PRIVATE ${_maya_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(maya_mmq PRIVATE ${_maya_gg}/include ${_maya_gg}/src ${_maya_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    target_link_libraries(maya_mmq PUBLIC ggml-base ${_maya_gpu_runtime_target})
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)
    # the GLM fast path's prompt path (src/core/glm_prefill.cu) multiplies its experts with MMQ too
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    if(MAYA_BUILD_TESTS)
      # the fused gate/up + SwiGLU product against the plain product + the SwiGLU kernel, bit for bit (synthetic
      # weights from ggml's quantizers)
      add_executable(glm_mmq_glu_test tests/glm_mmq_glu_test.cu)
      target_include_directories(glm_mmq_glu_test PRIVATE ${_maya_gpu_include_directories})
      target_link_libraries(glm_mmq_glu_test PRIVATE maya_mmq maya_kernels ggml-base ${_maya_gpu_runtime_target})
      add_test(NAME glm_mmq_glu_test COMMAND glm_mmq_glu_test)
      set_tests_properties(glm_mmq_glu_test PROPERTIES TIMEOUT 300)
    endif()
  elseif(MAYA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(MAYA_GGML_DIR)
      set(_maya_gg "${MAYA_GGML_DIR}/ggml")
    else()
      set(_maya_gg "${strata_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_maya_mmq "${_maya_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_maya_mmq}/common.cuh" OR NOT EXISTS "${_maya_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_maya_mmq}")
    endif()
    set(_maya_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused_rdna4.cu
      src/prefill/ggml_cuda_host.cu
      "${_maya_mmq}/quantize.cu"
      "${_maya_mmq}/convert.cu")
    if(MAYA_ENABLE_HIP)
      list(APPEND _maya_mmq_sources src/prefill/moe_rdna_f16.cu)
      foreach(_a IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_a MATCHES "^gfx906")
          # The MI50 helpers' expert product (MAYA_GLM_PF_DOT) is written in this card's own assembly.
          list(APPEND _maya_mmq_sources src/prefill/moe_dot_gcn.cu)
          set(_maya_dot_gcn ON)
        endif()
      endforeach()
    endif()
    target_compile_definitions(maya_engine PRIVATE MAYA_HIP_PREFILL_FUSED=1)
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k q5_0)
      list(APPEND _maya_mmq_sources "${_maya_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_maya_mmq_sources} PROPERTIES LANGUAGE HIP)
    add_library(maya_mmq STATIC ${_maya_mmq_sources})
    target_include_directories(maya_mmq
      PRIVATE "${_maya_gg}/include" "${_maya_gg}/src" "${_maya_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(maya_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(maya_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)
    if(_maya_dot_gcn)
      target_compile_definitions(maya_mmq PUBLIC MAYA_HIP_PREFILL_DOT=1)
      # The dot product against a double product of the dequantized weights and the quantized activations MMQ writes.
      add_executable(hip_prefill_dot_gcn_parity tests/hip/prefill_dot_gcn_parity.cpp)
      target_include_directories(hip_prefill_dot_gcn_parity PRIVATE "${_maya_gg}/include" "${_maya_gg}/src")
      target_link_libraries(hip_prefill_dot_gcn_parity PRIVATE maya_prefill)
      add_test(NAME hip_prefill_dot_gcn_parity COMMAND hip_prefill_dot_gcn_parity)
      set_tests_properties(hip_prefill_dot_gcn_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
      list(APPEND _maya_hip_tests hip_prefill_dot_gcn_parity)
    endif()

    # Maya's GLM batched prompt path calls MMQ and BLAS directly, as on CUDA.
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    # maya-hy4's prompt experts on the int8 matrix cores (HY4_RDNA_FUSED=1): the GLM prompt's fused kernels at Hy4's
    # 1536 / 1536 shape, their one source beside the engine (it needs no more of ggml than ggml-base, linked already)
    if(TARGET maya-hy4)
      add_library(hy4_rdna_fused OBJECT src/prefill/moe_fused_rdna4.cu)
      target_include_directories(hy4_rdna_fused PRIVATE "${_maya_gg}/include" "${_maya_gg}/src" "${_maya_mmq}"
                                                         ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_definitions(hy4_rdna_fused PRIVATE GGML_USE_HIP=1)
      target_sources(maya-hy4 PRIVATE $<TARGET_OBJECTS:hy4_rdna_fused>)
      target_compile_definitions(maya-hy4 PRIVATE MAYA_HY4_RDNA_FUSED=1)
    endif()
    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE maya_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _maya_hip_tests hip_prefill_mmq_parity)
    add_executable(hip_prefill_fused_parity tests/hip/prefill_fused_parity.cpp)
    target_include_directories(hip_prefill_fused_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_parity PRIVATE maya_prefill maya_kernels)
    add_test(NAME hip_prefill_fused_parity COMMAND hip_prefill_fused_parity)
    set_tests_properties(hip_prefill_fused_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    list(APPEND _maya_hip_tests hip_prefill_fused_parity)
    # the fused experts' speed at a layer's shape (not a test: hip_prefill_fused_bench [tokens] [reps] [gu] [down] [ds4])
    add_executable(hip_prefill_fused_bench EXCLUDE_FROM_ALL tests/hip/prefill_fused_bench.cpp)
    target_include_directories(hip_prefill_fused_bench PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_bench PRIVATE maya_prefill maya_kernels)
  endif()
  if(MAYA_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE maya_kernels maya_hip_runtime ggml-base)
  endif()
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE maya_kernels maya_kernels_cpu maya_artifact ${_maya_gpu_runtime_target})
  endif()
endif()

if(MAYA_ENABLE_CUDA AND MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
endif()

if(MAYA_BUILD_TESTS)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE maya_kernels maya_artifact ${_maya_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE maya_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE maya_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file must never be reported as a pass by a test that skipped everything.  Not on the PC (it is not in
  # the repo), or a CPU without the VNNI kernel's features: exit 77, a SKIP that says why; a short pack fails.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE maya_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(expert_parity pool_test PROPERTIES SKIP_RETURN_CODE 77)   # (the same pack, the same rule)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE maya_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  # the EXL3 CPU lane's tiers on random experts: a band's compute speed, and an expert's time on T threads from DRAM
  # in the engine's jobs (what the start-up timing compares with a copy over PCIe) - a benchmark, not a test
  if(MAYA_CPU_X86)
    add_executable(exl3_cpu_bench src/kernels/cpu/exl3_cpu_bench.cpp)
    target_link_libraries(exl3_cpu_bench PRIVATE maya_kernels_cpu)
    # exl3_cpu_set_w16 (the AVX2 tier's codebook product and byte sum in 16-bit lanes, DS4_CPU_W16) against the 32-bit
    # path and a scalar model, bit for bit: every bitrate, 1-8 and 11 activations, the bands, the split-K rows, the
    # GEMM, and all 65536 states' byte sums (synthetic weights, no GPU); the second entry keeps an AVX-512 host on AVX2
    add_executable(exl3_cpu_w16_test tests/exl3_cpu_w16_test.cpp)
    target_link_libraries(exl3_cpu_w16_test PRIVATE maya_kernels_cpu)
    enable_testing()
    add_test(NAME exl3_cpu_w16_test COMMAND exl3_cpu_w16_test)
    add_test(NAME exl3_cpu_w16_test_avx2 COMMAND exl3_cpu_w16_test)
    set_tests_properties(exl3_cpu_w16_test exl3_cpu_w16_test_avx2 PROPERTIES TIMEOUT 600)
    set_tests_properties(exl3_cpu_w16_test_avx2 PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1")
    # MAYA_EXL3_AVX2_SHUF (the AVX2 tier's byte-aligned trellis windows by byte shuffles) against the shifts and the
    # scalar tier, bit for bit: every bitrate, 1-8 activations, the bands, the split-K rows with column runs, the GEMM
    # (synthetic weights, no GPU). Both entries keep an AVX-512 host on AVX2; the second starts with the variable set,
    # so the kernels' own start check runs. Exit 77 (skipped) where the lane does not run the AVX2 tier
    add_executable(exl3_cpu_shuf_test tests/exl3_cpu_shuf_test.cpp)
    target_link_libraries(exl3_cpu_shuf_test PRIVATE maya_kernels_cpu)
    enable_testing()
    add_test(NAME exl3_cpu_shuf_test COMMAND exl3_cpu_shuf_test)
    add_test(NAME exl3_cpu_shuf_test_env COMMAND exl3_cpu_shuf_test --env)
    set_tests_properties(exl3_cpu_shuf_test exl3_cpu_shuf_test_env PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    set_tests_properties(exl3_cpu_shuf_test PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1")
    set_tests_properties(exl3_cpu_shuf_test_env PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1;MAYA_EXL3_AVX2_SHUF=1")
    # MAYA_EXL3_NO_VBMI2 (PR #1422 follow-up): AVX-512 VBMI2 K2=8 (4 bpw) rows_avx512_k8<N> for N=1..8 against generic
    # AVX-512 VNNI and scalar, bit for bit (synthetic weights, no GPU). Exit 77 (skipped) without VBMI2 or tier 3.
    add_executable(exl3_cpu_vbmi2_test tests/exl3_cpu_vbmi2_test.cpp)
    target_link_libraries(exl3_cpu_vbmi2_test PRIVATE maya_kernels_cpu)
    add_test(NAME exl3_cpu_vbmi2_test COMMAND exl3_cpu_vbmi2_test)
    add_test(NAME exl3_cpu_vbmi2_test_env COMMAND exl3_cpu_vbmi2_test --env)
    set_tests_properties(exl3_cpu_vbmi2_test exl3_cpu_vbmi2_test_env PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    set_tests_properties(exl3_cpu_vbmi2_test_env PROPERTIES ENVIRONMENT "MAYA_EXL3_NO_VBMI2=1")
  endif()

  if(WIN32)
    add_executable(ds4_copy_cache_windows_test tests/ds4_copy_cache_windows_test.cpp)
    target_include_directories(ds4_copy_cache_windows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ds4_copy_cache_windows_test COMMAND ds4_copy_cache_windows_test)
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # Failed expert-cache reads or member transfers must not publish a partially filled spare (host-only injection).
  add_executable(ds4_cache_swap_test tests/ds4_cache_swap_test.cpp)
  target_include_directories(ds4_cache_swap_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  target_link_libraries(ds4_cache_swap_test PRIVATE maya_warnings)
  add_test(NAME ds4_cache_swap_test COMMAND ds4_cache_swap_test)
  # Per-sequence CUDA graph cache and eligibility gates for DS4_MTP_GRAPH under --parallel slot switching (CPU only).
  add_executable(ds4_mtp_graph_policy_test tests/ds4_mtp_graph_policy_test.cpp)
  target_include_directories(ds4_mtp_graph_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  target_link_libraries(ds4_mtp_graph_policy_test PRIVATE maya_warnings)
  add_test(NAME ds4_mtp_graph_policy_test COMMAND ds4_mtp_graph_policy_test)
  # Unbiased continuation tracking and pure-extension prompt lookup gating under --parallel (CPU only).
  add_executable(ds4_parallel_lookup_test tests/ds4_parallel_lookup_test.cpp)
  target_include_directories(ds4_parallel_lookup_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4 ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds4_parallel_lookup_test PRIVATE maya_spec maya_warnings)
  add_test(NAME ds4_parallel_lookup_test COMMAND ds4_parallel_lookup_test)
  # maya-ds4's RAM expert store (--ssd-cache, src/ds4/ds4_store.hpp) over files of fake experts written in the build
  # directory (~1 MB, removed): reads, where they land, eviction, the read queue, giving RAM back, preload, the miss
  # split's order, put - host code only, no GPU
  add_executable(ds4_store_test tests/ds4_store_test.cpp)
  target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  if(WIN32)
    # (ds4_os.hpp's Windows half includes maya/platform/commit.hpp)
    target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  target_link_libraries(ds4_store_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_store_test COMMAND ds4_store_test ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(ds4_store_test PROPERTIES TIMEOUT 120)
endif()

if(MAYA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# the glm-dsa (GLM-5.3) sources and tests, kept in their own file
include(cmake/glm_dsa.cmake OPTIONAL)
# the Qwen4 MoE engine (maya-qwen4moe), kept in its own file
include(cmake/qwen4moe.cmake)
# the NemoChonk engine (maya-nemochonk)
include(cmake/nemochonk.cmake)
if(MAYA_CPU_X86 AND MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Clang")
  # (icx / clang-cl on Windows take MSVC's switches but, as clang, want each instruction set named:
  #  /arch:AVX512 has no VNNI / VBMI / BITALG, /arch:AVX2 has no AVX-VNNI, /arch:AVX has no F16C)
  get_target_property(_maya_cpu_srcs maya_kernels_cpu SOURCES)
  foreach(_f IN LISTS _maya_cpu_srcs)
    get_source_file_property(_o ${_f} COMPILE_OPTIONS)
    if(_o MATCHES "/arch:AVX512")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS "/clang:-mavx512vnni" "/clang:-mavx512vbmi" "/clang:-mavx512bitalg")
    elseif(_o MATCHES "/arch:AVX2")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS "/clang:-mavxvnni")
    elseif(_o MATCHES "/arch:AVX(;|$)")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS "/clang:-mf16c")
    endif()
  endforeach()
endif()
