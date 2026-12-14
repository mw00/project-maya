# Project Maya on Intel GPUs: the SYCL build of the engine (sycl/README.md).
#
# A separate project on purpose. The top-level build describes the CUDA engine; every source it lists is taken from
# ../src unless this directory carries a migrated copy: `src/X.cu` -> `sycl/src/X.dp.cpp`, `src/X.cpp` ->
# `sycl/src/X.cpp` (the host files that called the CUDA runtime). Headers resolve the same way through the include
# order. The CUDA sources are never edited, so the port is the content of this directory plus the tool that produced it
# (tools/migrate.sh).
#
#   source /opt/intel/oneapi/setvars.sh
#   cmake -S sycl -B build-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx && cmake --build build-sycl
#
# Device code is JIT-compiled from SPIR-V unless MAYA_SYCL_AOT names a device (bmg-g21 for the Arc Pro B60).
cmake_minimum_required(VERSION 3.24)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists.txt _maya_project_line REGEX "^project\\(maya VERSION [0-9.]+")
string(REGEX MATCH "VERSION ([0-9.]+)" _maya_version_match "${_maya_project_line}")
project(maya_sycl VERSION ${CMAKE_MATCH_1} LANGUAGES CXX)
# No dependency file for a link step. With one, CMake passes --dependency-file to icpx, which lists its own temporary
# wrapper objects under /tmp in it; they are gone once the link is over, so every later build found all 29 SYCL programs
# out of date and relinked them (2 minutes) although nothing had changed. A link depends on what build.ninja lists.
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
get_filename_component(MAYA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")

set(MAYA_SYCL_AOT "" CACHE STRING "AOT device for the GPU code, e.g. bmg-g21 for the Arc Pro B60 (empty: SPIR-V, JIT at the first start)")
set(_sycl_flags -fsycl)
set(_sycl_link -fsycl)
if(MAYA_SYCL_AOT)
  list(APPEND _sycl_flags -fsycl-targets=spir64_gen)
  # the divide/sqrt rounding option (below) must reach ocloc here: an AOT build has no spir64 backend to take it
  set(_sycl_link -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen
      "-device ${MAYA_SYCL_AOT} -options -cl-fp32-correctly-rounded-divide-sqrt")
else()
  # Stateless (64-bit) kernel addresses: with the default 32-bit surface offsets a kernel misreads bytes more than
  # 4 GiB into an allocation (Strata measured it on an Arc A770: every expert in the last 0.46 GiB of a 4.46 GiB cache
  # dequantized to NaN), while copies of the same bytes are right.
  list(APPEND _sycl_link "-Xsycl-target-backend=spir64"
       "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
endif()
# icpx defaults to a fast floating-point model (reciprocal approximations, reassociation); the kernels are compared
# against the CPU references, which the CUDA compiler built value-safe, so the precise model is asked for.
# Every kernel was written for 32-lane warps (lane = tid & 31, warp-synchronous reductions): on Xe2 the default
# sub-group is 16, which would race in those reductions.
# One device module per kernel: the first launch of a kernel then loads only its own module.
list(APPEND _sycl_flags -fsycl-default-sub-group-size=32 -fsycl-device-code-split=per_kernel)
list(APPEND _sycl_link -fsycl-device-code-split=per_kernel)

# The flags belong to the migrated targets alone (each links maya_sycl_build): the CPU reference kernels and the ggml
# the parity tests compare through are plain host code, built by this project as well.
add_library(maya_sycl_build INTERFACE)
target_compile_options(maya_sycl_build INTERFACE ${_sycl_flags} -fp-model=precise -Wno-unused-parameter
                      -Wno-unused-variable -Wno-deprecated-declarations)
target_link_options(maya_sycl_build INTERFACE ${_sycl_link})

# --- source resolution: the migrated copy when there is one, the original otherwise -------------------------------
function(maya_sycl_resolve out)
  set(r "")
  set(_missing "")
  foreach(f IN LISTS ARGN)
    if(f MATCHES "\\.cu$")
      string(REGEX REPLACE "\\.cu$" ".dp.cpp" m "${f}")
      if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${m})
        list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${m})
      else()
        list(APPEND _missing ${f})
      endif()
    elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
      list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${f})
    elseif(EXISTS ${MAYA_ROOT}/${f})
      list(APPEND r ${MAYA_ROOT}/${f})
    else()
      message(FATAL_ERROR "no such source: ${f}")
    endif()
  endforeach()
  if(_missing)
    string(REPLACE ";" " " _list "${_missing}")
    message(FATAL_ERROR "no migrated copy of these (each under sycl/src as a .dp.cpp twin): ${_list}\n"
                           "in ${MAYA_ROOT}: sycl/tools/migrate.sh ${_list}")
  endif()
  set(${out} ${r} PARENT_SCOPE)
endfunction()

add_library(maya_sycl_includes INTERFACE)
target_include_directories(maya_sycl_includes INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include            # migrated headers + dpct/ helpers, first
  ${MAYA_ROOT}/include
  ${MAYA_ROOT}/third_party/ggml
  ${MAYA_ROOT}/src/kernels/cuda                 # a kernel-local .cuh the tool left as it was
  ${CMAKE_CURRENT_SOURCE_DIR}/include/cuda_compat   # CUDA's profiler API and NVTX as no-ops, for the twins that name them
  # A twin sits in sycl/src/<dir>, not where its source is, so the headers beside that source are looked for there
  # too. The twin's own directory comes first, for every includer: a header the tool migrated has one identity
  # whichever way it is reached (sycl/src/core/glm_tier_plan.hpp, taken by the twin and by a header under
  # sycl/include alike), and the original answers only where the tool left one as it was.
  ${CMAKE_CURRENT_SOURCE_DIR}/src/core ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill ${CMAKE_CURRENT_SOURCE_DIR}/src/program
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4
  ${MAYA_ROOT}/src/core ${MAYA_ROOT}/src/prefill ${MAYA_ROOT}/src/program ${MAYA_ROOT}/src/ds4)

# --- the source lists of the CUDA build, read from maya's own CMakeLists.txt ------------------------------------------------
# A source added there is asked for by name here, and maya_sycl_resolve stops on one that has no twin yet.
file(READ ${MAYA_ROOT}/CMakeLists.txt _maya_root_cmake)
function(maya_root_call out opening)
  string(FIND "${_maya_root_cmake}" "${opening}" _i)
  if(_i LESS 0)
    message(FATAL_ERROR "'${opening}' was not found in ${MAYA_ROOT}/CMakeLists.txt, which this project reads its source lists from")
  endif()
  string(SUBSTRING "${_maya_root_cmake}" ${_i} -1 _s)
  string(FIND "${_s}" ")" _j)                     # neither call nests a parenthesis: the first ) closes it
  string(SUBSTRING "${_s}" 0 ${_j} _s)
  string(REGEX REPLACE "#[^\n]*" "" _s "${_s}")   # a comment inside the call
  string(LENGTH "${opening}" _n)
  string(SUBSTRING "${_s}" ${_n} -1 _s)
  separate_arguments(_args UNIX_COMMAND "${_s}")
  set(_src "")
  foreach(f IN LISTS _args)
    if(f MATCHES "^src/")
      list(APPEND _src ${f})
    endif()
  endforeach()
  if(NOT _src)
    message(FATAL_ERROR "'${opening} ...' in ${MAYA_ROOT}/CMakeLists.txt lists no src/ file: the call is not shaped as this project reads it")
  endif()
  set(${out} ${_src} PARENT_SCOPE)
endfunction()

# --- the files maya's build adds to those libraries afterwards ------------------------------------------------
# add_library() is not the end of it: cmake/glm_dsa.cmake and one registration file per feature
# (cmake/glm_dsa.d/*.cmake) add to maya_engine with target_sources(), behind conditions (46 files: the whole glm-dsa
# family, which reading the add_library() calls alone left out of this project). tools/sources.py reads them as this
# build evaluates them: a GPU backend, none of the root build's tests. It stops on a condition it does not know,
# on a file under cmake/ that is neither read here nor named here with the reason it is not, and on a target the
# registration files add to that is neither one of those libraries nor named here with the reason its additions are
# not read here (maya_mmq was overlooked: llama.cpp's MMQ prompt kernels, which this port does not have).
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/sources.py ${MAYA_ROOT}
          --read cmake/glm_dsa.cmake --read cmake/glm_dsa.d
          --skip "cmake/hip_backend.cmake=the HIP build's own file" --skip "cmake/metal_backend.cmake=the Metal build's own file"
          --skip "cmake/maya_old_names.cmake=renames the programs older releases compiled: no sources"
          --skip "cmake/win_cpu_guard.cmake=Windows' guard of ggml-cpu's CPU features (cache variables, on Windows only): no sources"
          --skip "cmake/qwen4moe.cmake=the Qwen4 MoE engine's own file (src/qwen4moe, maya-qwen4moe: an engine this port does not build): no source of the port's units"
          --other-target "maya_mmq=llama.cpp's MMQ prompt kernels: the port has a kernel of its own behind the interface, native/mmq.cpp"
          --other-target "glmd_fast_cpu_test=a CPU test program of the family: this project registers its own tests"
          --other-target "maya_kernels_cpu=its sources are this project's own list below: maya's CPU files, compiled as they are"
          --target maya_core --target maya_kernels --target maya_engine --target maya_prefill --target maya_spec
  RESULT_VARIABLE _sources_rc OUTPUT_VARIABLE _sources_out ERROR_VARIABLE _sources_err)
if(NOT _sources_rc EQUAL 0)
  message(FATAL_ERROR "tools/sources.py could not read the files maya's build adds to its libraries:\n  ${_sources_err}")
endif()
string(REPLACE "\n" ";" _sources_lines "${_sources_out}")
foreach(_line IN LISTS _sources_lines)
  if(_line STREQUAL "")
    continue()
  endif()
  string(FIND "${_line}" "\t" _tab)
  math(EXPR _at "${_tab} + 1")
  string(SUBSTRING "${_line}" 0 ${_tab} _target)
  string(SUBSTRING "${_line}" ${_at} -1 _file)
  list(APPEND _maya_sycl_added_${_target} "${_file}")
endforeach()
# maya's kernels for Volta (include/maya/kernels/glm_v100.hpp) answer through their stub in every build of maya's that
# is not sm_70: the root build links src/kernels/cuda/glm_v100_stub.cpp into maya_kernels as a library of its own
# (maya_glm_v100), which no call read above names. The port is one of those builds: since `main` of 2026-12-10
# glm_model, glm_tp, glm_prefill and glm_fast ask those kernels (compiled(), is_sm70_device() and every launch are
# false, so each caller goes on as before).
list(APPEND _maya_sycl_added_maya_kernels src/kernels/cuda/glm_v100_stub.cpp)

# --- every source of the port's targets, by maya's name -----------------------------------------------------
# The list the one tool run goes through that makes the twins (sycl/README.md, "Regenerating a twin"). It is
# written before any source is resolved, and it names a host unit whether it has a twin or not: the run does not
# depend on what the tree holds. <program> [arguments...]: what maya registers for maya_kernels (root
# CMakeLists.txt), in the order of its list.
set(_parity
    "dequant_s2_parity --selftest"
    "s2_gemv_parity --selftest"
    "iq1_s_parity"
    "shared_expert_parity --selftest"
    "gr_parity --selftest"
    "glm_hc_parity --selftest"
    "router_sigmoid_parity --selftest"
    "glm_kda_parity --selftest"
    "glm_ffn_parity --selftest"
    "glm_dsa_parity --selftest"
    "glm_kv_stream_parity --selftest"
    "glm_layer_parity --selftest"
    "gdn_parity --selftest"
    "s2_gemv_q8_parity --selftest"
    "sampler_parity --selftest"
    "rope_parity --selftest"
    "quantize_act_parity --selftest"
    "router_top10_parity --selftest"
    "s_gemv_parity --selftest"
    "elementwise_parity --selftest"
    "bf16_gemv_parity --selftest"
    "s_gemv_q8k_parity --selftest"
    "qsa_parity --selftest"
    "kv_q8_parity"
    "kv_stream_parity"
    "kv_hybrid_parity"
    "kv_q4_parity"
    "cvec_parity")
maya_root_call(_maya_core_src "add_library(maya_core STATIC")
maya_root_call(_maya_kernels_src "add_library(maya_kernels STATIC")
maya_root_call(_maya_engine_src "add_library(maya_engine STATIC")
maya_root_call(_maya_prefill_src "add_library(maya_prefill STATIC")
maya_root_call(_maya_spec_src "add_library(maya_spec STATIC")
maya_root_call(_maya_ds4_src "add_executable(maya-ds4 ")
set(_units ${_maya_core_src} ${_maya_sycl_added_maya_core} ${_maya_kernels_src} ${_maya_sycl_added_maya_kernels}
           ${_maya_engine_src} ${_maya_sycl_added_maya_engine} ${_maya_prefill_src} ${_maya_sycl_added_maya_prefill}
           ${_maya_spec_src} ${_maya_sycl_added_maya_spec} ${_maya_ds4_src} src/program/generate.cpp)
foreach(_e IN LISTS _parity)
  separate_arguments(_parts NATIVE_COMMAND "${_e}")
  list(POP_FRONT _parts _p)
  list(APPEND _units src/kernels/${_p}.cpp)
endforeach()
list(APPEND _units src/kernels/ple_parity.cpp)
# The GLM engine's own GPU test programs (the label sycl_glm, below): four of maya's tests, on twins of their
# sources, as maya registers them (root CMakeLists.txt: glm_layer_graph_test and glm_model_test;
# tests/glm_dsa/glm_dsa_tests.cmake: glmd_ref_parity and glmd_width_gpu_test).
list(APPEND _units tests/glm_layer_graph_test.cu src/core/glm_model_test.cpp
                 tests/glm_dsa/glmd_ref_parity.cu tests/glm_dsa/glmd_width_gpu_test.cpp)
# The DeepSeek engine's GPU test programs (the label sycl_ds4, below): three of maya's, on twins of their sources
# (root CMakeLists.txt: ds4_gguf_test, ds4_route_count_test, ds4_multi_attn_test).
list(APPEND _units tests/ds4_gguf_test.cu tests/ds4_route_count_test.cu tests/ds4_multi_attn_test.cu)
list(REMOVE_DUPLICATES _units)
list(SORT _units)
list(LENGTH _units _n)
list(JOIN _units "\n" _units_text)
file(WRITE ${CMAKE_BINARY_DIR}/sycl-units.txt "${_units_text}\n")
message(STATUS "${_n} sources of maya's build are the port's units: ${CMAKE_BINARY_DIR}/sycl-units.txt")

# --- maya_core: the device and its memory ----------------------------------------------------------------------
maya_sycl_resolve(_core ${_maya_core_src} ${_maya_sycl_added_maya_core})
add_library(maya_sycl_core STATIC ${_core})
target_link_libraries(maya_sycl_core PUBLIC maya_sycl_includes maya_sycl_build)

# --- the GPU kernels (the CUDA build's maya_kernels) -----------------------------------------------------------
maya_sycl_resolve(_kernels ${_maya_kernels_src} ${_maya_sycl_added_maya_kernels})
add_library(maya_sycl_kernels STATIC ${_kernels})
target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_core)

# sycl_probe: each GPU's name and memory, the PCIe copy rates, the device read bandwidth, the card-to-card copy.
add_executable(sycl_probe probe/sycl_probe.cpp)
target_link_libraries(sycl_probe PRIVATE maya_sycl_includes maya_sycl_build)

option(MAYA_SYCL_PARITY "Build the kernel parity tests" ON)
option(MAYA_SYCL_ENGINE "Build the GLM engine and the maya program" ON)
enable_testing()

# --- the CPU kernels (the root build's maya_kernels_cpu on x86-64) ----------------------------------------------------
# The engine's CPU tier runs them, and the parity tests compare through them.
if(MAYA_SYCL_PARITY OR MAYA_SYCL_ENGINE)
  enable_language(C)

  # --- the CPU reference kernels: the root build's maya_kernels_cpu on x86-64 --------------------------------
  # maya's sources as they are. Only the instruction-set flags differ from file to file (the engine picks the kernels
  # at run time, so a file without kernels is built for any x86-64), and ggml comes from a llama.cpp checkout the way
  # the root build takes it: a local one, else the commit third_party/ggml/VERSION.txt pins.
  set(MAYA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the commit third_party/ggml/VERSION.txt pins)")
  if(NOT MAYA_GGML_DIR)
    file(READ ${MAYA_ROOT}/third_party/ggml/VERSION.txt _maya_ggml_version)
    list(GET _maya_ggml_version 0 _maya_ggml_commit)
    include(FetchContent)
    FetchContent_Declare(maya_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG ${_maya_ggml_commit}
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(maya_llamacpp)
    if(NOT maya_llamacpp_POPULATED)
      FetchContent_Populate(maya_llamacpp)        # only the checkout: ggml is added below, by itself
    endif()
    set(MAYA_GGML_DIR ${maya_llamacpp_SOURCE_DIR})
  endif()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_HIP OFF CACHE BOOL "" FORCE)
  set(GGML_SYCL OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  add_subdirectory(${MAYA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  find_package(Threads REQUIRED)

  set(_cpu_dir ${MAYA_ROOT}/src/kernels/cpu)
  set(_cpu_avx2 ${_cpu_dir}/q2_avx2.cpp ${_cpu_dir}/iq_avx2.cpp ${_cpu_dir}/glm_lane_row4_avx2.cpp)
  set(_cpu_avx512 ${_cpu_dir}/iq_avx512.cpp ${_cpu_dir}/kq_avx512.cpp)
  # The 128-bit rows for AVX without AVX2, and the AVX-512 VNNI rows of IQ1_S, IQ1_M and IQ2_XXS (`main` of 2026-12-10,
  # its 7b2362b7 and 980cf86d): native_expert.cpp names iq128_rows of the first, ds4_iq_cpu.cpp the second. Each with
  # the flags the root build gives it on this platform.
  set(_cpu_avx1 ${_cpu_dir}/iq_avx1.cpp)
  add_library(maya_sycl_kernels_cpu STATIC
              ${_cpu_dir}/pool.cpp ${_cpu_dir}/expert_layout.cpp ${_cpu_dir}/exl3_ref.cpp ${_cpu_dir}/exl3_cpu.cpp
              ${_cpu_dir}/native_expert.cpp ${_cpu_dir}/iq2v_rows.cpp ${_cpu_dir}/iq3v_rows.cpp
              ${_cpu_dir}/iq1v_rows.cpp ${_cpu_dir}/glm_lane_row4.cpp ${_cpu_dir}/expert.cpp ${_cpu_dir}/iq_avx512_one.cpp
              ${_cpu_avx2} ${_cpu_avx512} ${_cpu_avx1})
  set_property(SOURCE ${_cpu_avx1} APPEND PROPERTY COMPILE_OPTIONS -mavx -msse4.1 -mssse3 -mf16c -ffp-contract=off)
  set_property(SOURCE ${_cpu_dir}/iq1v_rows.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  set_property(SOURCE ${_cpu_avx2} APPEND PROPERTY COMPILE_OPTIONS -mavx2 -mfma -mf16c)
  set_property(SOURCE ${_cpu_avx512} APPEND PROPERTY COMPILE_OPTIONS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mf16c -mfma)
  set_property(SOURCE ${_cpu_dir}/iq_avx512_one.cpp
               APPEND PROPERTY COMPILE_OPTIONS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vbmi -mbmi2 -mf16c -mfma)
  set_property(SOURCE ${_cpu_dir}/expert.cpp
               APPEND PROPERTY COMPILE_OPTIONS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma)
  set_property(SOURCE ${_cpu_dir}/glm_lane_row4.cpp ${_cpu_dir}/glm_lane_row4_avx2.cpp
               APPEND PROPERTY COMPILE_DEFINITIONS MAYA_GLM_LANE_ROW4_KERNELS=1)
  target_compile_options(maya_sycl_kernels_cpu PRIVATE -fp-model=precise)
  target_compile_definitions(maya_sycl_kernels_cpu PUBLIC MAYA_NATIVE_EXPERTS=1)
  # Plain host code with maya's headers as they are, the way the root build's maya_kernels_cpu sees them: the reference
  # is not fed the port's migrated ones (sycl/include/maya/kernels/f16_bits.hpp needs SYCL, and the twins' files name
  # ggml-common.h's SYCL mode where the reference wants the plain one).
  add_library(maya_sycl_cpu_includes INTERFACE)
  target_include_directories(maya_sycl_cpu_includes INTERFACE ${MAYA_ROOT}/include ${MAYA_ROOT}/third_party/ggml)
  target_link_libraries(maya_sycl_kernels_cpu PUBLIC maya_sycl_cpu_includes Threads::Threads ggml-cpu ggml-base)
endif()

# --- the engine (the CUDA build's maya_engine, maya_prefill and maya) -----------------------------------------------
if(MAYA_SYCL_ENGINE)
  maya_sycl_resolve(_engine ${_maya_engine_src} ${_maya_sycl_added_maya_engine})
  add_library(maya_sycl_engine STATIC ${_engine})
  target_link_libraries(maya_sycl_engine PUBLIC maya_sycl_kernels maya_sycl_kernels_cpu)

  # The prompt path's matrix products went through cuBLAS. They go through oneMKL now, by the tool's BLAS wrappers
  # (include/dpct/blas*.hpp), so everything that compiles or links this library does so with MKL (its header is
  # reached from the engine's own units as well: glm_prefill_dsa.hpp).
  target_compile_options(maya_sycl_engine PUBLIC -qmkl=sequential)
  target_link_options(maya_sycl_engine PUBLIC -qmkl=sequential)

  maya_sycl_resolve(_prefill ${_maya_prefill_src} ${_maya_sycl_added_maya_prefill})
  add_library(maya_sycl_prefill STATIC ${_prefill})
  target_compile_definitions(maya_sycl_prefill PRIVATE MAYA_PREFILL_MMQ=1)   # as maya's build defines it for maya_prefill
  target_link_libraries(maya_sycl_prefill PUBLIC maya_sycl_engine)

  # --- maya_mmq: the batched prompt path's expert products ---------------------------------------------------
  # A CUDA or HIP build compiles llama.cpp's MMQ kernels (ggml-cuda's mmq.cuh for the packs' types, from a patched copy
  # of ggml's sources) into maya_mmq; maya_engine and maya_prefill link it.  The port has a kernel of its own behind the
  # same interface for the packs' types (IQ1_S, IQ2_XXS), native/mmq.cpp: the GLM engine reads a prompt in batches with
  # it (glm prefill names the batched path in its startup lines) instead of token by token.  MAYA_PREFILL_MMQ is defined
  # above for the prompt path's own library, where maya's build defines it: src/prefill/prefill.cpp answers the calls it
  # makes itself only without it.
  add_library(maya_sycl_mmq STATIC native/mmq.cpp)
  target_link_libraries(maya_sycl_mmq PUBLIC maya_sycl_includes maya_sycl_build ggml-base)
  target_link_libraries(maya_sycl_engine PUBLIC maya_sycl_mmq)

  # --- maya_sycl_attn: the prompt's attention over the selected cells on the matrix units --------------------------------
  # The port's kernel for the batched path's attention (native/prompt_attn.cpp), behind the twin's mla_attn: with
  # MAYA_SYCL_ATTN_XMX=1 the twin asks its door first and launches its own F32 kernel only when the door answers false
  # (the default, and always for a shape the kernel does not take).
  add_library(maya_sycl_attn STATIC native/prompt_attn.cpp)
  target_link_libraries(maya_sycl_attn PUBLIC maya_sycl_includes maya_sycl_build)
  # the twin that asks the door is in the kernels library: every program linking that library links the kernel's
  target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_attn)

  # --- maya_sycl_kda: the KDA recurrence a chunk of tokens at a time -------------------------------------------------
  # The port's kernel for the batched path's recurrent split (native/kda_chunk.cpp), behind the twin's kda_rec_split:
  # with MAYA_SYCL_KDA_CHUNK=1 the twin asks its door first and launches its own kernel only when the door answers
  # false (the default).
  add_library(maya_sycl_kda STATIC native/kda_chunk.cpp)
  target_link_libraries(maya_sycl_kda PUBLIC maya_sycl_includes maya_sycl_build)
  target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_kda)

  # --- maya_sycl_mv: the one-column Q6_K mat-vec read in coalesced loads -----------------------------------------
  # The port's kernel for mv's one-column Q6_K jobs (native/mv_q6.cpp), asked for before the twin's mv launches its
  # own kernel: with MAYA_SYCL_MV_Q6=1 (the default) a job the door takes is marked done and the rest go to the
  # twin's kernel.
  add_library(maya_sycl_mv STATIC native/mv_q6.cpp)
  target_link_libraries(maya_sycl_mv PUBLIC maya_sycl_includes maya_sycl_build)
  target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_mv)

  # --- maya_sycl_moe: the experts a decode token reads from its own card -----------------------------------------
  # The port's kernels for glm_fast's moe_gate_up (IQ2_S gate and up rows) and moe_down (IQ3_XXS, IQ3_S), asked for at
  # the launchers' doors before the twin's kernels: with MAYA_SYCL_MOE=1 (the default) a call one takes is launched
  # there and the launcher returns; a call it does not take goes to the twin's kernel as before.
  add_library(maya_sycl_moe STATIC native/moe_experts.cpp)
  target_link_libraries(maya_sycl_moe PUBLIC maya_sycl_includes maya_sycl_build)
  target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_moe)

  maya_sycl_resolve(_spec ${_maya_spec_src} ${_maya_sycl_added_maya_spec})
  add_library(maya_sycl_spec STATIC ${_spec})
  target_include_directories(maya_sycl_spec PUBLIC ${MAYA_ROOT}/include)

  maya_sycl_resolve(_program src/program/generate.cpp)
  add_executable(maya ${_program})
  target_link_libraries(maya PRIVATE maya_sycl_engine maya_sycl_prefill maya_sycl_spec)

  # --- maya-ds4: the DeepSeek engine, over the same libraries --------------------------------------------------
  # The CUDA build's maya-ds4 (root CMakeLists.txt): thirteen sources, resolved like the engine's. The twelve beside
  # its main() are a library of this project's own, so that the engine's tests below link the same objects instead of
  # compiling them again, as maya's build does. The build id is maya's own step (cmake/build_id.cmake), run into this
  # build's folder as maya runs it into its own.
  maya_sycl_resolve(_ds4 ${_maya_ds4_src})
  list(FILTER _ds4 EXCLUDE REGEX "ds4_main\\.cpp$")
  add_library(maya_sycl_ds4 STATIC ${_ds4})
  target_link_libraries(maya_sycl_ds4 PUBLIC maya_sycl_engine maya_sycl_prefill maya_sycl_spec)
  set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version's build id (empty: git's commit, or the BUILD_ID file)")
  add_custom_target(maya_sycl_ds4_build_id
    COMMAND ${CMAKE_COMMAND} -DSRC=${MAYA_ROOT}
            -DOUT=${CMAKE_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
            -P ${MAYA_ROOT}/cmake/build_id.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/maya_build_id.h
    VERBATIM)
  add_dependencies(maya_sycl_ds4 maya_sycl_ds4_build_id)
  target_include_directories(maya_sycl_ds4 PUBLIC ${CMAKE_BINARY_DIR}/generated ${MAYA_ROOT}/third_party/ggml)
  maya_sycl_resolve(_ds4_main src/ds4/ds4_main.cpp)
  add_executable(maya-ds4 ${_ds4_main})
  target_link_libraries(maya-ds4 PRIVATE maya_sycl_ds4)
  # DS4_LANE_PARITY's CPU rows are each float operation the one written, so no multiply-add is fused there (as in
  # maya's build): on the twin or on maya's file, whichever of the two the resolve took.
  foreach(_f IN LISTS _ds4)
    if(_f MATCHES "ds4_lane_parity\\.cpp$")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    endif()
  endforeach()
endif()

# --- the kernel parity self-tests (each runs on the card and compares against a CPU reference) ---------------------
if(MAYA_SYCL_PARITY)
  # the migration tool's own tests, on the host: sycl/tools/fixups_test.py and migrate_test.py, and the reader of
  # maya's registration files
  add_test(NAME sycl_fixups_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/fixups_test.py)
  add_test(NAME sycl_migrate_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/migrate_test.py)
  add_test(NAME sycl_sources_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/sources_test.py)

  # --- the parity programs --------------------------------------------------------------------------------
  foreach(e IN LISTS _parity)
    separate_arguments(_parts NATIVE_COMMAND "${e}")
    list(POP_FRONT _parts _p)
    maya_sycl_resolve(_src src/kernels/${_p}.cpp)
    add_executable(${_p} ${_src})
    target_link_libraries(${_p} PRIVATE maya_sycl_kernels)
    target_include_directories(${_p} PRIVATE ${MAYA_ROOT}/src/kernels)   # the *_oracle_vectors.inc they include
    set(_props LABELS sycl_parity TIMEOUT 1500 SKIP_RETURN_CODE 77)   # 77 is a skip, which ctest then reports as such
    if(_p STREQUAL "iq1_s_parity")
      target_link_libraries(${_p} PRIVATE maya_sycl_kernels_cpu)
    elseif(_p STREQUAL "glm_layer_parity")
      list(APPEND _props WORKING_DIRECTORY ${MAYA_ROOT})              # reads data/glm5-synth.gguf and its reference dumps
    endif()
    add_test(NAME ${_p} COMMAND ${_p} ${_parts})
    set_tests_properties(${_p} PROPERTIES ${_props})
  endforeach()

  # ple_parity is outside that label. It tests the PLE block of the Qwen3.8-Flash-Next artifact and returns 77 before
  # its first GPU call unless the artifact's GGUF shard, its dense.bin pack and two ple_layer_xcheck captures are all
  # present; none ships with maya, so maya's own CUDA build skips it wherever they are not (this machine included).
  # It is built and registered all the same, to run in full where the inputs are.
  set(MAYA_PLE_FIXTURE_DIR "${MAYA_ROOT}/bench/micro" CACHE PATH "Directory containing ple_in.bin and ple_out.bin for ple_parity")
  maya_sycl_resolve(_src src/kernels/ple_parity.cpp)
  add_executable(ple_parity ${_src})
  target_link_libraries(ple_parity PRIVATE maya_sycl_kernels)
  target_include_directories(ple_parity PRIVATE ${MAYA_ROOT}/src/kernels)   # ple_oracle_vectors.inc, as the others
  add_test(NAME ple_parity COMMAND ple_parity --selftest
           --in ${MAYA_PLE_FIXTURE_DIR}/ple_in.bin --out ${MAYA_PLE_FIXTURE_DIR}/ple_out.bin)
  # The label must not contain `sycl_parity`: ctest's -L takes a regular expression, and that one would run this
  # test with the rest and report it skipped wherever the artifact is missing.
  set_tests_properties(ple_parity PROPERTIES LABELS sycl_needs_inputs SKIP_RETURN_CODE 77 TIMEOUT 1500
                        WORKING_DIRECTORY ${MAYA_ROOT})

  # --- the GLM engine's GPU tests (the label sycl_glm) -------------------------------------------------------
  # maya's own tests of the GLM engine, on twins of their sources, registered as maya registers them. `ctest -L
  # sycl_glm` runs every test with that label: these, the engine's three parity programs above, and maya's other GLM
  # tests registered below.
  if(MAYA_SYCL_ENGINE)
    foreach(_t glm_layer_parity glm_kv_stream_parity glm_dsa_parity)
      set_property(TEST ${_t} APPEND PROPERTY LABELS sycl_glm)
    endforeach()

    maya_sycl_resolve(_src tests/glm_layer_graph_test.dp.cpp)
    add_executable(glm_layer_graph_test ${_src})
    target_link_libraries(glm_layer_graph_test PRIVATE maya_sycl_kernels)
    add_test(NAME glm_layer_graph_test COMMAND glm_layer_graph_test)
    set_tests_properties(glm_layer_graph_test PROPERTIES LABELS sycl_glm TIMEOUT 60 SKIP_RETURN_CODE 77)

    # maya's tests/glm_lat8_test.cu on the port's reader of the INT8 latent records: every code with every finite FP16
    # scale, bit for bit. It needs a GPU and no model.
    maya_sycl_resolve(_twin tests/glm_lat8_test.dp.cpp)
    add_executable(glm_lat8_test ${_twin})
    target_link_libraries(glm_lat8_test PRIVATE maya_sycl_kernels)
    add_test(NAME glm_lat8_test COMMAND glm_lat8_test)
    set_tests_properties(glm_lat8_test PROPERTIES LABELS sycl_glm TIMEOUT 300 SKIP_RETURN_CODE 77)

    maya_sycl_resolve(_src src/core/glm_model_test.cpp)
    add_executable(glm_model_test ${_src})
    target_link_libraries(glm_model_test PRIVATE maya_sycl_engine maya_sycl_prefill)
    add_test(NAME glm_model_test COMMAND glm_model_test --selftest)
    # reads data/glm5-synth.gguf and its reference dumps, and writes a mutated copy beside the model
    set_tests_properties(glm_model_test PROPERTIES LABELS sycl_glm TIMEOUT 1500 SKIP_RETURN_CODE 77
                          WORKING_DIRECTORY ${MAYA_ROOT})

    maya_sycl_resolve(_src tests/glm_dsa/glmd_ref_parity.dp.cpp)
    add_executable(glmd_ref_parity ${_src})
    target_link_libraries(glmd_ref_parity PRIVATE maya_sycl_engine)
    add_test(NAME glmd_ref_parity COMMAND glmd_ref_parity)
    set_tests_properties(glmd_ref_parity PROPERTIES LABELS sycl_glm TIMEOUT 1500 SKIP_RETURN_CODE 77)

    maya_sycl_resolve(_src tests/glm_dsa/glmd_width_gpu_test.cpp)
    add_executable(glmd_width_gpu_test ${_src})
    target_link_libraries(glmd_width_gpu_test PRIVATE maya_sycl_engine)
    add_test(NAME glmd_width_gpu_test COMMAND glmd_width_gpu_test)
    set_tests_properties(glmd_width_gpu_test PROPERTIES LABELS sycl_glm TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # the port's own: held host memory on the card (include/maya/sycl_held_memory.hpp), which the GLM engine's RAM tier
    # is made of where it can be had. It needs a GPU and no model, and skips where the memory cannot be held.
    add_executable(held_memory_test tests/held_memory.cpp)
    target_link_libraries(held_memory_test PRIVATE maya_sycl_kernels)
    add_test(NAME held_memory_test COMMAND held_memory_test)
    set_tests_properties(held_memory_test PROPERTIES LABELS sycl_glm TIMEOUT 300 SKIP_RETURN_CODE 77)

    # the port's own: a stream's wait on another card's event (include/maya/sycl_queue.hpp, stream_wait_event; tools/
    # fixups.py, pass 28), which a layer split's hop between two parts stands on. It needs two GPUs and no model, and
    # skips where there is one.
    add_executable(stream_wait_event_test tests/stream_wait_event.cpp)
    target_link_libraries(stream_wait_event_test PRIVATE maya_sycl_kernels)
    add_test(NAME stream_wait_event_test COMMAND stream_wait_event_test)
    set_tests_properties(stream_wait_event_test PROPERTIES LABELS sycl_glm TIMEOUT 300 SKIP_RETURN_CODE 77)

    # the port's own: the copy lane on the card (include/maya/sycl_copy_lane.hpp), which a prompt's expert copies go
    # through beside the kernels. It needs a GPU and no model, and skips where the card has no copy-only queue.
    add_executable(copy_lane_test tests/copy_lane.cpp)
    target_link_libraries(copy_lane_test PRIVATE maya_sycl_kernels)
    add_test(NAME copy_lane_test COMMAND copy_lane_test)
    set_tests_properties(copy_lane_test PROPERTIES LABELS sycl_glm TIMEOUT 300 SKIP_RETURN_CODE 77)

    # the port's own: cudaEventElapsedTime without the wait (include/maya/sycl_queue.hpp, elapsed_ms), which a prompt
    # layer's reader of the prestaging's time stands on. It needs a GPU and no model, and skips where there is none.
    add_executable(elapsed_ms_test tests/elapsed_ms.cpp)
    target_link_libraries(elapsed_ms_test PRIVATE maya_sycl_kernels)
    add_test(NAME elapsed_ms_test COMMAND elapsed_ms_test)
    set_tests_properties(elapsed_ms_test PROPERTIES LABELS sycl_glm TIMEOUT 300 SKIP_RETURN_CODE 77)

    # the port's own: the copy lane's rate for a size of copy (a layer's prestaged experts' worth by default),
    # run on one card at a time, for the record of what a card's link carries. It needs a GPU and no model,
    # measures and prints (not a test), and skips where the card has no copy-only queue.
    add_executable(lane_rate tests/lane_rate.cpp)
    target_link_libraries(lane_rate PRIVATE maya_sycl_kernels)

    # --- the DeepSeek engine's GPU tests (the label sycl_ds4) ---------------------------------------------
    # maya's own, on twins of their sources, as maya registers them (root CMakeLists.txt): ds4_gguf_test, which maya
    # builds without a ctest of its own (its lanes are run by hand, docs/SETTINGS.md), ds4_route_count, and
    # ds4_multi_attn_test, which maya builds by name. All three need a GPU and no model.
    maya_sycl_resolve(_twin tests/ds4_gguf_test.dp.cpp)
    add_executable(ds4_gguf_test ${_twin})
    target_link_libraries(ds4_gguf_test PRIVATE maya_sycl_ds4)
    add_test(NAME ds4_gguf_test COMMAND ds4_gguf_test)
    set_tests_properties(ds4_gguf_test PROPERTIES LABELS sycl_ds4 TIMEOUT 1500 SKIP_RETURN_CODE 77)

    maya_sycl_resolve(_twin tests/ds4_route_count_test.dp.cpp)
    add_executable(ds4_route_count_test ${_twin})
    target_link_libraries(ds4_route_count_test PRIVATE maya_sycl_ds4)
    add_test(NAME ds4_route_count COMMAND ds4_route_count_test)
    set_tests_properties(ds4_route_count PROPERTIES LABELS sycl_ds4 TIMEOUT 60 SKIP_RETURN_CODE 77)

    maya_sycl_resolve(_twin tests/ds4_multi_attn_test.dp.cpp)
    add_executable(ds4_multi_attn_test ${_twin})
    target_link_libraries(ds4_multi_attn_test PRIVATE maya_sycl_ds4)
    add_test(NAME ds4_multi_attn_test COMMAND ds4_multi_attn_test)
    set_tests_properties(ds4_multi_attn_test PROPERTIES LABELS sycl_ds4 TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # --- the batched prompt path's kernels (the labels sycl_parity and sycl_glm) ---------------------------------
    # maya's own test of the path (tests/hip/prefill_mmq_parity.cpp) has instances for Q2_0 only: this is the port's, on
    # the port's kernels (native/mmq.cpp) for the packs' types, with maya's screen.  It needs a GPU and no model.
    maya_sycl_resolve(_twin tests/mmq_parity.dp.cpp)
    add_executable(mmq_parity ${_twin})
    target_link_libraries(mmq_parity PRIVATE maya_sycl_mmq ggml-cpu)
    add_test(NAME mmq_parity COMMAND mmq_parity)
    set_tests_properties(mmq_parity PROPERTIES LABELS "sycl_parity sycl_glm" TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # The attention kernel's (native/prompt_attn.cpp): a reference in double on the host, the edges of a token's cell
    # list, then its rate on 2048 tokens x 2048 cells.  It needs a GPU and no model.
    add_executable(prompt_attn_parity tests/prompt_attn_parity.cpp)
    target_link_libraries(prompt_attn_parity PRIVATE maya_sycl_attn)
    add_test(NAME prompt_attn_parity COMMAND prompt_attn_parity)
    set_tests_properties(prompt_attn_parity PROPERTIES LABELS "sycl_parity sycl_glm" TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # The chunked recurrence's (native/kda_chunk.cpp): the recurrence in double on the host at eight lengths, both
    # chunk sizes, and that the buffers it writes moved; then its rate on 2048 tokens x 64 heads.  It needs a GPU and
    # no model.
    add_executable(kda_chunk_parity tests/kda_chunk_parity.cpp)
    target_link_libraries(kda_chunk_parity PRIVATE maya_sycl_kda)
    add_test(NAME kda_chunk_parity COMMAND kda_chunk_parity)
    set_tests_properties(kda_chunk_parity PROPERTIES LABELS "sycl_parity sycl_glm" TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # The one-column Q6_K mat-vec's (native/mv_q6.cpp): against the twin's mv_kernel_t<14>, bit for bit, over the row
    # lengths and widths the engine's dense products have, one job and three in a batch; then the door's word and its
    # skip flag; then its rate against the twin's on two of the engine's shapes.  It needs a GPU and no model.
    add_executable(mv_q6_parity tests/mv_q6_parity.cpp)
    target_link_libraries(mv_q6_parity PRIVATE maya_sycl_kernels)
    add_test(NAME mv_q6_parity COMMAND mv_q6_parity)
    set_tests_properties(mv_q6_parity PROPERTIES LABELS "sycl_parity sycl_glm" TIMEOUT 1500 SKIP_RETURN_CODE 77)

    # The experts a token reads from its own card (native/moe_experts.cpp): against the twin's moe_gate_up and moe_down,
    # bit for bit, over the sizes, plan lengths and types in the test, the shared expert fused and not; then the doors'
    # word, the setting and the skip flag; then the rate of both at the engine's shapes.  It needs a GPU and no model.
    add_executable(moe_parity tests/moe_parity.cpp)
    target_link_libraries(moe_parity PRIVATE maya_sycl_kernels)
    add_test(NAME moe_parity COMMAND moe_parity)
    set_tests_properties(moe_parity PROPERTIES LABELS "sycl_parity sycl_glm" TIMEOUT 1500 SKIP_RETURN_CODE 77)
  endif()
endif()
