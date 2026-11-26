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
set(MAYA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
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
  foreach(f IN LISTS ARGN)
    if(f MATCHES "\\.cu$")
      string(REGEX REPLACE "\\.cu$" ".dp.cpp" m "${f}")
      if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${m})
        list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${m})
      else()
        message(FATAL_ERROR "no migrated copy of ${f} (expected sycl/${m}: sycl/tools/migrate.sh ${f})")
      endif()
    elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
      list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${f})
    elseif(EXISTS ${MAYA_ROOT}/${f})
      list(APPEND r ${MAYA_ROOT}/${f})
    else()
      message(FATAL_ERROR "no such source: ${f}")
    endif()
  endforeach()
  set(${out} ${r} PARENT_SCOPE)
endfunction()

add_library(maya_sycl_includes INTERFACE)
target_include_directories(maya_sycl_includes INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include            # migrated headers + dpct/ helpers, first
  ${MAYA_ROOT}/include
  ${MAYA_ROOT}/third_party/ggml
  ${MAYA_ROOT}/src/kernels/cuda)                 # a kernel-local .cuh the tool left as it was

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

# --- maya_core: the device and its memory ----------------------------------------------------------------------
maya_root_call(_maya_core_src "add_library(maya_core STATIC")
maya_sycl_resolve(_core ${_maya_core_src})
add_library(maya_sycl_core STATIC ${_core})
target_link_libraries(maya_sycl_core PUBLIC maya_sycl_includes maya_sycl_build)

# --- the GPU kernels (the CUDA build's maya_kernels) -----------------------------------------------------------
maya_root_call(_maya_kernels_src "add_library(maya_kernels STATIC")
maya_sycl_resolve(_kernels ${_maya_kernels_src})
add_library(maya_sycl_kernels STATIC ${_kernels})
target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_core)

# sycl_probe: each GPU's name and memory, the PCIe copy rates, the device read bandwidth, the card-to-card copy.
add_executable(sycl_probe probe/sycl_probe.cpp)
target_link_libraries(sycl_probe PRIVATE maya_sycl_includes maya_sycl_build)

# --- the kernel parity self-tests (each runs on the card and compares against a CPU reference) ---------------------
option(MAYA_SYCL_PARITY "Build the kernel parity tests" ON)
if(MAYA_SYCL_PARITY)
  enable_testing()
  enable_language(C)

  # the migration tool's own tests, on the host: sycl/tools/fixups_test.py
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME sycl_fixups_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/fixups_test.py)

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
  add_library(maya_sycl_kernels_cpu STATIC
              ${_cpu_dir}/pool.cpp ${_cpu_dir}/expert_layout.cpp ${_cpu_dir}/exl3_ref.cpp ${_cpu_dir}/exl3_cpu.cpp
              ${_cpu_dir}/native_expert.cpp ${_cpu_dir}/iq2v_rows.cpp ${_cpu_dir}/iq3v_rows.cpp
              ${_cpu_dir}/glm_lane_row4.cpp ${_cpu_dir}/expert.cpp ${_cpu_dir}/iq_avx512_one.cpp
              ${_cpu_avx2} ${_cpu_avx512})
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

  # --- the parity programs --------------------------------------------------------------------------------
  # <program> [arguments...]: what maya registers for maya_kernels (root CMakeLists.txt), in the order of its list.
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
endif()
