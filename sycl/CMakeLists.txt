# Project Maya on Intel GPUs: the SYCL build of the engine (docs/INTEL_ARC.md).
#
# A separate project on purpose. The top-level build describes the CUDA engine; every source it lists is taken from
# ../src unless this directory carries a migrated copy: `src/X.cu` -> `sycl/src/X.dp.cpp`, `src/X.cpp` ->
# `sycl/src/X.cpp` (the host files that called the CUDA runtime). Headers resolve the same way through the include
# order. The CUDA sources are never edited, so the port is the content of this directory plus the tool that produced it
# (tools/migrate.sh).
#
#   cmake -S sycl -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx && cmake --build build-sycl
#
# Device code is JIT-compiled from SPIR-V unless MAYA_SYCL_AOT names a device (bmg-g21 for the Arc Pro B60).
cmake_minimum_required(VERSION 3.24)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists.txt _maya_project_line REGEX "^project\\(maya VERSION [0-9.]+")
string(REGEX MATCH "VERSION ([0-9.]+)" _maya_version_match "${_maya_project_line}")
project(maya_sycl VERSION ${CMAKE_MATCH_1} LANGUAGES C CXX)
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
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_sycl_flags}>" -fp-model=precise -Wno-unused-parameter
                    -Wno-unused-variable -Wno-deprecated-declarations)
add_link_options(${_sycl_link})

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
  ${CMAKE_CURRENT_SOURCE_DIR}/include   # migrated headers + dpct/ helpers, first
  ${MAYA_ROOT}/include)

# --- the GPU kernels --------------------------------------------------------------------------------------
# The kernel files of the CUDA build's maya_kernels that have a migrated copy (sycl/tools/migrate.sh makes one).
set(_kernel_cu dequant_s2 s2_gemv)
set(_kernel_files "")
foreach(k IN LISTS _kernel_cu)
  list(APPEND _kernel_files src/kernels/cuda/${k}.cu)
endforeach()
maya_sycl_resolve(_kernels ${_kernel_files})
add_library(maya_sycl_kernels STATIC ${_kernels})
target_link_libraries(maya_sycl_kernels PUBLIC maya_sycl_includes)

# sycl_probe: each GPU's name and memory, the PCIe copy rates, the device read bandwidth, the card-to-card copy.
add_executable(sycl_probe probe/sycl_probe.cpp)
target_link_libraries(sycl_probe PRIVATE maya_sycl_includes)

# --- the kernel parity self-tests (each runs on the card and compares against a CPU reference) ---------------------
option(MAYA_SYCL_PARITY "Build the kernel parity tests" ON)
if(MAYA_SYCL_PARITY)
  enable_testing()
  foreach(p IN ITEMS dequant_s2 s2_gemv)
    maya_sycl_resolve(_src src/kernels/${p}_parity.cpp)
    add_executable(${p}_parity ${_src})
    target_link_libraries(${p}_parity PRIVATE maya_sycl_kernels)
    add_test(NAME ${p}_parity COMMAND ${p}_parity --selftest)
    set_tests_properties(${p}_parity PROPERTIES LABELS sycl_parity TIMEOUT 600 SKIP_RETURN_CODE 77)
  endforeach()
endif()
