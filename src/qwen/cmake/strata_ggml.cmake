# cmake/strata_ggml.cmake - where ggml comes from in a TEST build: the tree vendored in third_party/strata-ggml, or -DMAYA_QWEN_ORACLE_GGML_DIR=<llama.cpp / fork checkout>.
# A release engine builds no ggml at all (see CMakeLists.txt); the oracle option exists for the parity tests and is refused without MAYA_QWEN_BUILD_TESTS.
#
# Every block below is a macro: it runs in the scope of the caller (CMakeLists.txt calls it where the block used to be), so variables, targets and
# their order are those of the single-file CMakeLists.txt it was cut from (cleanup 5.4; the build graph is identical).

# which ggml tree a test build compiles as its oracle: the vendored third_party/strata-ggml, or the -DMAYA_QWEN_ORACLE_GGML_DIR checkout (repo_root: the checkout)
macro(maya_qwen_ggml_resolve repo_root)
if(DEFINED CACHE{GGML_CCACHE})
  option(GGML_CCACHE "ggml: use ccache if available" ON)
endif()
set(MAYA_QWEN_ORACLE_GGML_DIR "" CACHE PATH "test oracle only: a llama.cpp (or fork) checkout to compile ggml from instead of the vendored third_party/strata-ggml; needs MAYA_QWEN_BUILD_TESTS=ON, never part of a release build")
if(MAYA_QWEN_ORACLE_GGML_DIR AND NOT MAYA_QWEN_BUILD_TESTS AND NOT MAYA_QWEN_SYCL_PARITY)
  message(FATAL_ERROR "MAYA_QWEN_ORACLE_GGML_DIR is a test oracle: it needs -DMAYA_QWEN_BUILD_TESTS=ON (or MAYA_QWEN_SYCL_PARITY on SYCL); a release build links no ggml")
endif()
if(MAYA_QWEN_ORACLE_GGML_DIR)
  set(_maya_qwen_ggml_root "${MAYA_QWEN_ORACLE_GGML_DIR}")
else()
  get_filename_component(_maya_qwen_ggml_root "${repo_root}/third_party/strata-ggml" ABSOLUTE)   # (normalised: sycl/ and metal/ pass <repo>/sycl/..)
endif()
endmacro()

# the root project's ggml-base / ggml-cpu: the forced GGML_* options per build kind (portable, ISA floor, native) and the subproject
macro(maya_qwen_ggml_configure_root)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(MAYA_QWEN_PORTABLE AND NOT MAYA_QWEN_CPU_X86)
    # arm64 (DGX Spark: Cortex-X925 + A725): ggml-cpu for any Armv8.2 CPU with dot product, FP16 and int8 matmul instead of the build
    # host's, so the engine built here does not depend on which core the compiler ran on.  Without it GGML_NATIVE OFF would leave
    # ggml-cpu at plain armv8-a, and a native pack's CPU experts would lose the NEON dot products.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(MAYA_QWEN_ARM64_ARCH "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "arm64: ggml-cpu's -march for a MAYA_QWEN_PORTABLE build")
    set(GGML_CPU_ARM_ARCH "${MAYA_QWEN_ARM64_ARCH}" CACHE STRING "" FORCE)
  elseif(MAYA_QWEN_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(MAYA_QWEN_ISA_FLOOR)
    # the experimental older-CPU build (MAYA_QWEN_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Strata_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(MAYA_QWEN_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  add_subdirectory(${_maya_qwen_ggml_root}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
endmacro()

