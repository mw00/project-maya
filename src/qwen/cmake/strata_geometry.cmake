# cmake/maya_qwen_geometry.cmake - choose the model shape the kernels are compiled for (include/strata/core/geometry.hpp).
#
#   -DSTRATA_GEOMETRY=<name>        include/strata/core/geometries/<name>.hpp   (default: flash_next)
#   -DSTRATA_GEOMETRY_FILE=<path>   any geometry header, for a shape that is not in the tree yet (day one of a new model)
#
# With neither set (or MAYA_QWEN_GEOMETRY=flash_next) nothing is added: no include directory, no definition, so the compile
# commands are the ones the build had before shapes were selectable.  Otherwise a one-line header
# <build>/maya_qwen_geometry/strata/core/geometry_selected.hpp names the chosen file and its directory goes first on the include
# path (geometry.hpp picks it up with __has_include).  Included by CMakeLists.txt, metal/CMakeLists.txt and sycl/CMakeLists.txt
# before any target is declared.
set(MAYA_QWEN_GEOMETRY "flash_next" CACHE STRING "model shape the kernels are compiled for: a header in include/strata/core/geometries")
set(MAYA_QWEN_GEOMETRY_FILE "" CACHE FILEPATH "a geometry header outside the tree (overrides MAYA_QWEN_GEOMETRY)")

get_filename_component(_maya_qwen_geo_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_maya_qwen_geo_dir "${_maya_qwen_geo_root}/include/strata/core/geometries")
file(GLOB _maya_qwen_geo_all RELATIVE "${_maya_qwen_geo_dir}" "${_maya_qwen_geo_dir}/*.hpp")
string(REGEX REPLACE "\.hpp" "" _maya_qwen_geo_names "${_maya_qwen_geo_all}")
list(SORT _maya_qwen_geo_names)

set(_maya_qwen_geo_header "")
if(MAYA_QWEN_GEOMETRY_FILE)
  if(NOT EXISTS "${MAYA_QWEN_GEOMETRY_FILE}")
    message(FATAL_ERROR "MAYA_QWEN_GEOMETRY_FILE=${MAYA_QWEN_GEOMETRY_FILE} does not exist")
  endif()
  get_filename_component(_maya_qwen_geo_header "${MAYA_QWEN_GEOMETRY_FILE}" ABSOLUTE)
  get_filename_component(_maya_qwen_geo_label "${MAYA_QWEN_GEOMETRY_FILE}" NAME_WE)
elseif(NOT MAYA_QWEN_GEOMETRY STREQUAL "flash_next")
  if(NOT EXISTS "${_maya_qwen_geo_dir}/${MAYA_QWEN_GEOMETRY}.hpp")
    string(REPLACE ";" ", " _maya_qwen_geo_list "${_maya_qwen_geo_names}")
    message(FATAL_ERROR "MAYA_QWEN_GEOMETRY=${MAYA_QWEN_GEOMETRY}: no include/strata/core/geometries/${MAYA_QWEN_GEOMETRY}.hpp (have: ${_maya_qwen_geo_list})")
  endif()
  set(_maya_qwen_geo_header "${_maya_qwen_geo_dir}/${MAYA_QWEN_GEOMETRY}.hpp")
  set(_maya_qwen_geo_label "${MAYA_QWEN_GEOMETRY}")
endif()

# The looped-core adapter (--loop-adapter, the owner's Qwen4-35B-A3B-Loop.safetensors, community #7673) is compiled into the q4_lite shape only:
# every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...) compiles the text it had before the adapter (MAYA_QWEN_WITH_LOOP undefined).
set(MAYA_QWEN_WITH_LOOP_BUILD OFF)
if(NOT MAYA_QWEN_GEOMETRY_FILE AND MAYA_QWEN_GEOMETRY STREQUAL "q4_lite")
  set(MAYA_QWEN_WITH_LOOP_BUILD ON)
  add_compile_definitions(MAYA_QWEN_WITH_LOOP=1)
  message(STATUS "strata: looped-core adapter compiled in (MAYA_QWEN_WITH_LOOP)")
endif()

# The Qwen4-35B-A3B decode / prefill speed-ups (include/strata/core/q4_opt.hpp, ported from alesha-pro/Strata qwen4-opt): the q4_lite shape only,
# every other build compiles the text it had before (MAYA_QWEN_Q4_OPT undefined).  MAYA_QWEN_Q4_OPT=0 in the environment switches them off at run time.
# The CUDA build only (-DSTRATA_ENABLE_CUDA=ON): a HIP q4_lite build (measured on no AMD card) and a Metal / SYCL / CPU-only q4_lite build compile the text they had (the fused router kernel
# native_router_topk_logits exists in kernels/cuda/native_router.cu only: a Metal q4_lite build with the macro on failed to link, found by the final pass on 507f1b34b2).
if(NOT MAYA_QWEN_GEOMETRY_FILE AND MAYA_QWEN_GEOMETRY STREQUAL "q4_lite" AND MAYA_QWEN_ENABLE_CUDA AND NOT MAYA_QWEN_ENABLE_HIP)
  add_compile_definitions(MAYA_QWEN_Q4_OPT=1)
endif()

if(_maya_qwen_geo_header)
  set(_maya_qwen_geo_out "${CMAKE_BINARY_DIR}/maya_qwen_geometry")
  file(MAKE_DIRECTORY "${_maya_qwen_geo_out}/strata/core")
  file(WRITE "${_maya_qwen_geo_out}/strata/core/geometry_selected.hpp.tmp"
       "// written by cmake/maya_qwen_geometry.cmake: the shape this build is compiled for\n#pragma once\n#include \"${_maya_qwen_geo_header}\"\n")
  configure_file("${_maya_qwen_geo_out}/strata/core/geometry_selected.hpp.tmp" "${_maya_qwen_geo_out}/strata/core/geometry_selected.hpp" COPYONLY)
  include_directories(BEFORE "${_maya_qwen_geo_out}")
  # --kv fp8 (include/strata/kernels/kv_fp8.hpp) is compiled into the non-default geometries only: the Flash-Next kernels stay the text they were
  add_compile_definitions(MAYA_QWEN_KV_FP8=1)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_maya_qwen_geo_header}")
  message(STATUS "strata: compiled geometry ${_maya_qwen_geo_label} (${_maya_qwen_geo_header})")
else()
  message(STATUS "strata: compiled geometry flash_next (default)")
endif()
