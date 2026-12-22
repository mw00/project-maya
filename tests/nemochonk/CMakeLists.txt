cmake_minimum_required(VERSION 3.21)
project(nemochonk_standalone LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
option(MAYA_ENABLE_CUDA "Build the CUDA backend" OFF)
option(MAYA_ENABLE_HIP "Build the HIP backend" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(NC_STANDALONE ON)
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/nemochonk.cmake")

if(TARGET nc_test_uma_plan)
  add_test(NAME nc_test_uma_plan COMMAND $<TARGET_FILE:nc_test_uma_plan>)
endif()

if(TARGET nc_test_kv_stream_plan)
  add_test(NAME nc_test_kv_stream_plan COMMAND $<TARGET_FILE:nc_test_kv_stream_plan>)
endif()

if(TARGET nc_test_split_bf16)
  add_test(NAME nc_test_split_bf16 COMMAND $<TARGET_FILE:nc_test_split_bf16>)
endif()

if(TARGET nc_test_p2p_probe)
  add_test(NAME nc_test_p2p_probe COMMAND $<TARGET_FILE:nc_test_p2p_probe>)
endif()

if(TARGET nc_test_ablate)
  add_test(NAME nc_test_ablate COMMAND $<TARGET_FILE:nc_test_ablate>)
endif()

if(TARGET nc_test_draft_policy)
  add_test(NAME nc_test_draft_policy COMMAND $<TARGET_FILE:nc_test_draft_policy>)
endif()

if(TARGET nc_test_vision_prefix)
  add_test(NAME nc_test_vision_prefix COMMAND $<TARGET_FILE:nc_test_vision_prefix>)
endif()

if(TARGET nc_test_tp_mtp_logits)
  add_test(NAME nc_test_tp_mtp_logits COMMAND $<TARGET_FILE:nc_test_tp_mtp_logits>)
endif()

if(TARGET nc_test_unmap_nossd)
  add_test(NAME nc_test_unmap_nossd COMMAND $<TARGET_FILE:nc_test_unmap_nossd>)
endif()

if(TARGET nc_test_tiers_io)
  add_test(NAME nc_test_tiers_io COMMAND $<TARGET_FILE:nc_test_tiers_io>)
endif()

if(TARGET nc_test_rhelper)
  add_test(NAME nc_test_rhelper COMMAND $<TARGET_FILE:nc_test_rhelper>)
endif()

find_package(Python3 COMPONENTS Interpreter)

# The dense EXL3 kernels of src/nemochonk/gpu/nc_exl3_gpu.cu on the host (cuda_host/: the file's launches rewritten
# for a C++ compiler, the device emulated with threads) - in a build without a GPU backend, where FP16 is a type.
if(Python3_Interpreter_FOUND AND NOT MSVC AND NOT MAYA_ENABLE_CUDA AND NOT MAYA_ENABLE_HIP AND NOT MAYA_ENABLE_SYCL
   AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_exl3_dense_host.cpp")
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("int main() { _Float16 h = (_Float16) 1.5f; return (int) (float) h - 1; }" NC_HAVE_FLOAT16)
  if(NC_HAVE_FLOAT16)
    set(_nc_host_cu "${CMAKE_CURRENT_BINARY_DIR}/nc_exl3_gpu_host.cpp")
    add_custom_command(
      OUTPUT "${_nc_host_cu}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/cuda_host/rewrite.py"
              "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk/gpu/nc_exl3_gpu.cu" "${_nc_host_cu}"
      DEPENDS "${CMAKE_CURRENT_LIST_DIR}/cuda_host/rewrite.py"
              "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk/gpu/nc_exl3_gpu.cu"
      VERBATIM)
    add_executable(nc_test_exl3_dense_host "${CMAKE_CURRENT_LIST_DIR}/test_exl3_dense_host.cpp" "${_nc_host_cu}")
    target_include_directories(nc_test_exl3_dense_host PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda_host"
                               "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk/gpu")
    target_link_libraries(nc_test_exl3_dense_host PRIVATE nc_core)
    target_compile_options(nc_test_exl3_dense_host PRIVATE -ffp-contract=off)
    set_target_properties(nc_test_exl3_dense_host PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    add_test(NAME nc_test_exl3_dense_host COMMAND $<TARGET_FILE:nc_test_exl3_dense_host>)
    # the expert kernels the same way, at the half-integer K too (1.5 / 2.5 / 3.5)
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_exl3_expert_host.cpp")
      add_executable(nc_test_exl3_expert_host "${CMAKE_CURRENT_LIST_DIR}/test_exl3_expert_host.cpp" "${_nc_host_cu}")
      target_include_directories(nc_test_exl3_expert_host PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda_host"
                                 "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk/gpu")
      target_link_libraries(nc_test_exl3_expert_host PRIVATE nc_core)
      target_compile_options(nc_test_exl3_expert_host PRIVATE -ffp-contract=off)
      set_target_properties(nc_test_exl3_expert_host PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                            CXX_EXTENSIONS OFF)
      add_test(NAME nc_test_exl3_expert_host COMMAND $<TARGET_FILE:nc_test_exl3_expert_host>)
    endif()
  endif()
endif()

if(TARGET nc_mtp_exl3)
  add_test(NAME nc_test_mtp_exl3_self COMMAND $<TARGET_FILE:nc_mtp_exl3> --selftest "${CMAKE_CURRENT_BINARY_DIR}")
endif()

if(TARGET nc_tf_mtp_pack)
  add_test(NAME nc_test_tf_mtp_pack_self COMMAND $<TARGET_FILE:nc_tf_mtp_pack> --selftest "${CMAKE_CURRENT_BINARY_DIR}")
endif()

if(Python3_Interpreter_FOUND)
  add_test(NAME nc_test_engine
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_engine.py"
                   --engine "$<TARGET_FILE:maya-nemochonk>"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_exl3_engine.py")
    add_test(NAME nc_test_exl3_engine
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_exl3_engine.py"
                     --engine "$<TARGET_FILE:maya-nemochonk>"
             WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_mtp_exl3.py" AND TARGET nc_mtp_exl3 AND TARGET nc_test_mtp)
    add_test(NAME nc_test_mtp_exl3_engine
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_mtp_exl3.py"
                     --tool "$<TARGET_FILE:nc_mtp_exl3>" --mtp-test "$<TARGET_FILE:nc_test_mtp>"
             WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_tf_mtp_pack.py" AND TARGET nc_tf_mtp_pack AND TARGET nc_test_mtp)
    add_test(NAME nc_test_tf_mtp_pack_engine
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_tf_mtp_pack.py"
                     --tool "$<TARGET_FILE:nc_tf_mtp_pack>" --mtp-test "$<TARGET_FILE:nc_test_mtp>"
             WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_ablate_engine.py")
    add_test(NAME nc_test_ablate_engine
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_ablate_engine.py"
                     --engine "$<TARGET_FILE:maya-nemochonk>"
             WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/test_slot_keep.py")
    add_test(NAME nc_test_slot_keep
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_slot_keep.py"
                     --engine "$<TARGET_FILE:maya-nemochonk>"
             WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  endif()
endif()
