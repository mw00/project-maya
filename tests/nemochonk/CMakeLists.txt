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

add_executable(nc_test_exl3 test_exl3.cpp)
target_link_libraries(nc_test_exl3 PRIVATE nc_core)
if(MAYA_ENABLE_HIP)
  target_link_libraries(nc_test_exl3 PRIVATE nc_gpu)
endif()
add_test(NAME nc_test_exl3 COMMAND nc_test_exl3)

if(TARGET nc_test_uma_plan)
  add_test(NAME nc_test_uma_plan COMMAND $<TARGET_FILE:nc_test_uma_plan>)
endif()

if(TARGET nc_test_kv_stream_plan)
  add_test(NAME nc_test_kv_stream_plan COMMAND $<TARGET_FILE:nc_test_kv_stream_plan>)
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
if(Python3_Interpreter_FOUND)
  add_test(NAME nc_test_concurrent_drafting
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_concurrent_drafting.py"
                   --engine "$<TARGET_FILE:maya-nemochonk>"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(nc_test_concurrent_drafting PROPERTIES TIMEOUT 120)
  add_test(NAME nc_test_engine
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_engine.py"
                   --engine "$<TARGET_FILE:maya-nemochonk>"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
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
