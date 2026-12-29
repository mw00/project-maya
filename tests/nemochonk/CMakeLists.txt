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

add_executable(nc-score "../../tools/nemochonk/nc_score.cpp")
target_link_libraries(nc-score PRIVATE ${_nc_backend_libs} nc_core)

add_executable(nc_test_kv_config test_kv_config.cpp)
target_include_directories(nc_test_kv_config PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk")
add_test(NAME nc_test_kv_config COMMAND nc_test_kv_config)

add_executable(nc_test_ar_slots test_ar_slots.cpp)
target_include_directories(nc_test_ar_slots PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../src/nemochonk")
add_test(NAME nc_test_ar_slots COMMAND nc_test_ar_slots)

if(MAYA_ENABLE_CUDA AND TARGET nc_gpu)
  add_executable(nc_test_kvarn_state test_kvarn_state.cpp)
  target_link_libraries(nc_test_kvarn_state PRIVATE nc_gpu nc_core)

  # The independent KVARn reference uses Qwen's host quantization routines.
  set(_q4_src "${CMAKE_CURRENT_LIST_DIR}/../../src/qwen4moe")
  add_library(nc_test_kvarn_reference STATIC
    "${_q4_src}/q4_quant.cpp" "${_q4_src}/q4_gguf.cpp" "${_q4_src}/q4_fitq.cpp"
    "${_q4_src}/q4_fitq_load.cpp" "${_q4_src}/q4_os.cpp" "${_q4_src}/q4_threads.cpp"
    "${_q4_src}/q4_numa.cpp")
  target_include_directories(nc_test_kvarn_reference PUBLIC "${_q4_src}")
  target_link_libraries(nc_test_kvarn_reference PRIVATE Threads::Threads)
  if(WIN32)
    target_compile_definitions(nc_test_kvarn_reference PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(nc_test_kvarn_reference PRIVATE -ffp-contract=off)
  endif()
  foreach(case IN ITEMS store attn)
    set(test nc_test_kvarn_${case})
    add_executable(${test} "test_kvarn_${case}.cu")
    target_link_libraries(${test} PRIVATE nc_test_kvarn_reference)
    target_compile_options(${test} PRIVATE --fmad=false)
    set_target_properties(${test} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                          CUDA_ARCHITECTURES "${NC_CUDA_ARCHITECTURES}")
    add_test(NAME ${test} COMMAND ${test})
    set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()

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

if(TARGET nc_test_batch_draft)
  add_test(NAME nc_test_batch_draft COMMAND $<TARGET_FILE:nc_test_batch_draft>)
endif()

if(TARGET nc_test_lookup_json)
  add_test(NAME nc_test_lookup_json COMMAND $<TARGET_FILE:nc_test_lookup_json>)
endif()

if(TARGET nc_test_vision_prefix)
  add_test(NAME nc_test_vision_prefix COMMAND $<TARGET_FILE:nc_test_vision_prefix>)
endif()

if(TARGET nc_test_vision_vram_lend)
  add_test(NAME nc_test_vision_vram_lend COMMAND $<TARGET_FILE:nc_test_vision_vram_lend>)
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
  if(TARGET nc_test_kvarn_state)
    set(_state_model "${CMAKE_CURRENT_BINARY_DIR}/tiny-kvarn-state.gguf")
    add_test(NAME nc_test_kvarn_state_fixture
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../../tools/nemochonk/make_tiny_gguf.py"
                     "${_state_model}" --kvarn --mtp --pattern "MEM*E*E*EME")
    set_tests_properties(nc_test_kvarn_state_fixture PROPERTIES FIXTURES_SETUP kvarn_state)
    add_test(NAME nc_test_kvarn_state COMMAND nc_test_kvarn_state "${_state_model}")
    add_test(NAME nc_test_kvarn_state_tp COMMAND nc_test_kvarn_state "${_state_model}" --tp)
    set_tests_properties(nc_test_kvarn_state_tp PROPERTIES ENVIRONMENT "MAYA_NC_TP=1")
    set_tests_properties(nc_test_kvarn_state nc_test_kvarn_state_tp PROPERTIES
                         FIXTURES_REQUIRED kvarn_state RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
  endif()
  add_test(NAME nc_test_score
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_score.py"
                   --engine "$<TARGET_FILE:nc-score>"
                   --maker "${CMAKE_CURRENT_LIST_DIR}/../../tools/nemochonk/make_tiny_gguf.py")
  add_test(NAME nc_test_tiny_gguf
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_tiny_gguf.py")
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
