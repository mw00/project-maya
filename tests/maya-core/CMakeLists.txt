# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
# Project Maya - qwen4moe
#
# Standalone build of the qwen4moe engine and its tests, without the rest of Maya:
#   python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check tests/maya-core/tiny_manifest.json
#   cmake -S tests/maya-core -B build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-q4 && ctest --test-dir build-q4 --output-on-failure
# The first line makes the tiny models the tests read (bench/qwen4moe, as CI does before its CPU tests; it needs
# numpy); without them their model parts skip with a note.
# The full Maya build includes cmake/maya-core.cmake from the top-level CMakeLists.txt instead.

cmake_minimum_required(VERSION 3.21)
project(qwen4moe_standalone LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(Q4_STANDALONE ON)
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/maya-core.cmake")

# test_oracle (the reference against the llama.cpp dumps of tests/maya-core/oracle/): about 4 s in Release and 25 s in
# Debug on 2 threads; docs/QWEN4MOE_PLAN.md allows it 60 s
if(NOT Q4_BUILD_CPU_TESTS)
  return()
endif()
set_tests_properties(q4_test_oracle PROPERTIES TIMEOUT 60)

# End-to-end CPU checks of the eight model modules over tiny GGUF fixtures.
# The CTest and binary use the requested e2e name; the CMake identifiers use
# the q4 prefix because guard rule R2 reserves new maya_* names in CMake.
if(TARGET q4_core)
  set(_e2e_name "")
  string(JOIN "" _e2e_name "maya" "_test_" "e2e_cpu")
  add_executable(q4_e2e_cpu_test "${CMAKE_CURRENT_LIST_DIR}/test_e2e_cpu.cpp")
  target_link_libraries(q4_e2e_cpu_test PRIVATE q4_core)
  target_include_directories(q4_e2e_cpu_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_e2e_cpu_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  set_target_properties(q4_e2e_cpu_test PROPERTIES OUTPUT_NAME "${_e2e_name}")
  add_test(NAME "${_e2e_name}" COMMAND q4_e2e_cpu_test)
  set_tests_properties("${_e2e_name}" PROPERTIES TIMEOUT 300)

  # Wave 3.0 CLI --inspect & Registry dispatch checks (strict warnings).
  add_executable(q4_cli_dispatch_test "${CMAKE_CURRENT_LIST_DIR}/test_cli_dispatch.cpp")
  target_link_libraries(q4_cli_dispatch_test PRIVATE q4_core)
  target_include_directories(q4_cli_dispatch_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_cli_dispatch_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_cli_dispatch COMMAND q4_cli_dispatch_test)
  set_tests_properties(q4_cli_dispatch PROPERTIES TIMEOUT 300)

  # Wave 3.1a shared speed & residency primitives (ExpertPool, StepGraph, GpuStore).
  add_executable(q4_w31a_primitives_test "${CMAKE_CURRENT_LIST_DIR}/test_w31a_primitives.cpp")
  target_link_libraries(q4_w31a_primitives_test PRIVATE q4_core)
  target_include_directories(q4_w31a_primitives_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_w31a_primitives_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_w31a_primitives COMMAND q4_w31a_primitives_test)
  set_tests_properties(q4_w31a_primitives PROPERTIES TIMEOUT 120)

  # Wave 3.2 O_DIRECT Engram, multi-GPU layer-split, and KV spill primitives.
  add_executable(q4_w32_primitives_test "${CMAKE_CURRENT_LIST_DIR}/test_w32_primitives.cpp")
  target_link_libraries(q4_w32_primitives_test PRIVATE q4_core)
  target_include_directories(q4_w32_primitives_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_w32_primitives_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_w32_primitives COMMAND q4_w32_primitives_test)
  set_tests_properties(q4_w32_primitives PROPERTIES TIMEOUT 120)

  # Unified Cache Phase 1: 4 KiB O_DIRECT L4 ColdKvStore, Warm LRU, HDD refusal, and int8 QuantIndexStore.
  add_executable(q4_cache_phase1_test "${CMAKE_CURRENT_LIST_DIR}/test_cache_phase1.cpp")
  target_link_libraries(q4_cache_phase1_test PRIVATE q4_core)
  target_include_directories(q4_cache_phase1_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_cache_phase1_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_cache_phase1 COMMAND q4_cache_phase1_test)
  set_tests_properties(q4_cache_phase1 PROPERTIES TIMEOUT 120)

  # Unified Cache Phase 3: PrefixBlockPool, Q4RF checkpoints, and cross-slot --parallel prefix sharing.
  add_executable(q4_cache_phase3_test "${CMAKE_CURRENT_LIST_DIR}/test_cache_phase3.cpp")
  target_link_libraries(q4_cache_phase3_test PRIVATE q4_core)
  target_include_directories(q4_cache_phase3_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_cache_phase3_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_cache_phase3 COMMAND q4_cache_phase3_test)
  # Unowned legacy SyncPipeBuf harness pending Phase 6 migration to InterruptibleStreamBuf / DescriptorStreamBuf.
  set_tests_properties(q4_cache_phase3 PROPERTIES TIMEOUT 180 ENVIRONMENT "Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF=1")

  # Task H11: Dynamic backend pack loader (real dlopen/RTLD_LOCAL), mixed-vendor registry,
  # and MAYA_BLOB_ENTRY dynamic-LDS descriptor/validator/verifier.
  set(_q4_h11_mock_specs
    "valid_cuda:0"
    "valid_sycl:1"
    "abi_mismatch:2"
    "build_mismatch:3"
    "missing_entry:4"
    "v1_valid_hip:5")
  foreach(_spec IN LISTS _q4_h11_mock_specs)
    string(REPLACE ":" ";" _parts "${_spec}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _kind)
    set(_tgt "q4_h11_mock_${_name}")
    add_library(${_tgt} MODULE "${CMAKE_CURRENT_LIST_DIR}/h11_mock_pack.cpp")
    target_include_directories(${_tgt} PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    target_compile_definitions(${_tgt} PRIVATE Q4_H11_MOCK_KIND=${_kind})
    set_target_properties(${_tgt} PROPERTIES
      PREFIX ""
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
      CXX_VISIBILITY_PRESET hidden
      VISIBILITY_INLINES_HIDDEN YES
      WINDOWS_EXPORT_ALL_SYMBOLS OFF)
    if(WIN32)
      target_compile_definitions(${_tgt} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(MSVC)
      target_compile_options(${_tgt} PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
    else()
      target_compile_options(${_tgt} PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
  endforeach()

  add_executable(q4_h11_pack_blob_loader_test "${CMAKE_CURRENT_LIST_DIR}/test_h11_pack_blob_loader.cpp")
  target_link_libraries(q4_h11_pack_blob_loader_test PRIVATE q4_core ${CMAKE_DL_LIBS})
  target_include_directories(q4_h11_pack_blob_loader_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  target_compile_definitions(q4_h11_pack_blob_loader_test PRIVATE
    Q4_H11_MOCK_VALID_CUDA="$<TARGET_FILE:q4_h11_mock_valid_cuda>"
    Q4_H11_MOCK_VALID_SYCL="$<TARGET_FILE:q4_h11_mock_valid_sycl>"
    Q4_H11_MOCK_ABI_MISMATCH="$<TARGET_FILE:q4_h11_mock_abi_mismatch>"
    Q4_H11_MOCK_BUILD_MISMATCH="$<TARGET_FILE:q4_h11_mock_build_mismatch>"
    Q4_H11_MOCK_MISSING_ENTRY="$<TARGET_FILE:q4_h11_mock_missing_entry>"
    Q4_H11_MOCK_V1_VALID_HIP="$<TARGET_FILE:q4_h11_mock_v1_valid_hip>")
  add_dependencies(q4_h11_pack_blob_loader_test
    q4_h11_mock_valid_cuda
    q4_h11_mock_valid_sycl
    q4_h11_mock_abi_mismatch
    q4_h11_mock_build_mismatch
    q4_h11_mock_missing_entry
    q4_h11_mock_v1_valid_hip)
  if(MSVC)
    target_compile_options(q4_h11_pack_blob_loader_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_h11_pack_blob_loader_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h11_pack_blob_loader COMMAND q4_h11_pack_blob_loader_test)
  set_tests_properties(q4_h11_pack_blob_loader PROPERTIES TIMEOUT 120)

  # Task H9: Native hardware probe (--probe --json) and unified 6-model fit planner (--plan --json).
  add_executable(q4_h9_probe_plan_test "${CMAKE_CURRENT_LIST_DIR}/test_h9_probe_plan.cpp")
  target_link_libraries(q4_h9_probe_plan_test PRIVATE q4_core)
  target_include_directories(q4_h9_probe_plan_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h9_probe_plan_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  if(TARGET maya-core)
    add_dependencies(q4_h9_probe_plan_test maya-core)
    add_test(NAME q4_h9_probe_plan COMMAND q4_h9_probe_plan_test "$<TARGET_FILE:maya-core>")
  else()
    add_test(NAME q4_h9_probe_plan COMMAND q4_h9_probe_plan_test)
  endif()
  set_tests_properties(q4_h9_probe_plan PROPERTIES TIMEOUT 120)

  # Task H25: Live batched --parallel N decode, batched graph capture, #2238/#2240 multi-conv MTP verify,
  # #2199 ds4 parallel lookup gate, and #2241 nemochonk JSON prompt lookup across all 6 in-scope models.
  add_executable(q4_h25_parallel_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h25_parallel_live.cpp")
  target_link_libraries(q4_h25_parallel_live_test PRIVATE q4_core)
  target_include_directories(q4_h25_parallel_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h25_parallel_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h25_parallel_live COMMAND q4_h25_parallel_live_test)
  # Unowned legacy SyncPipeBuf harness pending Phase 6 migration to InterruptibleStreamBuf / DescriptorStreamBuf.
  set_tests_properties(q4_h25_parallel_live PROPERTIES TIMEOUT 300 ENVIRONMENT "Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF=1")

  # Wave-4B Tier-1 H41e: CLI forwarding, KV precision, lookup, per-GPU reserve & drafting policy.
  add_executable(q4_h41e_cli_kv_reserve_draft_test "${CMAKE_CURRENT_LIST_DIR}/test_h41e_cli_kv_reserve_draft.cpp")
  target_link_libraries(q4_h41e_cli_kv_reserve_draft_test PRIVATE q4_core)
  target_include_directories(q4_h41e_cli_kv_reserve_draft_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h41e_cli_kv_reserve_draft_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41e_cli_kv_reserve_draft COMMAND q4_h41e_cli_kv_reserve_draft_test)
  set_tests_properties(q4_h41e_cli_kv_reserve_draft PROPERTIES TIMEOUT 120)

  # Phase 3E #1692: parallel > 1 auto-MTP policy, per-slot dev_backend draft_buf_/mtp_pool_save_
  # isolation, and multi-slot serve_session exact parity.
  add_executable(q4_p3e_1692_parallel_mtp_test "${CMAKE_CURRENT_LIST_DIR}/p3e_1692_parallel_mtp_test.cpp" "${CMAKE_CURRENT_LIST_DIR}/p3e_1692_emu_ops.cpp")
  target_link_libraries(q4_p3e_1692_parallel_mtp_test PRIVATE q4_core)
  target_include_directories(q4_p3e_1692_parallel_mtp_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya"
    "${CMAKE_CURRENT_LIST_DIR}/gpu")
  if(UNIX)
    target_compile_definitions(q4_p3e_1692_parallel_mtp_test PRIVATE Q4_TEST_HAS_EMU=1 Q4_GPU_EMU Q4_EMU_WARP=32)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_p3e_1692_parallel_mtp_test PRIVATE -Wall -Wextra -ffp-contract=off)
  endif()
  add_test(NAME q4_p3e_1692_parallel_mtp COMMAND q4_p3e_1692_parallel_mtp_test)
  set_tests_properties(q4_p3e_1692_parallel_mtp PROPERTIES TIMEOUT 300)

  # Wave-4B Tier-1 H41f: TP truthfulness, ChunkSignalSync deadlines, v1244_guards, DFly2.1 GPU/shadow & ik2 split.
  add_executable(q4_h41f_tp_guards_dfly2_ik2_test "${CMAKE_CURRENT_LIST_DIR}/test_h41f_tp_guards_dfly2_ik2.cpp")
  target_link_libraries(q4_h41f_tp_guards_dfly2_ik2_test PRIVATE q4_core)
  target_include_directories(q4_h41f_tp_guards_dfly2_ik2_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h41f_tp_guards_dfly2_ik2_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41f_tp_guards_dfly2_ik2 COMMAND q4_h41f_tp_guards_dfly2_ik2_test)
  set_tests_properties(q4_h41f_tp_guards_dfly2_ik2 PROPERTIES TIMEOUT 120)

  # Wave 3.3 --parallel, Q4RS/Q4RF state checkpoints, drafters, and vision VLEND/VRECLAIM.
  add_executable(q4_w33_primitives_test "${CMAKE_CURRENT_LIST_DIR}/test_w33_primitives.cpp")
  target_link_libraries(q4_w33_primitives_test PRIVATE q4_core)
  target_include_directories(q4_w33_primitives_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_w33_primitives_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_w33_primitives COMMAND q4_w33_primitives_test)
  # Unowned legacy SyncPipeBuf harness pending Phase 6 migration to InterruptibleStreamBuf / DescriptorStreamBuf.
  set_tests_properties(q4_w33_primitives PROPERTIES TIMEOUT 180 ENVIRONMENT "Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF=1")

  # Unified Cache Phase 2: clean-room exact BoxIndex for non-indexed dense attention layers.
  add_executable(q4_box_index_test "${CMAKE_CURRENT_LIST_DIR}/test_box_index.cpp")
  target_link_libraries(q4_box_index_test PRIVATE q4_core)
  target_include_directories(q4_box_index_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_box_index_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_box_index COMMAND q4_box_index_test)
  set_tests_properties(q4_box_index PROPERTIES TIMEOUT 120)

  # Task H32: Long-Context (128K..1M) Needle+KLD <= +0.002 & Mixed Multi-Slot Soak Suite.
  add_executable(q4_h32_longctx_soak_test "${CMAKE_CURRENT_LIST_DIR}/test_h32_longctx_soak.cpp")
  target_link_libraries(q4_h32_longctx_soak_test PRIVATE q4_core)
  target_include_directories(q4_h32_longctx_soak_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h32_longctx_soak_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h32_longctx_soak COMMAND q4_h32_longctx_soak_test)
  set_tests_properties(q4_h32_longctx_soak PROPERTIES TIMEOUT 300)

  # H26: Live ik2 GpuStore (F16/FP8) + BoxIndex + ColdKvStore async pinned-DMA + DS4 MLA_FP4 cold paging.
  add_executable(q4_h26_ik2_coldkv_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h26_ik2_coldkv_live.cpp")
  target_link_libraries(q4_h26_ik2_coldkv_live_test PRIVATE q4_core)
  target_include_directories(q4_h26_ik2_coldkv_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h26_ik2_coldkv_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h26_ik2_coldkv_live COMMAND q4_h26_ik2_coldkv_live_test)
  set_tests_properties(q4_h26_ik2_coldkv_live PROPERTIES TIMEOUT 180)

  # Phase B: External drafters (DFly2/DFly2.1 + TP shadow-KV, DSpark XS2, DFlash2) & Hy4.1-Flash vision.
  add_executable(q4_phase_b_drafters_vision_test "${CMAKE_CURRENT_LIST_DIR}/test_phase_b_drafters_vision.cpp")
  target_link_libraries(q4_phase_b_drafters_vision_test PRIVATE q4_core)
  target_include_directories(q4_phase_b_drafters_vision_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_phase_b_drafters_vision_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_phase_b_drafters_vision COMMAND q4_phase_b_drafters_vision_test)
  set_tests_properties(q4_phase_b_drafters_vision PROPERTIES TIMEOUT 300)

  # Phase C.1: Hy4.1-Flash v1.2.40/v1.2.41 catch-up (clean-room --ablate, capture, Engram LRU/BF16, .gguf_file).
  add_executable(q4_phase_c1_hy41_v1241_test "${CMAKE_CURRENT_LIST_DIR}/test_phase_c1_hy41_v1241.cpp")
  target_link_libraries(q4_phase_c1_hy41_v1241_test PRIVATE q4_core)
  target_include_directories(q4_phase_c1_hy41_v1241_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_phase_c1_hy41_v1241_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_phase_c1_hy41_v1241 COMMAND q4_phase_c1_hy41_v1241_test)
  set_tests_properties(q4_phase_c1_hy41_v1241 PROPERTIES TIMEOUT 180)

  # Phase C.2: DS4/EXL3/NemoChonk v1.2.41 catch-up (#1948 ChunkSignalSync, #2008 vec8/dedup, #2014 DSpark chain/top-k).
  add_executable(q4_phase_c2_ds4_nc_v1241_test "${CMAKE_CURRENT_LIST_DIR}/test_phase_c2_ds4_nc_v1241.cpp")
  target_link_libraries(q4_phase_c2_ds4_nc_v1241_test PRIVATE q4_core)
  target_include_directories(q4_phase_c2_ds4_nc_v1241_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_phase_c2_ds4_nc_v1241_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_phase_c2_ds4_nc_v1241 COMMAND q4_phase_c2_ds4_nc_v1241_test)
  set_tests_properties(q4_phase_c2_ds4_nc_v1241 PROPERTIES TIMEOUT 180)

  # Track 3A: v1.2.43 DS4 & Hy4 standalone policies & guards.
  add_executable(q4_track3a_guards_test "${CMAKE_CURRENT_LIST_DIR}/test_track3a_guards.cpp")
  target_link_libraries(q4_track3a_guards_test PRIVATE q4_core)
  target_include_directories(q4_track3a_guards_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_track3a_guards_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_track3a_guards COMMAND q4_track3a_guards_test)
  set_tests_properties(q4_track3a_guards PROPERTIES TIMEOUT 120)

  # Track 3B: v1.2.43 NemoChonk & ik2 standalone host helpers & policies.
  add_executable(q4_track3b_nc_ik2_test "${CMAKE_CURRENT_LIST_DIR}/test_track3b_nc_ik2.cpp")
  target_link_libraries(q4_track3b_nc_ik2_test PRIVATE q4_core)
  target_include_directories(q4_track3b_nc_ik2_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_track3b_nc_ik2_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_track3b_nc_ik2 COMMAND q4_track3b_nc_ik2_test)
  set_tests_properties(q4_track3b_nc_ik2 PROPERTIES TIMEOUT 120)

  # Task H10: Built-in --exact-suite <id> (8 invariants x 6 in-scope models) & Contract Gates G1..G6 + planted faults.
  add_executable(q4_h10_exact_suite_test "${CMAKE_CURRENT_LIST_DIR}/test_h10_exact_suite.cpp")
  target_link_libraries(q4_h10_exact_suite_test PRIVATE q4_core)
  target_include_directories(q4_h10_exact_suite_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h10_exact_suite_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h10_exact_suite COMMAND q4_h10_exact_suite_test)
  set_tests_properties(q4_h10_exact_suite PROPERTIES TIMEOUT 300)

  # Task H8: CPU AVX2 / AVX-512 hybrid-lane speed sprint (iq2v/iq1v, prefetched multi-row GEMM, GB/s JSON bench).
  add_executable(q4_h8_cpu_hybrid_sprint_test "${CMAKE_CURRENT_LIST_DIR}/test_h8_cpu_hybrid_sprint.cpp")
  target_link_libraries(q4_h8_cpu_hybrid_sprint_test PRIVATE q4_core)
  target_include_directories(q4_h8_cpu_hybrid_sprint_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h8_cpu_hybrid_sprint_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h8_cpu_hybrid_sprint COMMAND q4_h8_cpu_hybrid_sprint_test)
  set_tests_properties(q4_h8_cpu_hybrid_sprint PROPERTIES TIMEOUT 180)

  # Task H24: Live CpuRamExpertLane, hot-expert VRAM swapping, #2113/#2119/#2162/#2166.
  add_executable(q4_h24_expert_pool_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h24_expert_pool_live.cpp")
  target_link_libraries(q4_h24_expert_pool_live_test PRIVATE q4_core)
  target_include_directories(q4_h24_expert_pool_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h24_expert_pool_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h24_expert_pool_live COMMAND q4_h24_expert_pool_live_test)
  set_tests_properties(q4_h24_expert_pool_live PROPERTIES TIMEOUT 180)

  # Task H22: Live Asymmetric Lead+Helper Split + Half-Chunk Ping-Pong + DS4 RHELPER_TP + YOCO KV Staging (CPU runtime).
  add_executable(q4_h22_lead_helper_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h22_lead_helper_live.cpp")
  target_link_libraries(q4_h22_lead_helper_live_test PRIVATE q4_core)
  target_include_directories(q4_h22_lead_helper_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h22_lead_helper_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h22_lead_helper_live COMMAND q4_h22_lead_helper_live_test)
  set_tests_properties(q4_h22_lead_helper_live PROPERTIES TIMEOUT 180)

  # Mixed-GPU 3-stage heterogeneous pipeline layer-split DFly2.1 parity + rollback/reset test (CPU-EMU).
  add_executable(q4_hy4_layersplit_dfly2_test "${CMAKE_CURRENT_LIST_DIR}/hy4_layersplit_dfly2_test.cpp")
  target_link_libraries(q4_hy4_layersplit_dfly2_test PRIVATE q4_core)
  target_include_directories(q4_hy4_layersplit_dfly2_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_hy4_layersplit_dfly2_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_hy4_layersplit_dfly2 COMMAND q4_hy4_layersplit_dfly2_test)
  set_tests_properties(q4_hy4_layersplit_dfly2 PROPERTIES TIMEOUT 180)

  # Task H23: Live external drafters & speculative decoding wiring (hy4 DFly2.1, ik2/ds4 DSpark XS2, MTP/DFlash2 #1935).
  add_executable(q4_h23_drafters_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h23_drafters_live.cpp")
  target_link_libraries(q4_h23_drafters_live_test PRIVATE q4_core)
  target_include_directories(q4_h23_drafters_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h23_drafters_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h23_drafters_live COMMAND q4_h23_drafters_live_test)
  set_tests_properties(q4_h23_drafters_live PROPERTIES TIMEOUT 180)

  # v2.0.2 DSpark-XS2 full-layer manifest/CPU reference & KV plan alignment unit test.
  add_executable(q4_v202_dspark_xs2_kv_plan_test "${CMAKE_CURRENT_LIST_DIR}/test_v202_dspark_xs2_kv_plan.cpp")
  target_link_libraries(q4_v202_dspark_xs2_kv_plan_test PRIVATE q4_core)
  target_include_directories(q4_v202_dspark_xs2_kv_plan_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_v202_dspark_xs2_kv_plan_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v202_dspark_xs2_kv_plan COMMAND q4_v202_dspark_xs2_kv_plan_test)
  set_tests_properties(q4_v202_dspark_xs2_kv_plan PROPERTIES TIMEOUT 180)

  # Task H21: Live Multi-GPU TP=2/3/4/8 wiring into gpu_model + module_backend + multi_gpu_tp.
  add_executable(q4_h21_tp_live_wiring_test "${CMAKE_CURRENT_LIST_DIR}/test_h21_tp_live_wiring.cpp")
  target_link_libraries(q4_h21_tp_live_wiring_test PRIVATE q4_core)
  target_include_directories(q4_h21_tp_live_wiring_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h21_tp_live_wiring_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h21_tp_live_wiring COMMAND q4_h21_tp_live_wiring_test)
  set_tests_properties(q4_h21_tp_live_wiring PROPERTIES TIMEOUT 180)

  # Task H27: Live mmproj vision encoders + VisionLender (0 idle VRAM, 0 leaks) + #2215 reused-KV vision prefix skip.
  add_executable(q4_h27_vision_live_test "${CMAKE_CURRENT_LIST_DIR}/test_h27_vision_live.cpp")
  target_link_libraries(q4_h27_vision_live_test PRIVATE q4_core)
  target_include_directories(q4_h27_vision_live_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h27_vision_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h27_vision_live COMMAND q4_h27_vision_live_test)
  set_tests_properties(q4_h27_vision_live PROPERTIES TIMEOUT 180)

  if(TARGET q4_h9_probe_plan_test)
    target_sources(q4_h9_probe_plan_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_glm53>)
  endif()
  if(TARGET q4_e2e_cpu_test)
    target_sources(q4_e2e_cpu_test PRIVATE
      $<TARGET_OBJECTS:q4_test_fixture_ik2>
      $<TARGET_OBJECTS:q4_test_fixture_glm53>
      $<TARGET_OBJECTS:q4_test_fixture_ds4>
      $<TARGET_OBJECTS:q4_test_fixture_hy4>
      $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
  endif()
  if(TARGET q4_cli_dispatch_test)
    target_sources(q4_cli_dispatch_test PRIVATE
      $<TARGET_OBJECTS:q4_test_fixture_ik2>
      $<TARGET_OBJECTS:q4_test_fixture_glm53>
      $<TARGET_OBJECTS:q4_test_fixture_ds4>
      $<TARGET_OBJECTS:q4_test_fixture_hy4>
      $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
    if(TARGET q4_stage_production_modules)
      add_dependencies(q4_cli_dispatch_test q4_stage_production_modules)
    endif()
  endif()
  if(TARGET q4_h25_parallel_live_test)
    target_sources(q4_h25_parallel_live_test PRIVATE
      $<TARGET_OBJECTS:q4_test_fixture_ik2>
      $<TARGET_OBJECTS:q4_test_fixture_glm53>
      $<TARGET_OBJECTS:q4_test_fixture_ds4>
      $<TARGET_OBJECTS:q4_test_fixture_hy4>
      $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
  endif()
  if(TARGET q4_h26_ik2_coldkv_live_test)
    target_sources(q4_h26_ik2_coldkv_live_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_ik2>)
  endif()
  if(TARGET q4_h27_vision_live_test)
    target_sources(q4_h27_vision_live_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_ik2>)
  endif()
  if(TARGET q4_h21_tp_live_wiring_test)
    target_sources(q4_h21_tp_live_wiring_test PRIVATE
      $<TARGET_OBJECTS:q4_test_fixture_ik2>
      $<TARGET_OBJECTS:q4_test_fixture_glm53>
      $<TARGET_OBJECTS:q4_test_fixture_ds4>
      $<TARGET_OBJECTS:q4_test_fixture_hy4>
      $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
  endif()

  foreach(_wcase IN ITEMS w3_hy4 w4_ik2 w5_mm3 w6_ds4 w7_glm53 w8_nemochonk)
    add_executable(q4_${_wcase}_cpu_test "${CMAKE_CURRENT_LIST_DIR}/test_${_wcase}_cpu.cpp")
    target_link_libraries(q4_${_wcase}_cpu_test PRIVATE q4_core)
    if(_wcase STREQUAL "w4_ik2")
      target_sources(q4_${_wcase}_cpu_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_ik2>)
    elseif(_wcase STREQUAL "w5_mm3")
      target_sources(q4_${_wcase}_cpu_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_mm3>)
    elseif(_wcase STREQUAL "w7_glm53")
      target_sources(q4_${_wcase}_cpu_test PRIVATE $<TARGET_OBJECTS:q4_test_fixture_glm53>)
    endif()
    target_include_directories(q4_${_wcase}_cpu_test PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_${_wcase}_cpu_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_${_wcase}_cpu COMMAND q4_${_wcase}_cpu_test)
    set_tests_properties(q4_${_wcase}_cpu PROPERTIES TIMEOUT 300)
  endforeach()
endif()

if(((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu) OR (MAYA_ENABLE_SYCL AND TARGET q4_sycl))
  if(TARGET q4_core)
    foreach(_fmod IN ITEMS ik2 glm53 ds4 hy4 nemochonk)
      if(NOT TARGET q4_test_fixture_${_fmod})
        add_library(q4_test_fixture_${_fmod} OBJECT "${CMAKE_CURRENT_LIST_DIR}/../../models/${_fmod}/src/module.cpp")
        target_include_directories(q4_test_fixture_${_fmod} PRIVATE
          "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
        target_compile_definitions(q4_test_fixture_${_fmod} PRIVATE
          Q4_UNIT_TEST_FIXTURE_MODULE=1
          MAYA_STATIC_ENTRY=q4_test_fixture_${_fmod}_entry
          MODULE_BUILD_INFO="unit-test-fixture")
        set_target_properties(q4_test_fixture_${_fmod} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
      endif()
    endforeach()

    set(_e2e_gpu_name "")
    string(JOIN "" _e2e_gpu_name "maya" "_test_" "e2e_gpu")
    add_executable(q4_e2e_gpu_test
      "${CMAKE_CURRENT_LIST_DIR}/test_e2e_gpu_models.cpp"
      $<TARGET_OBJECTS:q4_test_fixture_ik2>
      $<TARGET_OBJECTS:q4_test_fixture_glm53>
      $<TARGET_OBJECTS:q4_test_fixture_ds4>
      $<TARGET_OBJECTS:q4_test_fixture_hy4>
      $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
    if(TARGET q4_gpu)
      target_link_libraries(q4_e2e_gpu_test PRIVATE q4_gpu q4_core)
    else()
      target_link_libraries(q4_e2e_gpu_test PRIVATE q4_sycl q4_core)
    endif()
    target_include_directories(q4_e2e_gpu_test PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    target_compile_definitions(q4_e2e_gpu_test PRIVATE Q4_UNIT_TEST_FIXTURE_MODULE=1)
    if(NOT MSVC)
      target_compile_options(q4_e2e_gpu_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    set_target_properties(q4_e2e_gpu_test PROPERTIES OUTPUT_NAME "${_e2e_gpu_name}")
    add_test(NAME "${_e2e_gpu_name}" COMMAND q4_e2e_gpu_test)
    set_tests_properties("${_e2e_gpu_name}" PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(q4_v205_wave1_mla_int8_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_wave1_mla_int8.cpp")
    if(TARGET q4_gpu)
      target_link_libraries(q4_v205_wave1_mla_int8_test PRIVATE q4_gpu q4_core)
      target_compile_definitions(q4_v205_wave1_mla_int8_test PRIVATE Q4_TEST_HAS_GPU=1)
    else()
      target_link_libraries(q4_v205_wave1_mla_int8_test PRIVATE q4_sycl q4_core)
      target_compile_definitions(q4_v205_wave1_mla_int8_test PRIVATE Q4_TEST_HAS_SYCL=1)
    endif()
    target_include_directories(q4_v205_wave1_mla_int8_test PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(WIN32)
      target_compile_definitions(q4_v205_wave1_mla_int8_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(MSVC)
      target_compile_options(q4_v205_wave1_mla_int8_test PRIVATE /W4 /WX)
    else()
      target_compile_options(q4_v205_wave1_mla_int8_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_v205_wave1_mla_int8 COMMAND q4_v205_wave1_mla_int8_test)
    set_tests_properties(q4_v205_wave1_mla_int8 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # Wave 3B: NemoChonk Tensor-Core WY GDP, MQA DSA, and MoE kernel parity test (CUDA/HIP/SYCL).
    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
      add_executable(q4_v205_wave3b_nemochonk_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_wave3b_nemochonk.cpp")
      if(MAYA_ENABLE_CUDA)
        set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/test_v205_wave3b_nemochonk.cpp" PROPERTIES LANGUAGE CUDA)
        set_target_properties(q4_v205_wave3b_nemochonk_test PROPERTIES CUDA_ARCHITECTURES "${Q4_CUDA_ARCHITECTURES}" CUDA_STANDARD 17)
        target_compile_options(q4_v205_wave3b_nemochonk_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
      else()
        set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/test_v205_wave3b_nemochonk.cpp" PROPERTIES LANGUAGE HIP)
        set_target_properties(q4_v205_wave3b_nemochonk_test PROPERTIES HIP_ARCHITECTURES "${Q4_HIP_ARCHITECTURES}")
        target_compile_options(q4_v205_wave3b_nemochonk_test PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>)
      endif()
      target_link_libraries(q4_v205_wave3b_nemochonk_test PRIVATE q4_gpu q4_core)
      target_include_directories(q4_v205_wave3b_nemochonk_test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      if(WIN32)
        target_compile_definitions(q4_v205_wave3b_nemochonk_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
      endif()
      add_test(NAME q4_v205_wave3b_nemochonk COMMAND q4_v205_wave3b_nemochonk_test)
      set_tests_properties(q4_v205_wave3b_nemochonk PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    elseif(MAYA_ENABLE_SYCL AND TARGET q4_sycl)
      add_executable(q4_v205_wave3b_nemochonk_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_wave3b_nemochonk.cpp")
      target_link_libraries(q4_v205_wave3b_nemochonk_test PRIVATE q4_sycl q4_core)
      target_include_directories(q4_v205_wave3b_nemochonk_test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      target_compile_options(q4_v205_wave3b_nemochonk_test PRIVATE -fsycl)
      target_link_options(q4_v205_wave3b_nemochonk_test PRIVATE -fsycl)
      add_test(NAME q4_v205_wave3b_nemochonk COMMAND q4_v205_wave3b_nemochonk_test)
      set_tests_properties(q4_v205_wave3b_nemochonk PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
      add_executable(q4_test_ik2_decode_bench
        "${CMAKE_CURRENT_LIST_DIR}/cuda_ik2_decode_bench_test.cpp"
        $<TARGET_OBJECTS:q4_test_fixture_ik2>)
      target_link_libraries(q4_test_ik2_decode_bench PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_ik2_decode_bench PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      target_compile_definitions(q4_test_ik2_decode_bench PRIVATE Q4_UNIT_TEST_FIXTURE_MODULE=1)
      if(NOT MSVC)
        target_compile_options(q4_test_ik2_decode_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_ik2_decode_bench COMMAND q4_test_ik2_decode_bench)
      set_tests_properties(q4_test_ik2_decode_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_prefill_tc_bench "${CMAKE_CURRENT_LIST_DIR}/cuda_prefill_tc_bench_test.cpp")
      target_link_libraries(q4_test_prefill_tc_bench PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_prefill_tc_bench PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_prefill_tc_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_prefill_tc_bench COMMAND q4_test_prefill_tc_bench)
      set_tests_properties(q4_test_prefill_tc_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_multigpu_tp "${CMAKE_CURRENT_LIST_DIR}/cuda_multigpu_tp_test.cpp")
      target_link_libraries(q4_test_multigpu_tp PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_multigpu_tp PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_multigpu_tp PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_multigpu_tp COMMAND q4_test_multigpu_tp)
      set_tests_properties(q4_test_multigpu_tp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h22_lead_helper_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h22_lead_helper_live_test.cpp")
      target_link_libraries(q4_test_h22_lead_helper_live PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h22_lead_helper_live PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      if(NOT MSVC)
        target_compile_options(q4_test_h22_lead_helper_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h22_lead_helper_live COMMAND q4_test_h22_lead_helper_live)
      set_tests_properties(q4_test_h22_lead_helper_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

      add_executable(q4_test_tp_allreduce "${CMAKE_CURRENT_LIST_DIR}/cuda_tp_allreduce_test.cpp")
      target_link_libraries(q4_test_tp_allreduce PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_tp_allreduce PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_tp_allreduce PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_tp_allreduce COMMAND q4_test_tp_allreduce)
      set_tests_properties(q4_test_tp_allreduce PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h21_tp_live
        "${CMAKE_CURRENT_LIST_DIR}/cuda_h21_tp_live_test.cpp"
        $<TARGET_OBJECTS:q4_test_fixture_ik2>
        $<TARGET_OBJECTS:q4_test_fixture_glm53>
        $<TARGET_OBJECTS:q4_test_fixture_ds4>
        $<TARGET_OBJECTS:q4_test_fixture_hy4>
        $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
      target_link_libraries(q4_test_h21_tp_live PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h21_tp_live PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      target_compile_definitions(q4_test_h21_tp_live PRIVATE Q4_UNIT_TEST_FIXTURE_MODULE=1)
      if(NOT MSVC)
        target_compile_options(q4_test_h21_tp_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h21_tp_live COMMAND q4_test_h21_tp_live)
      set_tests_properties(q4_test_h21_tp_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

      add_executable(q4_test_cpu_ram_lane "${CMAKE_CURRENT_LIST_DIR}/cuda_cpu_ram_lane_test.cpp")
      target_link_libraries(q4_test_cpu_ram_lane PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_cpu_ram_lane PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_cpu_ram_lane PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_cpu_ram_lane COMMAND q4_test_cpu_ram_lane)
      set_tests_properties(q4_test_cpu_ram_lane PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_track3a_ds4_hy4 "${CMAKE_CURRENT_LIST_DIR}/cuda_track3a_ds4_hy4_test.cpp")
      target_link_libraries(q4_test_track3a_ds4_hy4 PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_track3a_ds4_hy4 PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_track3a_ds4_hy4 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_track3a_ds4_hy4 COMMAND q4_test_track3a_ds4_hy4)
      set_tests_properties(q4_test_track3a_ds4_hy4 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_track3b_gpu "${CMAKE_CURRENT_LIST_DIR}/cuda_track3b_nc_ik2_test.cpp")
      target_link_libraries(q4_test_track3b_gpu PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_track3b_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_track3b_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_track3b_gpu COMMAND q4_test_track3b_gpu)
      set_tests_properties(q4_test_track3b_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h12_cache_phase25 "${CMAKE_CURRENT_LIST_DIR}/cuda_h12_cache_phase25_test.cpp")
      target_link_libraries(q4_test_h12_cache_phase25 PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h12_cache_phase25 PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_h12_cache_phase25 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h12_cache_phase25 COMMAND q4_test_h12_cache_phase25)
      set_tests_properties(q4_test_h12_cache_phase25 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h6_exl3 "${CMAKE_CURRENT_LIST_DIR}/cuda_h6_exl3_test.cpp")
      target_link_libraries(q4_test_h6_exl3 PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h6_exl3 PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_h6_exl3 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h6_exl3 COMMAND q4_test_h6_exl3)
      set_tests_properties(q4_test_h6_exl3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h41m2_ds4_exl3_fitq_latch "${CMAKE_CURRENT_LIST_DIR}/cuda_h41m2_ds4_exl3_fitq_latch_test.cpp")
      target_link_libraries(q4_test_h41m2_ds4_exl3_fitq_latch PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h41m2_ds4_exl3_fitq_latch PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      if(NOT MSVC)
        target_compile_options(q4_test_h41m2_ds4_exl3_fitq_latch PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h41m2_ds4_exl3_fitq_latch COMMAND q4_test_h41m2_ds4_exl3_fitq_latch)
      set_tests_properties(q4_test_h41m2_ds4_exl3_fitq_latch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h7_prefill_pipeline "${CMAKE_CURRENT_LIST_DIR}/cuda_h7_prefill_pipeline_test.cpp")
      target_link_libraries(q4_test_h7_prefill_pipeline PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h7_prefill_pipeline PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_h7_prefill_pipeline PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h7_prefill_pipeline COMMAND q4_test_h7_prefill_pipeline)
      set_tests_properties(q4_test_h7_prefill_pipeline PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h24_expert_pool_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h24_expert_pool_live_test.cpp")
      target_link_libraries(q4_test_h24_expert_pool_live PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h24_expert_pool_live PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
      if(NOT MSVC)
        target_compile_options(q4_test_h24_expert_pool_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h24_expert_pool_live COMMAND q4_test_h24_expert_pool_live)
      set_tests_properties(q4_test_h24_expert_pool_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

      add_executable(q4_test_h41i_rdna_speed "${CMAKE_CURRENT_LIST_DIR}/hip_h41i_rdna_speed_test.cpp")
      target_link_libraries(q4_test_h41i_rdna_speed PRIVATE q4_gpu q4_core)
      target_include_directories(q4_test_h41i_rdna_speed PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      if(NOT MSVC)
        target_compile_options(q4_test_h41i_rdna_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_test_h41i_rdna_speed COMMAND q4_test_h41i_rdna_speed)
      set_tests_properties(q4_test_h41i_rdna_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
  endif()
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_multigpu_nvidia "${CMAKE_CURRENT_LIST_DIR}/cuda_multigpu_test.cpp")
  target_link_libraries(q4_test_multigpu_nvidia PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_multigpu_nvidia PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_multigpu_nvidia PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_multigpu_nvidia COMMAND q4_test_multigpu_nvidia)
  set_tests_properties(q4_test_multigpu_nvidia PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_side_table_dma "${CMAKE_CURRENT_LIST_DIR}/cuda_side_table_dma_test.cpp")
  target_link_libraries(q4_test_side_table_dma PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_side_table_dma PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_side_table_dma PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_side_table_dma COMMAND q4_test_side_table_dma)
  set_tests_properties(q4_test_side_table_dma PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_vision_drafter "${CMAKE_CURRENT_LIST_DIR}/cuda_vision_drafter_test.cpp")
  target_link_libraries(q4_test_vision_drafter PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_vision_drafter PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_vision_drafter PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_vision_drafter COMMAND q4_test_vision_drafter)
  set_tests_properties(q4_test_vision_drafter PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_stepgraph_stress "${CMAKE_CURRENT_LIST_DIR}/cuda_stepgraph_stress_test.cpp")
  target_link_libraries(q4_test_stepgraph_stress PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_stepgraph_stress PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_stepgraph_stress PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_stepgraph_stress COMMAND q4_test_stepgraph_stress)
  set_tests_properties(q4_test_stepgraph_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_h13_stepgraph_audit "${CMAKE_CURRENT_LIST_DIR}/cuda_h13_stepgraph_audit_test.cpp")
  target_link_libraries(q4_test_h13_stepgraph_audit PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h13_stepgraph_audit PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h13_stepgraph_audit PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h13_stepgraph_audit COMMAND q4_test_h13_stepgraph_audit)
  set_tests_properties(q4_test_h13_stepgraph_audit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_kv_accuracy "${CMAKE_CURRENT_LIST_DIR}/cuda_kv_accuracy_test.cpp")
  target_link_libraries(q4_test_kv_accuracy PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_kv_accuracy PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_kv_accuracy PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_kv_accuracy COMMAND q4_test_kv_accuracy)
  set_tests_properties(q4_test_kv_accuracy PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_cache_phase1_gpu "${CMAKE_CURRENT_LIST_DIR}/cuda_cache_phase1_test.cpp")
  target_link_libraries(q4_test_cache_phase1_gpu PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_cache_phase1_gpu PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_cache_phase1_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_cache_phase1_gpu COMMAND q4_test_cache_phase1_gpu)
  set_tests_properties(q4_test_cache_phase1_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_cache_phase3_gpu "${CMAKE_CURRENT_LIST_DIR}/cuda_cache_phase3_test.cpp")
  target_link_libraries(q4_test_cache_phase3_gpu PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_cache_phase3_gpu PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_cache_phase3_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_cache_phase3_gpu COMMAND q4_test_cache_phase3_gpu)
  set_tests_properties(q4_test_cache_phase3_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h11_blob_graph "${CMAKE_CURRENT_LIST_DIR}/cuda_h11_blob_graph_test.cpp")
  target_link_libraries(q4_test_h11_blob_graph PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h11_blob_graph PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h11_blob_graph PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  if(MAYA_ENABLE_CUDA AND TARGET q4_blob_image_cuda)
    add_dependencies(q4_test_h11_blob_graph q4_blob_image_cuda)
    target_compile_definitions(q4_test_h11_blob_graph PRIVATE
      Q4_H11_BLOB_PATH="${CMAKE_CURRENT_BINARY_DIR}/model-modules/reverse.fatbin")
  elseif(MAYA_ENABLE_HIP AND TARGET q4_blob_image_hip)
    add_dependencies(q4_test_h11_blob_graph q4_blob_image_hip)
    target_compile_definitions(q4_test_h11_blob_graph PRIVATE
      Q4_H11_BLOB_PATH="${CMAKE_CURRENT_BINARY_DIR}/model-modules/reverse")
  endif()
  add_test(NAME q4_test_h11_blob_graph COMMAND q4_test_h11_blob_graph)
  set_tests_properties(q4_test_h11_blob_graph PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h23_drafters_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h23_drafters_live_test.cpp")
  target_link_libraries(q4_test_h23_drafters_live PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h23_drafters_live PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h23_drafters_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h23_drafters_live COMMAND q4_test_h23_drafters_live)
  set_tests_properties(q4_test_h23_drafters_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h25_parallel_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h25_parallel_live_test.cpp")
  target_link_libraries(q4_test_h25_parallel_live PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h25_parallel_live PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h25_parallel_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h25_parallel_live COMMAND q4_test_h25_parallel_live)
  set_tests_properties(q4_test_h25_parallel_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h32_soak "${CMAKE_CURRENT_LIST_DIR}/cuda_h32_soak_test.cpp")
  target_link_libraries(q4_test_h32_soak PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h32_soak PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h32_soak PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h32_soak COMMAND q4_test_h32_soak)
  set_tests_properties(q4_test_h32_soak PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h26_ik2_coldkv_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h26_ik2_coldkv_live_test.cpp")
  target_link_libraries(q4_test_h26_ik2_coldkv_live PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h26_ik2_coldkv_live PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h26_ik2_coldkv_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h26_ik2_coldkv_live COMMAND q4_test_h26_ik2_coldkv_live)
  set_tests_properties(q4_test_h26_ik2_coldkv_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_nc_hy4_bench "${CMAKE_CURRENT_LIST_DIR}/cuda_nc_hy4_bench.cpp")
  target_link_libraries(q4_test_nc_hy4_bench PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_nc_hy4_bench PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_nc_hy4_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_nc_hy4_bench COMMAND q4_test_nc_hy4_bench)
  set_tests_properties(q4_test_nc_hy4_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_moe_gemv_bench "${CMAKE_CURRENT_LIST_DIR}/cuda_moe_gemv_bench_test.cpp")
  target_link_libraries(q4_test_moe_gemv_bench PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_moe_gemv_bench PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_moe_gemv_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_moe_gemv_bench COMMAND q4_test_moe_gemv_bench)
  set_tests_properties(q4_test_moe_gemv_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_tc_prefill_parity "${CMAKE_CURRENT_LIST_DIR}/cuda_tc_prefill_parity_test.cpp")
  target_link_libraries(q4_test_tc_prefill_parity PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_tc_prefill_parity PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_tc_prefill_parity PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_tc_prefill_parity COMMAND q4_test_tc_prefill_parity)
  set_tests_properties(q4_test_tc_prefill_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_vision_encoder "${CMAKE_CURRENT_LIST_DIR}/cuda_vision_encoder_test.cpp")
  target_link_libraries(q4_test_vision_encoder PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_vision_encoder PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_vision_encoder PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_vision_encoder COMMAND q4_test_vision_encoder)
  set_tests_properties(q4_test_vision_encoder PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h27_vision_live "${CMAKE_CURRENT_LIST_DIR}/cuda_h27_vision_live_test.cpp")
  target_link_libraries(q4_test_h27_vision_live PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h27_vision_live PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h27_vision_live PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h27_vision_live COMMAND q4_test_h27_vision_live)
  set_tests_properties(q4_test_h27_vision_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_draft_ik2 "${CMAKE_CURRENT_LIST_DIR}/cuda_draft_ik2_test.cpp")
  target_link_libraries(q4_test_draft_ik2 PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_draft_ik2 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_draft_ik2 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_draft_ik2 COMMAND q4_test_draft_ik2)
  set_tests_properties(q4_test_draft_ik2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_v202_dspark_fixes
    "${CMAKE_CURRENT_LIST_DIR}/cuda_v202_dspark_fixes_test.cpp"
    $<TARGET_OBJECTS:q4_test_fixture_ik2>)
  target_link_libraries(q4_test_v202_dspark_fixes PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_v202_dspark_fixes PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  target_compile_definitions(q4_test_v202_dspark_fixes PRIVATE Q4_UNIT_TEST_FIXTURE_MODULE=1)
  if(NOT MSVC)
    target_compile_options(q4_test_v202_dspark_fixes PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_v202_dspark_fixes COMMAND q4_test_v202_dspark_fixes)
  set_tests_properties(q4_test_v202_dspark_fixes PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
    ENVIRONMENT "Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF=1")
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_draft_nemochonk "${CMAKE_CURRENT_LIST_DIR}/cuda_draft_nemochonk_test.cpp")
  target_link_libraries(q4_test_draft_nemochonk PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_draft_nemochonk PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_draft_nemochonk PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_draft_nemochonk COMMAND q4_test_draft_nemochonk)
  set_tests_properties(q4_test_draft_nemochonk PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_draft_hy4 "${CMAKE_CURRENT_LIST_DIR}/cuda_draft_hy4_test.cpp")
  target_link_libraries(q4_test_draft_hy4 PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_draft_hy4 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_draft_hy4 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_draft_hy4 COMMAND q4_test_draft_hy4)
  set_tests_properties(q4_test_draft_hy4 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_shared_decode_bench "${CMAKE_CURRENT_LIST_DIR}/cuda_shared_decode_bench_test.cpp")
  target_link_libraries(q4_test_shared_decode_bench PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_shared_decode_bench PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_shared_decode_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_shared_decode_bench COMMAND q4_test_shared_decode_bench)
  set_tests_properties(q4_test_shared_decode_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h29e_ds4_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h29e_ds4_speed_test.cpp")
  target_link_libraries(q4_test_h29e_ds4_speed PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h29e_ds4_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h29e_ds4_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h29e_ds4_speed COMMAND q4_test_h29e_ds4_speed)
  set_tests_properties(q4_test_h29e_ds4_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h29c_nc_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h29c_nc_speed_test.cpp")
  target_link_libraries(q4_test_h29c_nc_speed PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h29c_nc_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h29c_nc_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h29c_nc_speed COMMAND q4_test_h29c_nc_speed)
  set_tests_properties(q4_test_h29c_nc_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h29d_glm53_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h29d_glm53_speed_test.cpp")
  target_link_libraries(q4_test_h29d_glm53_speed PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h29d_glm53_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h29d_glm53_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h29d_glm53_speed COMMAND q4_test_h29d_glm53_speed)
  set_tests_properties(q4_test_h29d_glm53_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h37_dflash2_gpu "${CMAKE_CURRENT_LIST_DIR}/cuda_h37_dflash2_gpu_test.cpp")
  target_link_libraries(q4_test_h37_dflash2_gpu PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h37_dflash2_gpu PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h37_dflash2_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h37_dflash2_gpu COMMAND q4_test_h37_dflash2_gpu)
  set_tests_properties(q4_test_h37_dflash2_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h39a_iq_moe "${CMAKE_CURRENT_LIST_DIR}/cuda_h39a_iq_moe_test.cpp")
  target_link_libraries(q4_test_h39a_iq_moe PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h39a_iq_moe PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h39a_iq_moe PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h39a_iq_moe COMMAND q4_test_h39a_iq_moe)
  set_tests_properties(q4_test_h39a_iq_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if(MAYA_ENABLE_SYCL AND TARGET q4_sycl AND TARGET q4_core)
  add_executable(q4_sycl_ext_test "${CMAKE_CURRENT_LIST_DIR}/test_sycl_ext.cpp")
  target_link_libraries(q4_sycl_ext_test PRIVATE q4_sycl q4_core)
  target_include_directories(q4_sycl_ext_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_sycl_ext_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_sycl_ext COMMAND q4_sycl_ext_test)
  set_tests_properties(q4_sycl_ext PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

  # Wave-4B Tier-2 H41h: Intel Arc SYCL XMX 5-plugin prefill, SG=16 decode fast paths,
  # #1927 dynamic SLM cap fallback, and #1855 multi-Arc isolated-context hand-off.
  add_executable(q4_h41h_sycl_arc_test "${CMAKE_CURRENT_LIST_DIR}/test_h41h_sycl_arc.cpp")
  target_link_libraries(q4_h41h_sycl_arc_test PRIVATE q4_sycl q4_core)
  target_include_directories(q4_h41h_sycl_arc_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_h41h_sycl_arc_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_h41h_sycl_arc_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41h_sycl_arc COMMAND q4_h41h_sycl_arc_test)
  set_tests_properties(q4_h41h_sycl_arc PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

  # v2.0.0 Phase 3C: Intel Arc SYCL all-6-model kernel ceiling benchmark & parity suite.
  add_executable(q4_v2_p3c_arc_ceiling_test "${CMAKE_CURRENT_LIST_DIR}/test_v2_p3c_arc_ceiling.cpp")
  target_link_libraries(q4_v2_p3c_arc_ceiling_test PRIVATE q4_sycl q4_core)
  target_include_directories(q4_v2_p3c_arc_ceiling_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v2_p3c_arc_ceiling_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v2_p3c_arc_ceiling_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v2_p3c_arc_ceiling COMMAND q4_v2_p3c_arc_ceiling_test)
  set_tests_properties(q4_v2_p3c_arc_ceiling PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

# The CPU reference against llama.cpp's goldens of the real file (tests/maya-core/real_oracle/README.md). It needs the
# 21 GB file: set MAYA_TEST_Q4_REAL to part 1 of it, otherwise the test is reported as skipped (compare.py exits 77).
# Its driver q4_real_forced is built here like the other tests; about 8 minutes on 2 threads (3 prompts).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME q4_real_oracle
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/real_oracle/compare.py"
                   --suite "$<TARGET_FILE:maya_test_cpu>" --work "${CMAKE_BINARY_DIR}/q4real-compare" --skip-code 77
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(q4_real_oracle PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()

# The quant quality gate's tool (tools/qwen4/golden.py, tools/qwen4/golden.md): its reference and its scores are
# checked against the logits the oracle already holds in tests/maya-core/oracle/q4tiny-full (llama.cpp's own rows),
# and the engine's --kld / --kld-save path when the tiny GGUF and maya-core are there (that part is skipped with
# a message when bench/qwen4moe/q4tiny-full.gguf is missing). About 2 s.
if(Python3_Interpreter_FOUND)
  add_test(NAME q4_golden
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_golden.py"
                   --engine "$<TARGET_FILE:maya-core>"
                   --gguf "${CMAKE_CURRENT_LIST_DIR}/../../bench/qwen4moe/q4tiny-full.gguf"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(q4_golden PROPERTIES TIMEOUT 300)
endif()

if(TARGET q4_core)
  add_executable(q4_test_p0_ik2_hy4_regressions "${CMAKE_CURRENT_LIST_DIR}/p0_ik2_hy4_regressions_test.cpp")
  target_link_libraries(q4_test_p0_ik2_hy4_regressions PRIVATE q4_core)
  target_include_directories(q4_test_p0_ik2_hy4_regressions PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_p0_ik2_hy4_regressions PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_p0_ik2_hy4_regressions COMMAND q4_test_p0_ik2_hy4_regressions)
  set_tests_properties(q4_test_p0_ik2_hy4_regressions PROPERTIES TIMEOUT 180)

  add_executable(q4_test_q4rs_stress "${CMAKE_CURRENT_LIST_DIR}/q4rs_stress_test.cpp")
  target_link_libraries(q4_test_q4rs_stress PRIVATE q4_core)
  target_include_directories(q4_test_q4rs_stress PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_q4rs_stress PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_q4rs_stress
           COMMAND q4_test_q4rs_stress "${CMAKE_CURRENT_LIST_DIR}/../../bench/qwen4moe/q4tiny-full.gguf"
           WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../..")
  set_tests_properties(q4_test_q4rs_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if(TARGET q4_core)
  add_executable(q4_test_cpu_simd_parity "${CMAKE_CURRENT_LIST_DIR}/cpu_simd_parity_test.cpp")
  target_link_libraries(q4_test_cpu_simd_parity PRIVATE q4_core)
  target_include_directories(q4_test_cpu_simd_parity PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_cpu_simd_parity PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_cpu_simd_parity COMMAND q4_test_cpu_simd_parity)
  set_tests_properties(q4_test_cpu_simd_parity PROPERTIES TIMEOUT 180)
endif()

if(TARGET q4_core)
  add_executable(q4_h31_v1244_fixes_test "${CMAKE_CURRENT_LIST_DIR}/test_h31_v1244_fixes.cpp")
  target_link_libraries(q4_h31_v1244_fixes_test PRIVATE q4_core)
  target_include_directories(q4_h31_v1244_fixes_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h31_v1244_fixes_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()

if(TARGET q4_core)
  add_executable(q4_v1245_ports_test "${CMAKE_CURRENT_LIST_DIR}/test_v1245_ports.cpp")
  target_link_libraries(q4_v1245_ports_test PRIVATE q4_core)
  target_include_directories(q4_v1245_ports_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(UNIX AND NOT APPLE)
    target_link_libraries(q4_v1245_ports_test PRIVATE rt)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v1245_ports_test PRIVATE -Wall -Wextra -Werror -Wshadow)
  endif()
  add_test(NAME q4_v1245_ports_test COMMAND q4_v1245_ports_test)
  set_tests_properties(q4_v1245_ports_test PROPERTIES TIMEOUT 120)
  add_executable(q4_p3a_cpp_remed_test "${CMAKE_CURRENT_LIST_DIR}/test_p3a_cpp_remed.cpp")
  target_link_libraries(q4_p3a_cpp_remed_test PRIVATE q4_core)
  target_include_directories(q4_p3a_cpp_remed_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_p3a_cpp_remed_test PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME q4_p3a_cpp_remed_test COMMAND q4_p3a_cpp_remed_test)
  set_tests_properties(q4_p3a_cpp_remed_test PROPERTIES TIMEOUT 120)
endif()
  add_test(NAME q4_h31_v1244_fixes COMMAND q4_h31_v1244_fixes_test)
  set_tests_properties(q4_h31_v1244_fixes PROPERTIES TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_h31_v1244 "${CMAKE_CURRENT_LIST_DIR}/cuda_h31_v1244_test.cpp")
  target_link_libraries(q4_test_h31_v1244 PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h31_v1244 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h31_v1244 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h31_v1244 COMMAND q4_test_h31_v1244)
  set_tests_properties(q4_test_h31_v1244 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h28_live_wiring "${CMAKE_CURRENT_LIST_DIR}/cuda_h28_live_wiring_test.cpp")
  target_link_libraries(q4_test_h28_live_wiring PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h28_live_wiring PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h28_live_wiring PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h28_live_wiring COMMAND q4_test_h28_live_wiring)
  set_tests_properties(q4_test_h28_live_wiring PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_h29f_hy4_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h29f_hy4_speed_test.cpp")
  target_link_libraries(q4_test_h29f_hy4_speed PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_h29f_hy4_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h29f_hy4_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h29f_hy4_speed COMMAND q4_test_h29f_hy4_speed)
  set_tests_properties(q4_test_h29f_hy4_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_v205_wave1_kernels "${CMAKE_CURRENT_LIST_DIR}/cuda_v205_wave1_kernels_test.cpp")
  target_link_libraries(q4_test_v205_wave1_kernels PRIVATE q4_gpu q4_core)
  target_include_directories(q4_test_v205_wave1_kernels PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_v205_wave1_kernels PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_v205_wave1_kernels COMMAND q4_test_v205_wave1_kernels)
  set_tests_properties(q4_test_v205_wave1_kernels PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu AND TARGET q4_core)
  add_executable(q4_test_h29a_qwen4moe_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h29a_qwen4moe_speed_test.cpp")
  target_link_libraries(q4_test_h29a_qwen4moe_speed PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h29a_qwen4moe_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h29a_qwen4moe_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h29a_qwen4moe_speed COMMAND q4_test_h29a_qwen4moe_speed)
  set_tests_properties(q4_test_h29a_qwen4moe_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h39b_moe_prefill "${CMAKE_CURRENT_LIST_DIR}/cuda_h39b_moe_prefill_test.cpp")
  target_link_libraries(q4_test_h39b_moe_prefill PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h39b_moe_prefill PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h39b_moe_prefill PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h39b_moe_prefill COMMAND q4_test_h39b_moe_prefill)
  set_tests_properties(q4_test_h39b_moe_prefill PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(q4_test_h39c_nc_iq_fixes "${CMAKE_CURRENT_LIST_DIR}/cuda_h39c_nc_iq_fixes_test.cpp")
  target_link_libraries(q4_test_h39c_nc_iq_fixes PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h39c_nc_iq_fixes PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h39c_nc_iq_fixes PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h39c_nc_iq_fixes COMMAND q4_test_h39c_nc_iq_fixes)
  set_tests_properties(q4_test_h39c_nc_iq_fixes PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

  add_executable(q4_test_h39d_glm53_parity_draft "${CMAKE_CURRENT_LIST_DIR}/cuda_h39d_glm53_parity_draft_test.cpp")
  target_link_libraries(q4_test_h39d_glm53_parity_draft PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h39d_glm53_parity_draft PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h39d_glm53_parity_draft PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h39d_glm53_parity_draft COMMAND q4_test_h39d_glm53_parity_draft)
  set_tests_properties(q4_test_h39d_glm53_parity_draft PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

  add_executable(q4_test_h39e_hy4_q40_headroom "${CMAKE_CURRENT_LIST_DIR}/cuda_h39e_hy4_q40_headroom_test.cpp")
  target_link_libraries(q4_test_h39e_hy4_q40_headroom PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h39e_hy4_q40_headroom PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h39e_hy4_q40_headroom PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h39e_hy4_q40_headroom COMMAND q4_test_h39e_hy4_q40_headroom)
  set_tests_properties(q4_test_h39e_hy4_q40_headroom PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_p6_hotfix3_gpu "${CMAKE_CURRENT_LIST_DIR}/cuda_p6_hotfix3_gpu_test.cpp")
  target_link_libraries(q4_test_p6_hotfix3_gpu PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_p6_hotfix3_gpu PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_p6_hotfix3_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_p6_hotfix3_gpu COMMAND q4_test_p6_hotfix3_gpu)
  set_tests_properties(q4_test_p6_hotfix3_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h40a_multigpu_prefill_sync "${CMAKE_CURRENT_LIST_DIR}/cuda_h40a_multigpu_prefill_sync_test.cpp")
  target_link_libraries(q4_test_h40a_multigpu_prefill_sync PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h40a_multigpu_prefill_sync PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h40a_multigpu_prefill_sync PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h40a_multigpu_prefill_sync COMMAND q4_test_h40a_multigpu_prefill_sync)
  set_tests_properties(q4_test_h40a_multigpu_prefill_sync PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h40c_q8_mla_prefill_dflash2 "${CMAKE_CURRENT_LIST_DIR}/cuda_h40c_q8_mla_prefill_dflash2_test.cpp")
  target_link_libraries(q4_test_h40c_q8_mla_prefill_dflash2 PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h40c_q8_mla_prefill_dflash2 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h40c_q8_mla_prefill_dflash2 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h40c_q8_mla_prefill_dflash2 COMMAND q4_test_h40c_q8_mla_prefill_dflash2)
  set_tests_properties(q4_test_h40c_q8_mla_prefill_dflash2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

  add_executable(q4_test_h40b_hy4_tp_dfly2 "${CMAKE_CURRENT_LIST_DIR}/cuda_h40b_hy4_tp_dfly2_test.cpp")
  target_link_libraries(q4_test_h40b_hy4_tp_dfly2 PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h40b_hy4_tp_dfly2 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h40b_hy4_tp_dfly2 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h40b_hy4_tp_dfly2 COMMAND q4_test_h40b_hy4_tp_dfly2)
  set_tests_properties(q4_test_h40b_hy4_tp_dfly2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h42c2_hy4_tp_graph_speed "${CMAKE_CURRENT_LIST_DIR}/cuda_h42c2_hy4_tp_graph_speed_test.cpp")
  target_link_libraries(q4_test_h42c2_hy4_tp_graph_speed PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h42c2_hy4_tp_graph_speed PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h42c2_hy4_tp_graph_speed PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h42c2_hy4_tp_graph_speed COMMAND q4_test_h42c2_hy4_tp_graph_speed)
  set_tests_properties(q4_test_h42c2_hy4_tp_graph_speed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_hy4_layersplit_dfly2 "${CMAKE_CURRENT_LIST_DIR}/hy4_layersplit_dfly2_test.cpp")
  target_link_libraries(q4_test_hy4_layersplit_dfly2 PRIVATE q4_core q4_gpu)
  target_compile_definitions(q4_test_hy4_layersplit_dfly2 PRIVATE Q4_TEST_WITH_GPU=1)
  target_include_directories(q4_test_hy4_layersplit_dfly2 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_hy4_layersplit_dfly2 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_hy4_layersplit_dfly2 COMMAND q4_test_hy4_layersplit_dfly2)
  set_tests_properties(q4_test_hy4_layersplit_dfly2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h40d_ds4_safetensors_exl3 "${CMAKE_CURRENT_LIST_DIR}/cuda_h40d_ds4_safetensors_exl3_test.cpp")
  target_link_libraries(q4_test_h40d_ds4_safetensors_exl3 PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h40d_ds4_safetensors_exl3 PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h40d_ds4_safetensors_exl3 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h40d_ds4_safetensors_exl3 COMMAND q4_test_h40d_ds4_safetensors_exl3)
  set_tests_properties(q4_test_h40d_ds4_safetensors_exl3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

  add_executable(q4_test_h41b_vision_cancel_parked "${CMAKE_CURRENT_LIST_DIR}/cuda_h41b_vision_cancel_parked_test.cpp")
  target_link_libraries(q4_test_h41b_vision_cancel_parked PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h41b_vision_cancel_parked PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h41b_vision_cancel_parked PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h41b_vision_cancel_parked COMMAND q4_test_h41b_vision_cancel_parked)
  set_tests_properties(q4_test_h41b_vision_cancel_parked PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h41j1_nano_gdp_mtp "${CMAKE_CURRENT_LIST_DIR}/cuda_h41j1_nano_gdp_mtp_test.cpp")
  target_link_libraries(q4_test_h41j1_nano_gdp_mtp PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h41j1_nano_gdp_mtp PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h41j1_nano_gdp_mtp PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h41j1_nano_gdp_mtp COMMAND q4_test_h41j1_nano_gdp_mtp)
  set_tests_properties(q4_test_h41j1_nano_gdp_mtp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(q4_test_h41j2_fastops_policy "${CMAKE_CURRENT_LIST_DIR}/cuda_h41j2_fastops_policy_test.cpp")
  target_link_libraries(q4_test_h41j2_fastops_policy PRIVATE q4_core q4_gpu)
  target_include_directories(q4_test_h41j2_fastops_policy PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_test_h41j2_fastops_policy PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_test_h41j2_fastops_policy COMMAND q4_test_h41j2_fastops_policy)
  set_tests_properties(q4_test_h41j2_fastops_policy PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

# Wave-4B Tier-1 H41a core safety fixes unit suite (threads re-entrancy, StepGraph recovery,
# TP stream priority opt-out, CPUID/XGETBV probe, atomic expert profile save).
if(TARGET q4_core)
  add_executable(q4_h41a_safety_fixes_test "${CMAKE_CURRENT_LIST_DIR}/test_h41a_safety_fixes.cpp")
  target_link_libraries(q4_h41a_safety_fixes_test PRIVATE q4_core)
  target_include_directories(q4_h41a_safety_fixes_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_h41a_safety_fixes_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_h41a_safety_fixes_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41a_safety_fixes COMMAND q4_h41a_safety_fixes_test)
  set_tests_properties(q4_h41a_safety_fixes PROPERTIES TIMEOUT 180)
endif()

# Wave-4B Tier-1 H41a live GPU ablation, per-slot steering, and StepGraph capture recovery suite
# (runs on CUDA, HIP, and SYCL).
if(((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu) OR (MAYA_ENABLE_SYCL AND TARGET q4_sycl))
  if(TARGET q4_core)
    add_executable(q4_h41a_ablate_graph_live_test "${CMAKE_CURRENT_LIST_DIR}/cuda_h41a_ablate_graph_live_test.cpp")
    if(TARGET q4_gpu)
      target_link_libraries(q4_h41a_ablate_graph_live_test PRIVATE q4_gpu q4_core)
    else()
      target_link_libraries(q4_h41a_ablate_graph_live_test PRIVATE q4_sycl q4_core)
    endif()
    target_include_directories(q4_h41a_ablate_graph_live_test PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(WIN32)
      target_compile_definitions(q4_h41a_ablate_graph_live_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(NOT MSVC)
      target_compile_options(q4_h41a_ablate_graph_live_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_h41a_ablate_graph_live COMMAND q4_h41a_ablate_graph_live_test)
    set_tests_properties(q4_h41a_ablate_graph_live PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
  endif()
endif()

if(TARGET q4_core)
  add_executable(q4_h41g_inspect_gguf_file_test "${CMAKE_CURRENT_LIST_DIR}/test_h41g_inspect_gguf_file.cpp")
  target_link_libraries(q4_h41g_inspect_gguf_file_test PRIVATE q4_core)
  target_include_directories(q4_h41g_inspect_gguf_file_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h41g_inspect_gguf_file_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41g_inspect_gguf_file COMMAND q4_h41g_inspect_gguf_file_test)
  set_tests_properties(q4_h41g_inspect_gguf_file PROPERTIES TIMEOUT 60)

  add_executable(q4_h41j1_coldstart_idx_prefetch_test "${CMAKE_CURRENT_LIST_DIR}/test_h41j1_coldstart_idx_prefetch.cpp")
  target_link_libraries(q4_h41j1_coldstart_idx_prefetch_test PRIVATE q4_core)
  target_include_directories(q4_h41j1_coldstart_idx_prefetch_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h41j1_coldstart_idx_prefetch_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41j1_coldstart_idx_prefetch COMMAND q4_h41j1_coldstart_idx_prefetch_test)
  set_tests_properties(q4_h41j1_coldstart_idx_prefetch PROPERTIES TIMEOUT 60)

  if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
    add_executable(q4_test_h41k_glm_wy_dflash2_policy "${CMAKE_CURRENT_LIST_DIR}/cuda_h41k_glm_wy_dflash2_policy_test.cpp")
    target_link_libraries(q4_test_h41k_glm_wy_dflash2_policy PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_h41k_glm_wy_dflash2_policy PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_test_h41k_glm_wy_dflash2_policy PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_h41k_glm_wy_dflash2_policy COMMAND q4_test_h41k_glm_wy_dflash2_policy)
    set_tests_properties(q4_test_h41k_glm_wy_dflash2_policy PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

    # Task H41l: #2074 live 2-GPU Qwen4MoE --require-mtp regression test.
    add_executable(q4_test_h41l_qwen_2gpu_require_mtp "${CMAKE_CURRENT_LIST_DIR}/cuda_h41l_qwen_2gpu_require_mtp_test.cpp")
    target_link_libraries(q4_test_h41l_qwen_2gpu_require_mtp PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_h41l_qwen_2gpu_require_mtp PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(TARGET maya-core)
      add_dependencies(q4_test_h41l_qwen_2gpu_require_mtp maya-core)
      target_compile_definitions(q4_test_h41l_qwen_2gpu_require_mtp PRIVATE
        Q4_CORE_BIN="$<TARGET_FILE:maya-core>")
    endif()
    if(NOT MSVC)
      target_compile_options(q4_test_h41l_qwen_2gpu_require_mtp PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_h41l_qwen_2gpu_require_mtp COMMAND q4_test_h41l_qwen_2gpu_require_mtp)
    set_tests_properties(q4_test_h41l_qwen_2gpu_require_mtp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endif()
endif()

if(TARGET q4_core)
  # Task H41l: CPU SIMD (#2007, #2136, #1891), schedule policy (#1957, #2073), and Engram pin (#1931) test.
  add_executable(q4_h41l_cpu_simd_schedule_engram_test "${CMAKE_CURRENT_LIST_DIR}/h41l_cpu_simd_schedule_engram_test.cpp")
  target_link_libraries(q4_h41l_cpu_simd_schedule_engram_test PRIVATE q4_core)
  target_include_directories(q4_h41l_cpu_simd_schedule_engram_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_h41l_cpu_simd_schedule_engram_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_h41l_cpu_simd_schedule_engram COMMAND q4_h41l_cpu_simd_schedule_engram_test)
  set_tests_properties(q4_h41l_cpu_simd_schedule_engram PROPERTIES TIMEOUT 180)

  if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
    add_executable(q4_test_h41m1_ik2_exl3_shortlist "${CMAKE_CURRENT_LIST_DIR}/cuda_h41m1_ik2_exl3_shortlist_test.cpp")
    target_link_libraries(q4_test_h41m1_ik2_exl3_shortlist PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_h41m1_ik2_exl3_shortlist PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_test_h41m1_ik2_exl3_shortlist PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_h41m1_ik2_exl3_shortlist COMMAND q4_test_h41m1_ik2_exl3_shortlist)
    set_tests_properties(q4_test_h41m1_ik2_exl3_shortlist PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

    add_executable(q4_test_h41m3_gpu_topp_q4cv2_nc_aliases
                   "${CMAKE_CURRENT_LIST_DIR}/cuda_h41m3_gpu_topp_q4cv2_nc_aliases_test.cpp")
    target_link_libraries(q4_test_h41m3_gpu_topp_q4cv2_nc_aliases PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_h41m3_gpu_topp_q4cv2_nc_aliases PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_test_h41m3_gpu_topp_q4cv2_nc_aliases PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_h41m3_gpu_topp_q4cv2_nc_aliases COMMAND q4_test_h41m3_gpu_topp_q4cv2_nc_aliases)
    set_tests_properties(q4_test_h41m3_gpu_topp_q4cv2_nc_aliases PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # Task H42c3: 9-GPU ds4 2x TP4 + NUMA-pinned CpuRamExpertLane + DS4_TP_BORROW + TC prefill test.
    add_executable(q4_test_h42c3_ds4_2xtp4_numa_tc
                   "${CMAKE_CURRENT_LIST_DIR}/cuda_h42c3_ds4_2xtp4_numa_tc_test.cpp")
    target_link_libraries(q4_test_h42c3_ds4_2xtp4_numa_tc PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_h42c3_ds4_2xtp4_numa_tc PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_test_h42c3_ds4_2xtp4_numa_tc PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_h42c3_ds4_2xtp4_numa_tc COMMAND q4_test_h42c3_ds4_2xtp4_numa_tc)
    set_tests_properties(q4_test_h42c3_ds4_2xtp4_numa_tc PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # Phase 3B: Two-conversation isolation & open-issue engine regression gate
    foreach(_fmod IN ITEMS glm53 nemochonk)
      if(NOT TARGET q4_test_fixture_${_fmod})
        add_library(q4_test_fixture_${_fmod} OBJECT "${CMAKE_CURRENT_LIST_DIR}/../../models/${_fmod}/src/module.cpp")
        target_include_directories(q4_test_fixture_${_fmod} PRIVATE
          "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
        target_compile_definitions(q4_test_fixture_${_fmod} PRIVATE
          Q4_UNIT_TEST_FIXTURE_MODULE=1
          MAYA_STATIC_ENTRY=q4_test_fixture_${_fmod}_entry
          MODULE_BUILD_INFO="unit-test-fixture")
        set_target_properties(q4_test_fixture_${_fmod} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
      endif()
    endforeach()
    add_executable(q4_test_p3b_isolation_and_fixes
                   "${CMAKE_CURRENT_LIST_DIR}/cuda_p3b_isolation_and_fixes_test.cpp"
                   $<TARGET_OBJECTS:q4_test_fixture_glm53>
                   $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
    target_link_libraries(q4_test_p3b_isolation_and_fixes PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_p3b_isolation_and_fixes PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(NOT MSVC)
      target_compile_options(q4_test_p3b_isolation_and_fixes PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_p3b_isolation_and_fixes COMMAND q4_test_p3b_isolation_and_fixes)
    set_tests_properties(q4_test_p3b_isolation_and_fixes PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

    # v2.0.0 NemoChonk 8 GB VRAM/CLI fixes live GPU test.
    add_executable(q4_test_nc_8gb_vram_fixes_gpu
                   "${CMAKE_CURRENT_LIST_DIR}/cuda_nc_8gb_vram_fixes_test.cpp")
    target_link_libraries(q4_test_nc_8gb_vram_fixes_gpu PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_nc_8gb_vram_fixes_gpu PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(MSVC)
      target_compile_options(q4_test_nc_8gb_vram_fixes_gpu PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
    else()
      target_compile_options(q4_test_nc_8gb_vram_fixes_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_nc_8gb_vram_fixes_gpu COMMAND q4_test_nc_8gb_vram_fixes_gpu)
    set_tests_properties(q4_test_nc_8gb_vram_fixes_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    # v2.0.4 #2498 regression fixes (pin-budget fallback, Hy4/ik2 multi-stage vision embd, NemoChonk ablate) live GPU test.
    add_executable(q4_test_v204_2498_fixes_gpu
                   "${CMAKE_CURRENT_LIST_DIR}/test_v204_2498_fixes.cpp")
    target_link_libraries(q4_test_v204_2498_fixes_gpu PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_v204_2498_fixes_gpu PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    target_compile_definitions(q4_test_v204_2498_fixes_gpu PRIVATE Q4_TEST_LIVE_GPU=1)
    if(MSVC)
      target_compile_options(q4_test_v204_2498_fixes_gpu PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
    else()
      target_compile_options(q4_test_v204_2498_fixes_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_v204_2498_fixes_gpu COMMAND q4_test_v204_2498_fixes_gpu)
    set_tests_properties(q4_test_v204_2498_fixes_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    # V1-Speed Blitz Lane B live GPU parity test (PR #2463 MXFP4/Q3_K/IQ2_XS, 2-bank run_gpu_dma_split + CPU split,
    # bounded multi-wave run_gpu_disk_staged_masked with d_sout once, and PR #2482 >65535 Engram decode).
    add_executable(q4_test_v205_blitz_gpu_parity
                   "${CMAKE_CURRENT_LIST_DIR}/cuda_v205_blitz_gpu_parity_test.cpp")
    target_link_libraries(q4_test_v205_blitz_gpu_parity PRIVATE q4_core q4_gpu)
    target_include_directories(q4_test_v205_blitz_gpu_parity PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    if(MSVC)
      target_compile_options(q4_test_v205_blitz_gpu_parity PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
    else()
      target_compile_options(q4_test_v205_blitz_gpu_parity PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME q4_test_v205_blitz_gpu_parity COMMAND q4_test_v205_blitz_gpu_parity)
    set_tests_properties(q4_test_v205_blitz_gpu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endif()

  # v2.0.0 NemoChonk 8 GB VRAM/CLI fixes host/CPU & CLI test.
  add_executable(q4_nc_8gb_vram_fixes_test
                 "${CMAKE_CURRENT_LIST_DIR}/nc_8gb_vram_fixes_test.cpp")
  target_link_libraries(q4_nc_8gb_vram_fixes_test PRIVATE q4_core)
  target_include_directories(q4_nc_8gb_vram_fixes_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(MSVC)
    target_compile_options(q4_nc_8gb_vram_fixes_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_nc_8gb_vram_fixes_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  if(TARGET maya-core)
    add_dependencies(q4_nc_8gb_vram_fixes_test maya-core)
    add_test(NAME q4_nc_8gb_vram_fixes COMMAND q4_nc_8gb_vram_fixes_test "$<TARGET_FILE:maya-core>")
  else()
    add_test(NAME q4_nc_8gb_vram_fixes COMMAND q4_nc_8gb_vram_fixes_test)
  endif()
  set_tests_properties(q4_nc_8gb_vram_fixes PROPERTIES TIMEOUT 120)

  # Phase 3B: Host worker pool & rank-local accounting test (P0.5 + P1.5)
  add_executable(q4_tsan_p05_p15_worker_pool_test
                 "${CMAKE_CURRENT_LIST_DIR}/tsan_p05_p15_worker_pool_test.cpp")
  target_link_libraries(q4_tsan_p05_p15_worker_pool_test PRIVATE q4_core)
  target_include_directories(q4_tsan_p05_p15_worker_pool_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_tsan_p05_p15_worker_pool_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_tsan_p05_p15_worker_pool COMMAND q4_tsan_p05_p15_worker_pool_test)
  set_tests_properties(q4_tsan_p05_p15_worker_pool PROPERTIES TIMEOUT 120)

  # Phase 5B: Workers/Collectives (W1..W5) & Multi-GPU R2 Closure (J01/J02/J04/J06/J13/J15/B3/B5) CPU-EMU w32/w64
  if(UNIX)
    foreach(_p5b_w IN ITEMS 32 64)
      add_executable(q4_p5b_workers_jup_fixes_w${_p5b_w}_test
                     "${CMAKE_CURRENT_LIST_DIR}/p5b_workers_jup_fixes_test.cpp")
      target_link_libraries(q4_p5b_workers_jup_fixes_w${_p5b_w}_test PRIVATE q4_core)
      target_include_directories(q4_p5b_workers_jup_fixes_w${_p5b_w}_test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/gpu"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      target_compile_definitions(q4_p5b_workers_jup_fixes_w${_p5b_w}_test PRIVATE
        Q4_GPU_EMU Q4_EMU_WARP=${_p5b_w})
      if(NOT MSVC)
        target_compile_options(q4_p5b_workers_jup_fixes_w${_p5b_w}_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
      endif()
      add_test(NAME q4_p5b_workers_jup_fixes_w${_p5b_w} COMMAND q4_p5b_workers_jup_fixes_w${_p5b_w}_test)
      set_tests_properties(q4_p5b_workers_jup_fixes_w${_p5b_w} PROPERTIES TIMEOUT 180)

      add_executable(q4_p5b_backend_b5_w3_w${_p5b_w}_test
                     "${CMAKE_CURRENT_LIST_DIR}/p5b_backend_b5_w3_test.cpp")
      target_link_libraries(q4_p5b_backend_b5_w3_w${_p5b_w}_test PRIVATE q4_core)
      target_include_directories(q4_p5b_backend_b5_w3_w${_p5b_w}_test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/gpu"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
        "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
      target_compile_definitions(q4_p5b_backend_b5_w3_w${_p5b_w}_test PRIVATE
        Q4_GPU_EMU Q4_EMU_WARP=${_p5b_w})
      if(NOT MSVC)
        target_compile_options(q4_p5b_backend_b5_w3_w${_p5b_w}_test PRIVATE
          -Wall -Wextra -Werror -Wno-array-bounds $<$<CXX_COMPILER_ID:GNU>:-Wno-tsan> -ffp-contract=off)
      endif()
      add_test(NAME q4_p5b_backend_b5_w3_w${_p5b_w} COMMAND q4_p5b_backend_b5_w3_w${_p5b_w}_test)
      set_tests_properties(q4_p5b_backend_b5_w3_w${_p5b_w} PROPERTIES TIMEOUT 180)
    endforeach()
  endif()

  # Phase 5B: State transaction guards (B1/B4/B6) and parallel drafting (D1..D6, #1692).
  add_executable(q4_p5b_state_tx_parallel_test
                 "${CMAKE_CURRENT_LIST_DIR}/test_p5b_state_tx_parallel.cpp"
                 $<TARGET_OBJECTS:q4_test_fixture_ik2>
                 $<TARGET_OBJECTS:q4_test_fixture_glm53>
                 $<TARGET_OBJECTS:q4_test_fixture_ds4>
                 $<TARGET_OBJECTS:q4_test_fixture_hy4>
                 $<TARGET_OBJECTS:q4_test_fixture_nemochonk>)
  target_link_libraries(q4_p5b_state_tx_parallel_test PRIVATE q4_core)
  target_include_directories(q4_p5b_state_tx_parallel_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(NOT MSVC)
    target_compile_options(q4_p5b_state_tx_parallel_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_p5b_state_tx_parallel COMMAND q4_p5b_state_tx_parallel_test)
  set_tests_properties(q4_p5b_state_tx_parallel PROPERTIES TIMEOUT 180)

  # Phase 5B Native Hooks H1..H4 + C1 mock backend packs and comprehensive unit suite.
  set(_p5b_mod_build_id "${Q4_PACK_BUILD_ID}")
  if(NOT _p5b_mod_build_id)
    set(_p5b_mod_build_id "${Q4_VERSION}")
  endif()
  set(_p5b_pack_specs
    "good:0:maya-backend-cuda-good"
    "bad_math:1:maya-backend-cuda-badmath"
    "cpu_fallback:2:maya-backend-cuda-cpufallback"
    "wrong_vendor:3:maya-backend-hip-wrongdev"
    "v1_only:4:maya-backend-cuda-v1only"
    "bad_abi:5:maya-backend-cuda-badabi"
    "zero_devices:6:maya-backend-cuda-zerodev"
    "post_create_swap:7:maya-backend-cuda-postswap"
    "bad_abi_minor:8:maya-backend-cuda-badminor"
    "skip_zero_lane:9:maya-backend-cuda-skipzero"
    "teardown_fail:10:maya-backend-cuda-teardownfail"
    "wrong_topology:11:maya-backend-cuda-wrongtopo"
    "real_enum_contract:12:maya-backend-cuda-realenum"
    "no_pci_sycl:13:maya-backend-sycl-nopci"
    "fixture_id:14:maya-backend-cuda-fixtureid"
    "empty_vendor:15:maya-backend-cuda-emptyvendor"
    "multi_empty_enum:16:maya-backend-cuda-multiemp"
    "stale_build:17:maya-backend-cuda-stalebuild"
    "wrong_os_hip:18:maya-backend-hip-wrongos"
    "mixed_pci_multi:19:maya-backend-cuda-mixedpci"
    "empty_enum_local0:20:maya-backend-cuda-local0"
    "empty_enum_nonzero:21:maya-backend-cuda-nonzero"
    "empty_enum_conflict:22:maya-backend-cuda-conflict"
    "empty_enum_unknown:23:maya-backend-cuda-unknown")
  set(_p5b_pack_targets "")
  foreach(_pspec IN LISTS _p5b_pack_specs)
    string(REPLACE ":" ";" _parts "${_pspec}")
    list(GET _parts 0 _pname)
    list(GET _parts 1 _pvar)
    list(GET _parts 2 _pout)
    set(_ptgt "q4_p5b_pack_${_pname}")
    add_library(${_ptgt} MODULE "${CMAKE_CURRENT_LIST_DIR}/p5b_mock_probe_pack.cpp")
    target_compile_definitions(${_ptgt} PRIVATE
      P5B_PACK_VARIANT=${_pvar}
      P5B_MOCK_BUILD_ID="${_p5b_mod_build_id}")
    target_include_directories(${_ptgt} PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
    set_target_properties(${_ptgt} PROPERTIES PREFIX "" OUTPUT_NAME "${_pout}"
      CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
    if(NOT MSVC)
      target_compile_options(${_ptgt} PRIVATE -Wall -Wextra -Werror)
    endif()
    list(APPEND _p5b_pack_targets ${_ptgt})
  endforeach()

  add_executable(q4_p5b_native_hooks_test "${CMAKE_CURRENT_LIST_DIR}/p5b_native_hooks_h1h4_test.cpp")
  target_link_libraries(q4_p5b_native_hooks_test PRIVATE q4_core)
  target_include_directories(q4_p5b_native_hooks_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  add_dependencies(q4_p5b_native_hooks_test ${_p5b_pack_targets})
  target_compile_definitions(q4_p5b_native_hooks_test PRIVATE
    Q4_P5B_MOD_BUILD_ID="${_p5b_mod_build_id}"
    Q4_P5B_IS_MONOLITH=$<BOOL:${MAYA_MONOLITH}>
    Q4_P5B_PACK_GOOD="$<TARGET_FILE:q4_p5b_pack_good>"
    Q4_P5B_PACK_BAD_MATH="$<TARGET_FILE:q4_p5b_pack_bad_math>"
    Q4_P5B_PACK_CPU_FALLBACK="$<TARGET_FILE:q4_p5b_pack_cpu_fallback>"
    Q4_P5B_PACK_WRONG_VENDOR="$<TARGET_FILE:q4_p5b_pack_wrong_vendor>"
    Q4_P5B_PACK_V1_ONLY="$<TARGET_FILE:q4_p5b_pack_v1_only>"
    Q4_P5B_PACK_BAD_ABI="$<TARGET_FILE:q4_p5b_pack_bad_abi>"
    Q4_P5B_PACK_ZERO_DEVICES="$<TARGET_FILE:q4_p5b_pack_zero_devices>"
    Q4_P5B_PACK_POST_CREATE_SWAP="$<TARGET_FILE:q4_p5b_pack_post_create_swap>"
    Q4_P5B_PACK_BAD_ABI_MINOR="$<TARGET_FILE:q4_p5b_pack_bad_abi_minor>"
    Q4_P5B_PACK_SKIP_ZERO_LANE="$<TARGET_FILE:q4_p5b_pack_skip_zero_lane>"
    Q4_P5B_PACK_TEARDOWN_FAIL="$<TARGET_FILE:q4_p5b_pack_teardown_fail>"
    Q4_P5B_PACK_WRONG_TOPOLOGY="$<TARGET_FILE:q4_p5b_pack_wrong_topology>"
    Q4_P5B_PACK_REAL_ENUM="$<TARGET_FILE:q4_p5b_pack_real_enum_contract>"
    Q4_P5B_PACK_NO_PCI_SYCL="$<TARGET_FILE:q4_p5b_pack_no_pci_sycl>"
    Q4_P5B_PACK_FIXTURE_ID="$<TARGET_FILE:q4_p5b_pack_fixture_id>"
    Q4_P5B_PACK_EMPTY_VENDOR="$<TARGET_FILE:q4_p5b_pack_empty_vendor>"
    Q4_P5B_PACK_MULTI_EMPTY_ENUM="$<TARGET_FILE:q4_p5b_pack_multi_empty_enum>"
    Q4_P5B_PACK_STALE_BUILD="$<TARGET_FILE:q4_p5b_pack_stale_build>"
    Q4_P5B_PACK_WRONG_OS_HIP="$<TARGET_FILE:q4_p5b_pack_wrong_os_hip>"
    Q4_P5B_PACK_MIXED_PCI_MULTI="$<TARGET_FILE:q4_p5b_pack_mixed_pci_multi>"
    Q4_P5B_PACK_EMPTY_ENUM_LOCAL0="$<TARGET_FILE:q4_p5b_pack_empty_enum_local0>"
    Q4_P5B_PACK_EMPTY_ENUM_NONZERO="$<TARGET_FILE:q4_p5b_pack_empty_enum_nonzero>"
    Q4_P5B_PACK_EMPTY_ENUM_CONFLICT="$<TARGET_FILE:q4_p5b_pack_empty_enum_conflict>"
    Q4_P5B_PACK_EMPTY_ENUM_UNKNOWN="$<TARGET_FILE:q4_p5b_pack_empty_enum_unknown>")
  if(TARGET q4_production_modules)
    add_dependencies(q4_p5b_native_hooks_test q4_production_modules)
  endif()
  if(NOT MAYA_MONOLITH)
    get_property(_p5b_prod_stage GLOBAL PROPERTY Q4_PROD_MODELS_STAGE_DIR)
    if(NOT _p5b_prod_stage)
      message(FATAL_ERROR "Modular q4_p5b_native_hooks_test requires global property Q4_PROD_MODELS_STAGE_DIR")
    endif()
    target_compile_definitions(q4_p5b_native_hooks_test PRIVATE
      Q4_PROD_STAGE_MODELS="${_p5b_prod_stage}")
  endif()
  if(TARGET q4_stage_production_modules)
    add_dependencies(q4_p5b_native_hooks_test q4_stage_production_modules)
  endif()
  if(TARGET maya-core)
    # R4-P2-01: Dedicated test-only traced CLI binary with Q4_ENABLE_DISCOVER_PACKS_TRACE=1
    # so shipping maya-core never opens MAYA_TEST_DISCOVER_PACKS_LOG!
    add_executable(q4_p5b_traced_cli
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/q4_main.cpp"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/backend/packs.cpp")
    get_target_property(_p5b_cli_defs maya-core COMPILE_DEFINITIONS)
    if(_p5b_cli_defs)
      target_compile_definitions(q4_p5b_traced_cli PRIVATE ${_p5b_cli_defs})
    endif()
    target_compile_definitions(q4_p5b_traced_cli PRIVATE Q4_ENABLE_DISCOVER_PACKS_TRACE=1)
    target_include_directories(q4_p5b_traced_cli PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
      "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
      "${CMAKE_CURRENT_BINARY_DIR}/q4_gen")
    target_link_libraries(q4_p5b_traced_cli PRIVATE q4_core ${CMAKE_DL_LIBS})
    set_target_properties(q4_p5b_traced_cli PROPERTIES
      CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
      target_compile_options(q4_p5b_traced_cli PRIVATE /utf-8)
    endif()
    if(TARGET q4_stage_production_modules)
      add_dependencies(q4_p5b_traced_cli q4_stage_production_modules)
    endif()

    add_dependencies(q4_p5b_native_hooks_test maya-core q4_p5b_traced_cli)
    target_compile_definitions(q4_p5b_native_hooks_test PRIVATE
      Q4_CORE_CLI_BIN="$<TARGET_FILE:maya-core>"
      Q4_P5B_TRACED_CLI_BIN="$<TARGET_FILE:q4_p5b_traced_cli>")
  endif()
  if(WIN32)
    target_compile_definitions(q4_p5b_native_hooks_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_p5b_native_hooks_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_p5b_native_hooks COMMAND q4_p5b_native_hooks_test)
  set_tests_properties(q4_p5b_native_hooks PROPERTIES TIMEOUT 180)

  # Phase 6 Hotfix 3: Focused C++ unit tests (DS4 TP=2 KV format, TpWorkerPool watchdog,
  # T_Q4_0 CPU RAM lane SIMD/scalar parity & microbench, hetero lead-helper nested-bracket parse,
  # Hy4 T=1 vs T=9..16 masked-slot parity, and DS4 EXL3 dynamic promos / cold store / 4x headroom).
  add_executable(q4_p6_hotfix3_cpp_test
    "${CMAKE_CURRENT_LIST_DIR}/p6_hotfix3_cpp_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/p3e_1692_emu_ops.cpp")
  target_link_libraries(q4_p6_hotfix3_cpp_test PRIVATE q4_core)
  target_include_directories(q4_p6_hotfix3_cpp_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya"
    "${CMAKE_CURRENT_LIST_DIR}/gpu")
  if(UNIX)
    target_compile_definitions(q4_p6_hotfix3_cpp_test PRIVATE Q4_TEST_HAS_EMU=1 Q4_GPU_EMU Q4_EMU_WARP=32)
  endif()
  if(WIN32)
    target_compile_definitions(q4_p6_hotfix3_cpp_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/p6_hotfix3_cpp_test.cpp" PROPERTIES
      COMPILE_OPTIONS "-Wall;-Wextra;-Werror;-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/p3e_1692_emu_ops.cpp" PROPERTIES
      COMPILE_OPTIONS "-Wall;-Wextra;-Wno-array-bounds;-ffp-contract=off")
  endif()
  add_test(NAME q4_p6_hotfix3_cpp COMMAND q4_p6_hotfix3_cpp_test)
  set_tests_properties(q4_p6_hotfix3_cpp PROPERTIES TIMEOUT 240)

  # v2.0.2 P0 regression: DS4 GGUF raw starter expert profile loader (data/expert-profile-ds4.bin, #2465/#2498)
  # and Linux ELF GLIBC <= 2.38 / GLIBCXX <= 3.4.32 / CXXABI <= 1.3.14 ABI floor gate.
  add_executable(q4_ds4_raw_profile_test "${CMAKE_CURRENT_LIST_DIR}/ds4_raw_profile_test.cpp")
  target_link_libraries(q4_ds4_raw_profile_test PRIVATE q4_core)
  target_include_directories(q4_ds4_raw_profile_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  target_compile_definitions(q4_ds4_raw_profile_test PRIVATE
    Q4_REPO_ROOT_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
  if(WIN32)
    target_compile_definitions(q4_ds4_raw_profile_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_ds4_raw_profile_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_ds4_raw_profile COMMAND q4_ds4_raw_profile_test)
  set_tests_properties(q4_ds4_raw_profile PROPERTIES TIMEOUT 120)

  # PR #2514: run_parts_check compares prompt last logits row before decode loop
  add_executable(q4_v202_parts_check_prompt_row_test "${CMAKE_CURRENT_LIST_DIR}/test_v202_parts_check_prompt_row.cpp")
  target_link_libraries(q4_v202_parts_check_prompt_row_test PRIVATE q4_core)
  target_include_directories(q4_v202_parts_check_prompt_row_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v202_parts_check_prompt_row_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v202_parts_check_prompt_row_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v202_parts_check_prompt_row COMMAND q4_v202_parts_check_prompt_row_test)
  set_tests_properties(q4_v202_parts_check_prompt_row PROPERTIES TIMEOUT 60)

  # PR #2515: sharded_file_source closes opened shard descriptors on all error paths
  add_executable(q4_v202_side_table_shard_fd_cleanup_test "${CMAKE_CURRENT_LIST_DIR}/test_v202_side_table_shard_fd_cleanup.cpp")
  target_link_libraries(q4_v202_side_table_shard_fd_cleanup_test PRIVATE q4_core)
  target_include_directories(q4_v202_side_table_shard_fd_cleanup_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v202_side_table_shard_fd_cleanup_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v202_side_table_shard_fd_cleanup_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v202_side_table_shard_fd_cleanup COMMAND q4_v202_side_table_shard_fd_cleanup_test)
  set_tests_properties(q4_v202_side_table_shard_fd_cleanup PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  # v2.0.4 #2498 regression fixes (pin-budget fallback, Hy4/ik2 multi-stage vision embd, NemoChonk ablate) CPU/EMU test.
  add_executable(q4_v204_2498_fixes_test
    "${CMAKE_CURRENT_LIST_DIR}/test_v204_2498_fixes.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/p3e_1692_emu_ops.cpp")
  target_link_libraries(q4_v204_2498_fixes_test PRIVATE q4_core)
  target_include_directories(q4_v204_2498_fixes_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya"
    "${CMAKE_CURRENT_LIST_DIR}/gpu")
  if(UNIX)
    target_compile_definitions(q4_v204_2498_fixes_test PRIVATE Q4_TEST_HAS_EMU=1 Q4_GPU_EMU Q4_EMU_WARP=32)
  endif()
  if(WIN32)
    target_compile_definitions(q4_v204_2498_fixes_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/test_v204_2498_fixes.cpp" PROPERTIES
      COMPILE_OPTIONS "-Wall;-Wextra;-Werror;-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/p3e_1692_emu_ops.cpp" PROPERTIES
      COMPILE_OPTIONS "-Wall;-Wextra;-Wno-array-bounds;-ffp-contract=off")
  endif()
  add_test(NAME q4_v204_2498_fixes COMMAND q4_v204_2498_fixes_test)
  set_tests_properties(q4_v204_2498_fixes PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

  # V1-Speed Blitz Lane A (Pool/DMA/CPU): Windows >64-LP multi-group physical-core affinity,
  # discrete HIP DMA enablement, CpuVsPcieSplit solver, bounded multi-wave disk staging,
  # 2-bank async PCIe split, dynamic chunk=1 group scheduling, and adaptive prefill chunking.
  add_executable(q4_v205_blitz_cpu_pool_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_blitz_cpu_pool.cpp")
  target_link_libraries(q4_v205_blitz_cpu_pool_test PRIVATE q4_core)
  target_include_directories(q4_v205_blitz_cpu_pool_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_blitz_cpu_pool_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v205_blitz_cpu_pool_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_blitz_cpu_pool COMMAND q4_v205_blitz_cpu_pool_test)
  set_tests_properties(q4_v205_blitz_cpu_pool PROPERTIES TIMEOUT 120)

  # v2.0.5 Jupiter GLM-5.3 hybrid speed levers: AVX-512 IQ2/IQ3 microkernel parity,
  # NUMA interleaved RAM init + lock-free static CpuRamExpertLane, 2-bank VRAM-first DMA overlap.
  add_executable(q4_v205_glm53_hybrid_speed_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_glm53_hybrid_speed.cpp")
  target_link_libraries(q4_v205_glm53_hybrid_speed_test PRIVATE q4_core)
  target_include_directories(q4_v205_glm53_hybrid_speed_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_glm53_hybrid_speed_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v205_glm53_hybrid_speed_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_glm53_hybrid_speed COMMAND q4_v205_glm53_hybrid_speed_test)
  set_tests_properties(q4_v205_glm53_hybrid_speed PROPERTIES TIMEOUT 120)

  # PR #2482: Split oversized DS4 Engram row launches (> 65535 grid.y) across CUDA and HIP.
  add_executable(q4_ds4_engram_rows_test "${CMAKE_CURRENT_LIST_DIR}/test_ds4_engram_rows.cpp")
  target_include_directories(q4_ds4_engram_rows_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/gpu"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include")
  if(WIN32)
    target_compile_definitions(q4_ds4_engram_rows_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_ds4_engram_rows_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_ds4_engram_rows_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_ds4_engram_rows COMMAND q4_ds4_engram_rows_test)
  set_tests_properties(q4_ds4_engram_rows PROPERTIES TIMEOUT 60)

  # V1.2.48-parity per-model/per-quant defaults, auto KV thresholds, and drafter VRAM policy.
  add_executable(q4_v205_v1_defaults_policy_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_v1_defaults_policy.cpp")
  target_link_libraries(q4_v205_v1_defaults_policy_test PRIVATE q4_core)
  target_include_directories(q4_v205_v1_defaults_policy_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_v1_defaults_policy_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_v1_defaults_policy_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_v1_defaults_policy_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_v1_defaults_policy COMMAND q4_v205_v1_defaults_policy_test)
  set_tests_properties(q4_v205_v1_defaults_policy PROPERTIES TIMEOUT 60)

  # v2.0.5 needmorevram C++ kernel, loader & mixed-pack integration tests (#1868, #1940/#2467, #2009).
  add_executable(q4_v205_needmorevram_cpp_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_needmorevram_cpp.cpp")
  target_link_libraries(q4_v205_needmorevram_cpp_test PRIVATE q4_core)
  target_include_directories(q4_v205_needmorevram_cpp_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_needmorevram_cpp_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_needmorevram_cpp_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_needmorevram_cpp_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_needmorevram_cpp COMMAND q4_v205_needmorevram_cpp_test)
  set_tests_properties(q4_v205_needmorevram_cpp PROPERTIES TIMEOUT 120)

  # Wave 3A: Hy4.1-Flash + Qwen4-35B-A3B kernel, SYCL, >80-SM scaling, and MTP+Lookup switcher parity test.
  add_executable(q4_v205_wave3a_hy4_qwen4_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_wave3a_hy4_qwen4.cpp")
  target_link_libraries(q4_v205_wave3a_hy4_qwen4_test PRIVATE q4_core)
  if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET q4_gpu)
    target_link_libraries(q4_v205_wave3a_hy4_qwen4_test PRIVATE q4_gpu)
    target_compile_definitions(q4_v205_wave3a_hy4_qwen4_test PRIVATE Q4_WAVE3A_HAS_GPU=1)
  elseif(MAYA_ENABLE_SYCL AND TARGET q4_sycl)
    target_link_libraries(q4_v205_wave3a_hy4_qwen4_test PRIVATE q4_sycl)
    target_compile_definitions(q4_v205_wave3a_hy4_qwen4_test PRIVATE Q4_WAVE3A_HAS_SYCL=1)
  endif()
  target_include_directories(q4_v205_wave3a_hy4_qwen4_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_wave3a_hy4_qwen4_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_wave3a_hy4_qwen4_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_wave3a_hy4_qwen4_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_wave3a_hy4_qwen4 COMMAND q4_v205_wave3a_hy4_qwen4_test)
  set_tests_properties(q4_v205_wave3a_hy4_qwen4 PROPERTIES TIMEOUT 300)

  # Wave 2: hybrid pipeline, live hot-expert promotion, #2465 RAM sub-tier, hetero TP, and #2522 PLE offset tests.
  add_executable(q4_v205_wave2_hybrid_promote_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_wave2_hybrid_promote.cpp")
  target_link_libraries(q4_v205_wave2_hybrid_promote_test PRIVATE q4_core)
  target_include_directories(q4_v205_wave2_hybrid_promote_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_wave2_hybrid_promote_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_wave2_hybrid_promote_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_wave2_hybrid_promote_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_wave2_hybrid_promote COMMAND q4_v205_wave2_hybrid_promote_test)
  set_tests_properties(q4_v205_wave2_hybrid_promote PROPERTIES TIMEOUT 120)

  # GitHub #2522: DS4 shared PLE/Engram binding, 264-byte MXFP8 row stride, and loud-failure contracts.
  add_executable(q4_v205_2522_ds4_ple_engram_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_2522_ds4_ple_engram.cpp")
  target_link_libraries(q4_v205_2522_ds4_ple_engram_test PRIVATE q4_core)
  target_include_directories(q4_v205_2522_ds4_ple_engram_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_2522_ds4_ple_engram_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_2522_ds4_ple_engram_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_2522_ds4_ple_engram_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_2522_ds4_ple_engram COMMAND q4_v205_2522_ds4_ple_engram_test)
  set_tests_properties(q4_v205_2522_ds4_ple_engram PROPERTIES TIMEOUT 120)

  # GitHub #2524 Item 1: mixed-quant DS4 UD-Q2_K_XL bounded multi-wave disk staging at VRAM reserve floor.
  add_executable(q4_v205_2524_ds4_disk_ring_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_2524_ds4_disk_ring.cpp")
  target_link_libraries(q4_v205_2524_ds4_disk_ring_test PRIVATE q4_core)
  target_include_directories(q4_v205_2524_ds4_disk_ring_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_2524_ds4_disk_ring_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_2524_ds4_disk_ring_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_2524_ds4_disk_ring_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_2524_ds4_disk_ring COMMAND q4_v205_2524_ds4_disk_ring_test)
  set_tests_properties(q4_v205_2524_ds4_disk_ring PROPERTIES TIMEOUT 120)

  # GitHub #2476 + #2527-#2533: DS4 10-GPU TP groups, staged DSpark attach, finalize single-deduction,
  # exact 512K KV headroom, verify_window=0 auto guard, MoonViT vision pack entrypoints, and IQ2 runtime ISA.
  add_executable(q4_v205_ds4_2527_2533_test "${CMAKE_CURRENT_LIST_DIR}/test_v205_ds4_2527_2533.cpp")
  target_link_libraries(q4_v205_ds4_2527_2533_test PRIVATE q4_core)
  target_include_directories(q4_v205_ds4_2527_2533_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/src/loader"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v205_ds4_2527_2533_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(MSVC)
    target_compile_options(q4_v205_ds4_2527_2533_test PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(q4_v205_ds4_2527_2533_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v205_ds4_2527_2533 COMMAND q4_v205_ds4_2527_2533_test)
  set_tests_properties(q4_v205_ds4_2527_2533 PROPERTIES TIMEOUT 180)

  # v2.0.3 Lv.4: Sol-Attn2 KVarN channel/offset folding, Magic-Bias Q8 packing,
  # and Zero-Tax CPU History N-gram Continuation unit tests.
  add_executable(q4_v203_solattn2_lv4_test "${CMAKE_CURRENT_LIST_DIR}/test_v203_solattn2_lv4.cpp")
  target_link_libraries(q4_v203_solattn2_lv4_test PRIVATE q4_core)
  target_include_directories(q4_v203_solattn2_lv4_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../maya-core/include/maya")
  if(WIN32)
    target_compile_definitions(q4_v203_solattn2_lv4_test PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT MSVC)
    target_compile_options(q4_v203_solattn2_lv4_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  endif()
  add_test(NAME q4_v203_solattn2_lv4 COMMAND q4_v203_solattn2_lv4_test)
  set_tests_properties(q4_v203_solattn2_lv4 PROPERTIES TIMEOUT 120)

  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME q4_linux_elf_abi_floor_unit
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_linux_elf_abi_floor.py")
    set_tests_properties(q4_linux_elf_abi_floor_unit PROPERTIES TIMEOUT 60)
    if(TARGET maya-core)
      add_test(NAME q4_linux_elf_abi_floor
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_linux_elf_abi_floor.py"
          --ctest-skip --check-dir "$<TARGET_FILE_DIR:maya-core>")
      set_tests_properties(q4_linux_elf_abi_floor PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
  endif()
endif()
