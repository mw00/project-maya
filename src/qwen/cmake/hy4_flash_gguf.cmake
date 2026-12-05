# Strata's own prompt GEMM for the Hy4 GGUF engine (clean-room; no ggml, no llama.cpp kernels).
add_library(maya_qwen_hy4_flash_own STATIC src/hy4flash_gguf/pgemm/prompt_gemm.cu src/hy4flash_gguf/pgemm/dense_gemm.cu src/hy4flash_gguf/own/rms_norm.cu src/hy4flash_gguf/own/router.cu
    src/hy4flash_gguf/own/decode_mv.cu src/hy4flash_gguf/own/decode_misc.cu)
target_include_directories(maya_qwen_hy4_flash_own PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(maya_qwen_hy4_flash_own PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(maya_qwen_hy4_flash_own PUBLIC CUDA::cudart CUDA::cublas)
if(NOT MAYA_QWEN_ENABLE_HIP AND NOT MAYA_QWEN_HIP_GFX906)
  # Strata own tensor-core MLA attention (strata/kernels/mla_latent_attn.hpp); replaces the third-party-derived kernel
  target_sources(maya_qwen_kernels PRIVATE src/kernels/cuda/mla_latent_attn.cu)
endif()
add_library(maya_qwen_hy4_flash_cpu STATIC
    src/hy4flash_gguf/host_memory.cpp src/hy4flash_gguf/cpu/expert_layout.cpp
    src/hy4flash_gguf/cpu/native_expert.cpp src/hy4flash_gguf/cpu/own_rows.cpp src/hy4flash_gguf/cpu/pool.cpp)
# Strata's own CPU row kernels (cpu/own_rows.hpp): no ggml. The float sequence of every tier is the same fixed one (32 lane partials, explicit fused multiply-adds, the GPU decode kernels butterfly) with
# no fused multiply-add, so contraction is off for every file of the row kernels (and the glue that does the SwiGLU).
target_include_directories(maya_qwen_hy4_flash_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
if(NOT MSVC)
  set_source_files_properties(src/hy4flash_gguf/cpu/own_rows.cpp src/hy4flash_gguf/cpu/native_expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(MAYA_QWEN_CPU_X86)
  target_compile_definitions(maya_qwen_hy4_flash_cpu PUBLIC MAYA_QWEN_OWN_ROWS_X86=1)
  target_sources(maya_qwen_hy4_flash_cpu PRIVATE src/hy4flash_gguf/cpu/own_rows_avx2.cpp src/hy4flash_gguf/cpu/own_rows_vnni.cpp)
  if(MSVC)
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-mavx512f;-mavx512vl;-mavx512bw;-mavx512dq;-mavx512vnni;-ffp-contract=off")
  endif()
endif()
target_link_libraries(maya_qwen_hy4_flash_cpu PUBLIC maya_qwen_kernels_cpu)
add_library(maya_qwen_hy4_flash STATIC src/hy4flash_gguf/cpu_experts.cpp src/hy4flash_gguf/engine.cpp src/hy4flash_gguf/geometry.cpp src/hy4flash_gguf/ihc.cu
                                  src/hy4flash_gguf/engram.cpp src/hy4flash_gguf/attention.cu
                                  src/hy4flash_gguf/engram_layer.cu src/hy4flash_gguf/mat.cu src/hy4flash_gguf/head.cu
                                  src/hy4flash_gguf/engram_io.cpp
                                  src/hy4flash_gguf/forward.cu src/hy4flash_gguf/kv_cache.cu
                                  src/hy4flash_gguf/prefill_moe.cu src/hy4flash_gguf/indexer.cu
                                  src/hy4flash_gguf/sampler.cpp src/hy4flash_gguf/conversation_cache.cpp src/hy4flash_gguf/serve.cpp src/hy4flash_gguf/mtp.cu
                                  src/hy4flash_gguf/dfly.cu src/hy4flash_gguf/dfly_loop.cpp src/hy4flash_gguf/dfly_policy.cpp)
target_include_directories(maya_qwen_hy4_flash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                           PRIVATE ${_maya_qwen_gpu_include_directories})
target_link_libraries(maya_qwen_hy4_flash PUBLIC maya_qwen_engine PRIVATE maya_qwen_hy4_flash_cpu maya_qwen_hy4_flash_own maya_qwen_warnings
                      ${_maya_qwen_gpu_runtime_target})
target_link_libraries(strata PRIVATE maya_qwen_hy4_flash)
# HAVE: the family switch in generate.cpp calls the engine.  RUNS: `strata --families` lists hy_v4_flash, which is what setup, the
# feed and `strata launch` read to decide that a Hy4-Flash GGUF may be offered with this engine.  This file is included only for the
# CUDA (NVIDIA) builds with MAYA_QWEN_BUILD_HY4_FLASH=ON, so only those engines say so; a build without it refuses a Hy4 file with a message.
target_compile_definitions(strata PRIVATE MAYA_QWEN_HAVE_HY4_FLASH=1 MAYA_QWEN_HY4_FLASH_RUNS=1)
add_executable(hy4_flash_verify_rows EXCLUDE_FROM_ALL ../tools/hy4_flash/verify_rows.cpp)
target_link_libraries(hy4_flash_verify_rows PRIVATE maya_qwen_hy4_flash)
if(NOT MAYA_QWEN_ENABLE_HIP AND NOT MAYA_QWEN_HIP_GFX906)
  target_sources(maya_qwen_hy4_flash PRIVATE src/hy4flash_gguf/vision_gguf.cu)
  target_link_libraries(maya_qwen_hy4_flash PRIVATE CUDA::cublas)
  target_compile_definitions(maya_qwen_hy4_flash PRIVATE MAYA_QWEN_HY4_FLASH_VISION=1)
  target_sources(maya_qwen_hy4_flash PRIVATE src/hy4flash_gguf/gpu_sampler.cu)
  target_compile_definitions(maya_qwen_hy4_flash PUBLIC MAYA_QWEN_HY4_FLASH_GPU_SAMPLER=1)
  add_executable(hy4_flash_layer_major_output_test EXCLUDE_FROM_ALL tests/hy4flash_gguf/layer_major_output_test.cpp)
  target_link_libraries(hy4_flash_layer_major_output_test PRIVATE maya_qwen_hy4_flash CUDA::cudart)
  add_executable(hy4_flash_kv_q8_test EXCLUDE_FROM_ALL tests/hy4flash_gguf/kv_q8_test.cu)
  target_link_libraries(hy4_flash_kv_q8_test PRIVATE maya_qwen_hy4_flash CUDA::cudart)
  add_executable(hy4_flash_gpu_sampler_test EXCLUDE_FROM_ALL tests/hy4flash_gguf/gpu_sampler_test.cpp)
  target_link_libraries(hy4_flash_gpu_sampler_test PRIVATE maya_qwen_hy4_flash)
endif()
if(NOT MAYA_QWEN_ENABLE_HIP AND NOT MAYA_QWEN_HIP_GFX906)
  add_executable(hy4_flash_window_pair_test EXCLUDE_FROM_ALL tests/hy4flash_gguf/window_pair_test.cu)
  target_link_libraries(hy4_flash_window_pair_test PRIVATE maya_qwen_hy4_flash_own CUDA::cudart)
endif()
if(MAYA_QWEN_BUILD_TESTS)
  add_executable(router_sigmoid_parity tests/hy4flash_gguf/router_test.cpp)
  target_include_directories(router_sigmoid_parity PRIVATE ${_maya_qwen_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(router_sigmoid_parity PRIVATE maya_qwen_hy4_flash_own ${_maya_qwen_gpu_runtime_target})
  add_test(NAME router_sigmoid_parity COMMAND router_sigmoid_parity)
  # Strata's own prompt GEMM: float64 oracle of rule E, FORMAT-SPEC golden vectors, bit identity, own dequantisers + DenseGemm (GPU, sm_61+)
  add_executable(hy4_flash_pgemm_test tests/hy4flash_gguf/pgemm_test.cu)
  target_include_directories(hy4_flash_pgemm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
  target_compile_definitions(hy4_flash_pgemm_test PRIVATE MAYA_QWEN_PGEMM_VECTORS="${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors")
  target_link_libraries(hy4_flash_pgemm_test PRIVATE maya_qwen_hy4_flash_own CUDA::cublas ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_pgemm_test COMMAND hy4_flash_pgemm_test)
  set_tests_properties(hy4_flash_pgemm_test PROPERTIES SKIP_RETURN_CODE 77)
  # why rule E: the activation block rules against the exact float64 product on real Q4_K blocks (host only)
  add_executable(hy4_flash_act_rule_accuracy_test tests/hy4flash_gguf/act_rule_accuracy_test.cpp)
  target_include_directories(hy4_flash_act_rule_accuracy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
  target_compile_definitions(hy4_flash_act_rule_accuracy_test PRIVATE MAYA_QWEN_PGEMM_VECTORS="${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors")
  add_test(NAME hy4_flash_act_rule_accuracy_test COMMAND hy4_flash_act_rule_accuracy_test)
  # the device seam (own/device.hpp, own/host_alloc.hpp): needs two GPUs, exits 77 (skipped) with fewer
  add_executable(hy4_flash_device_guard_test tests/hy4flash_gguf/device_guard_test.cu)
  target_include_directories(hy4_flash_device_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
  target_link_libraries(hy4_flash_device_guard_test PRIVATE maya_qwen_hy4_flash_own ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_device_guard_test COMMAND hy4_flash_device_guard_test)
  set_tests_properties(hy4_flash_device_guard_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(hy4_flash_sampler_test tests/hy4flash_gguf/sampler_test.cpp src/hy4flash_gguf/sampler.cpp)
  target_include_directories(hy4_flash_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_sampler_test COMMAND hy4_flash_sampler_test)
  add_executable(hy4_flash_expert_resources_test tests/hy4flash_gguf/expert_resources_test.cpp)
  target_link_libraries(hy4_flash_expert_resources_test PRIVATE maya_qwen_hy4_flash_cpu)
  add_test(NAME hy4_flash_expert_resources_test COMMAND hy4_flash_expert_resources_test)
  add_executable(hy4_flash_cpu_split_fit_test tests/hy4flash_gguf/cpu_split_fit_test.cpp)
  target_include_directories(hy4_flash_cpu_split_fit_test PRIVATE include src/hy4flash_gguf)
  add_test(NAME hy4_flash_cpu_split_fit_test COMMAND hy4_flash_cpu_split_fit_test)
  # the confidence-gated Dfly window: its choices, censored labels and costs (no model, no GPU)
  add_executable(hy4_flash_dfly_policy_test tests/hy4flash_gguf/dfly_policy_test.cpp src/hy4flash_gguf/dfly_policy.cpp)
  target_include_directories(hy4_flash_dfly_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_dfly_policy_test COMMAND hy4_flash_dfly_policy_test)
  # the model's shape from its metadata, on synthetic files (no model, no GPU); --real SHARD reads a real one
  add_executable(hy4_flash_geometry_test tests/hy4flash_gguf/geometry_test.cpp src/hy4flash_gguf/geometry.cpp)
  target_link_libraries(hy4_flash_geometry_test PRIVATE maya_qwen_artifact)
  add_test(NAME hy4_flash_geometry_test COMMAND hy4_flash_geometry_test)
  # index.txt v3 / v4: the columns a wrong version would misread (no model, no GPU)
  add_executable(hy4_flash_pack_index_test tests/hy4flash_gguf/pack_index_test.cpp)
  target_include_directories(hy4_flash_pack_index_test PRIVATE ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_pack_index_test PRIVATE maya_qwen_core maya_qwen_artifact
                        ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_pack_index_test COMMAND hy4_flash_pack_index_test)
  # Strata's own CPU rows and experts against the float64 oracle written from FORMAT-SPEC.md (no ggml, no model, no GPU)
  add_executable(hy4_flash_cpu_experts_test tests/hy4flash_gguf/cpu_experts_test.cpp
                 src/hy4flash_gguf/cpu_experts.cpp)
  target_link_libraries(hy4_flash_cpu_experts_test PRIVATE maya_qwen_hy4_flash_cpu)
  add_test(NAME hy4_flash_cpu_experts_test COMMAND hy4_flash_cpu_experts_test)
  add_executable(hy4_flash_own_rows_test tests/hy4flash_gguf/own_rows_test.cpp)
  target_link_libraries(hy4_flash_own_rows_test PRIVATE maya_qwen_hy4_flash_cpu)
  target_compile_definitions(hy4_flash_own_rows_test PRIVATE
                             MAYA_QWEN_FORMAT_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors")
  add_test(NAME hy4_flash_own_rows_test COMMAND hy4_flash_own_rows_test)
  # speed of one expert through CpuExperts and, per tier, through the row kernels (a measuring program, not a test)
  add_executable(hy4_flash_cpu_expert_bench EXCLUDE_FROM_ALL tests/hy4flash_gguf/cpu_expert_bench.cpp
                 src/hy4flash_gguf/cpu_experts.cpp)
  target_link_libraries(hy4_flash_cpu_expert_bench PRIVATE maya_qwen_hy4_flash_cpu)
  target_compile_definitions(hy4_flash_cpu_expert_bench PRIVATE BENCH_OWN_ROWS=1)
  add_executable(hy4_flash_own_rows_bench EXCLUDE_FROM_ALL tests/hy4flash_gguf/own_rows_bench.cpp)
  target_link_libraries(hy4_flash_own_rows_bench PRIVATE maya_qwen_hy4_flash_cpu)
  add_executable(hy4_flash_engram_hash_test tests/hy4flash_gguf/engram_hash_test.cpp src/hy4flash_gguf/engram.cpp)
  target_include_directories(hy4_flash_engram_hash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_engram_hash_test COMMAND hy4_flash_engram_hash_test)

  add_executable(hy4_flash_rope_test tests/hy4flash_gguf/rope_test.cu src/hy4flash_gguf/attention.cu src/hy4flash_gguf/mat.cu src/hy4flash_gguf/prefill_moe.cu)
  target_include_directories(hy4_flash_rope_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_maya_qwen_gpu_include_directories})
  # maya_qwen_kernels because attention.cu also holds mla_project, which reuses native_mmvq and
  # rms_norm_weighted - the rope kernel alone would not need it.
  target_link_libraries(hy4_flash_rope_test PRIVATE maya_qwen_hy4_flash_own maya_qwen_kernels maya_qwen_warnings
                        ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_rope_test COMMAND hy4_flash_rope_test)

  add_executable(hy4_flash_attention_window_parity tests/hy4flash_gguf/attention_window_parity.cu
                 src/hy4flash_gguf/attention.cu src/hy4flash_gguf/mat.cu src/hy4flash_gguf/prefill_moe.cu)
  target_include_directories(hy4_flash_attention_window_parity PRIVATE ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_attention_window_parity PRIVATE maya_qwen_hy4_flash_own maya_qwen_artifact 
                       maya_qwen_kernels maya_qwen_warnings ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_attention_window_parity COMMAND hy4_flash_attention_window_parity)
  set_tests_properties(hy4_flash_attention_window_parity PROPERTIES SKIP_RETURN_CODE 77)
  # black-box timing / accuracy of the public mla_attention(...) interface (not a ctest: run by hand)
  add_executable(hy4_flash_mla_bench tests/hy4flash_gguf/mla_bench.cu
                 src/hy4flash_gguf/attention.cu src/hy4flash_gguf/mat.cu src/hy4flash_gguf/prefill_moe.cu)
  target_include_directories(hy4_flash_mla_bench PRIVATE ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_mla_bench PRIVATE maya_qwen_hy4_flash_own maya_qwen_artifact
                       maya_qwen_kernels maya_qwen_warnings ${_maya_qwen_gpu_runtime_target})

  # Compare contiguous and scattered expert slots using identical synthetic weights.
  add_executable(hy4_flash_prefill_slot_parity tests/hy4flash_gguf/prefill_slot_parity.cu
                 src/hy4flash_gguf/prefill_moe.cu)
  target_include_directories(hy4_flash_prefill_slot_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_prefill_slot_parity PRIVATE maya_qwen_hy4_flash_own
                        maya_qwen_warnings ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_prefill_slot_parity COMMAND hy4_flash_prefill_slot_parity)

  add_executable(hy4_flash_expert_window_parity tests/hy4flash_gguf/expert_window_parity.cpp)
  target_include_directories(hy4_flash_expert_window_parity PRIVATE ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_expert_window_parity PRIVATE maya_qwen_hy4_flash_own maya_qwen_kernels maya_qwen_artifact ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_expert_window_parity COMMAND hy4_flash_expert_window_parity)
  set_tests_properties(hy4_flash_expert_window_parity PROPERTIES SKIP_RETURN_CODE 77)


  # The Dfly drafter's load-time checks. Needs the drafter and the target (MAYA_QWEN_DFLY_GGUF, MAYA_QWEN_HY4_FLASH_GGUF)
  # and a device; without them it exits 77 and ctest reports it SKIPPED, not passed.
  add_executable(hy4_flash_dfly_load tests/hy4flash_gguf/dfly_load_test.cpp)
  target_include_directories(hy4_flash_dfly_load PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_dfly_load PRIVATE maya_qwen_hy4_flash maya_qwen_artifact ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_dfly_load COMMAND hy4_flash_dfly_load)
  set_tests_properties(hy4_flash_dfly_load PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(hy4_flash_ihc_parity tests/hy4flash_gguf/ihc_parity.cu src/hy4flash_gguf/ihc.cu
                 src/hy4flash_gguf/mat.cu src/hy4flash_gguf/attention.cu src/hy4flash_gguf/prefill_moe.cu)
  target_include_directories(hy4_flash_ihc_parity PRIVATE ${_maya_qwen_gpu_include_directories})
  target_link_libraries(hy4_flash_ihc_parity PRIVATE maya_qwen_hy4_flash_own maya_qwen_kernels maya_qwen_warnings
                        ${_maya_qwen_gpu_runtime_target})
  add_test(NAME hy4_flash_ihc_parity COMMAND hy4_flash_ihc_parity)
  # its hc_pre reference is the unfused path, so the fusion switch must not leak in from the caller
  set_tests_properties(hy4_flash_ihc_parity PROPERTIES ENVIRONMENT "MAYA_QWEN_HY4_FLASH_HC_FUSE=0")

  # the own decode kernels (own_decode.hpp) and the own RMS norm: float64 oracles, golden vectors, bit-identity
  if(NOT MAYA_QWEN_ENABLE_HIP AND NOT MAYA_QWEN_HIP_GFX906)
    add_executable(hy4_flash_decode_test tests/hy4flash_gguf/decode_test.cu)
    target_link_libraries(hy4_flash_decode_test PRIVATE maya_qwen_hy4_flash_own CUDA::cudart)
    add_test(NAME hy4_flash_decode_test COMMAND hy4_flash_decode_test
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors)
    set_tests_properties(hy4_flash_decode_test PROPERTIES SKIP_RETURN_CODE 77)
    # a CPU expert row and a GPU decode row of the same expert are the same float, bit for bit (needs a GPU; exit 77 without)
    add_executable(hy4_flash_cpu_gpu_rows_parity tests/hy4flash_gguf/cpu_gpu_rows_parity.cu)
    target_include_directories(hy4_flash_cpu_gpu_rows_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf)
    target_link_libraries(hy4_flash_cpu_gpu_rows_parity PRIVATE maya_qwen_hy4_flash_own maya_qwen_hy4_flash_cpu CUDA::cudart)
    add_test(NAME hy4_flash_cpu_gpu_rows_parity COMMAND hy4_flash_cpu_gpu_rows_parity)
    set_tests_properties(hy4_flash_cpu_gpu_rows_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(hy4_flash_rms_norm_test tests/hy4flash_gguf/rms_norm_test.cu)
    target_link_libraries(hy4_flash_rms_norm_test PRIVATE maya_qwen_hy4_flash_own CUDA::cudart)
    add_test(NAME hy4_flash_rms_norm_test COMMAND hy4_flash_rms_norm_test)
    set_tests_properties(hy4_flash_rms_norm_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(hy4_flash_decode_bench EXCLUDE_FROM_ALL ../tools/hy4_flash/decode_bench.cu)
    target_link_libraries(hy4_flash_decode_bench PRIVATE maya_qwen_hy4_flash_own maya_qwen_kernels CUDA::cudart)
    foreach(_abl 0 1 2)
      add_executable(hy4_flash_decode_ablate${_abl} EXCLUDE_FROM_ALL ../tools/hy4_flash/decode_ablate.cu)
      target_compile_definitions(hy4_flash_decode_ablate${_abl} PRIVATE DEC_ABLATE=${_abl})
      target_include_directories(hy4_flash_decode_ablate${_abl} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(hy4_flash_decode_ablate${_abl} PRIVATE CUDA::cudart)
    endforeach()
    add_executable(hy4_flash_decode_prof EXCLUDE_FROM_ALL ../tools/hy4_flash/decode_prof.cu)
    target_link_libraries(hy4_flash_decode_prof PRIVATE maya_qwen_hy4_flash_own CUDA::cudart)
    target_compile_options(hy4_flash_decode_prof PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
endif()
