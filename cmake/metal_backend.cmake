# Maya's Metal build (Apple Silicon): maya-metal runs GLM-5.3-Flash through the pinned llama.cpp's ggml with its Metal
# backend.  It needs none of the CUDA/HIP engine and none of the x86 CPU kernels (AVX-512/AVX2, cpuid), so this build
# is its own short list of targets; the top-level CMakeLists.txt returns right after including it.
#
#   -DMAYA_ENABLE_METAL=ON            this build
#   -DMAYA_GGML_DIR=<llama.cpp>       a checkout at the pinned commit (default: fetched)
#   -DMAYA_METAL_TESTS=OFF            leave out the parity tests (the setup does)
#   -DMAYA_METAL_PORTABLE=ON          no -mcpu=native (a build for other Macs)
if(NOT APPLE)
  message(FATAL_ERROR "MAYA_ENABLE_METAL builds for macOS on Apple Silicon")
endif()
enable_language(C OBJC)

option(MAYA_METAL_TESTS "Build maya-metal's parity tests" ON)
option(MAYA_METAL_PORTABLE "Build maya-metal for any Apple Silicon Mac" OFF)
set(MAYA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_METAL ON CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)   # the shaders live inside the binary: nothing to install
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(MAYA_METAL_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
else()
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()

if(MAYA_GGML_DIR)
  set(_maya_llamacpp_dir ${MAYA_GGML_DIR})
else()
  include(FetchContent)
  FetchContent_Declare(maya_llamacpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
    GIT_SHALLOW FALSE)
  FetchContent_GetProperties(maya_llamacpp)
  if(NOT maya_llamacpp_POPULATED)
    FetchContent_Populate(maya_llamacpp)
  endif()
  set(_maya_llamacpp_dir ${maya_llamacpp_SOURCE_DIR})
endif()
# ggml is built from a copy in the build tree with third_party/ggml/metal-sparse-mla.patch applied (ggml_sparse_mla:
# the DSA layers' sparse attention as one Metal kernel; the checkout stays untouched).  The copy is redone when the
# checkout, its ggml.h or the patch changes.  A checkout the patch does not apply to (or no git) builds as it is, and the
# engine keeps its gather + mul_mm attention.
set(_maya_gg ${_maya_llamacpp_dir}/ggml)
set(_maya_mla_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/metal-sparse-mla.patch)
set(_maya_alloc_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/metal-allocator-free-blocks.patch)
set(_maya_mla_copy ${CMAKE_BINARY_DIR}/maya-ggml)
file(SHA256 ${_maya_mla_patch} _maya_mla_patch_sha)
file(SHA256 ${_maya_alloc_patch} _maya_alloc_patch_sha)
file(SHA256 ${_maya_gg}/include/ggml.h _maya_mla_src_sha)
set(_maya_mla_stamp "${_maya_gg}|${_maya_mla_src_sha}|${_maya_mla_patch_sha}|${_maya_alloc_patch_sha}")
set(_maya_mla_done "")
if(EXISTS ${_maya_mla_copy}/.maya-stamp)
  file(READ ${_maya_mla_copy}/.maya-stamp _maya_mla_done)
endif()
set(_maya_mla ON)
if(NOT _maya_mla_done STREQUAL _maya_mla_stamp)
  find_package(Git)
  if(NOT GIT_FOUND)
    message(WARNING "git was not found to apply third_party/ggml/metal-sparse-mla.patch: ggml is built as it is, and the "
                    "DSA layers keep the gather + mul_mm attention")
    set(_maya_mla OFF)
  else()
    file(REMOVE_RECURSE ${_maya_mla_copy})
    file(COPY ${_maya_gg}/ DESTINATION ${_maya_mla_copy})
    # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
    # build tree)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                            ${GIT_EXECUTABLE} apply --ignore-whitespace ${_maya_mla_patch}
                    WORKING_DIRECTORY ${_maya_mla_copy} RESULT_VARIABLE _maya_mla_rc ERROR_VARIABLE _maya_mla_err)
    if(_maya_mla_rc EQUAL 0)
      # The pinned ggml allocator's 256 free ranges can fragment during long
      # Metal prefill and abort at ~92K input tokens. Patch ONLY the copied ggml
      # tree, never the vendored llama.cpp checkout. Fail closed on patch drift.
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_maya_alloc_patch}
                      WORKING_DIRECTORY ${_maya_mla_copy} RESULT_VARIABLE _maya_alloc_rc
                      ERROR_VARIABLE _maya_alloc_err)
      if(NOT _maya_alloc_rc EQUAL 0)
        message(FATAL_ERROR "Metal ggml allocator patch failed against the pinned ggml copy:\n${_maya_alloc_err}")
      endif()
      file(WRITE ${_maya_mla_copy}/.maya-stamp "${_maya_mla_stamp}")
    else()
      message(WARNING "third_party/ggml/metal-sparse-mla.patch (made for the pinned ggml) does not apply to ${_maya_gg} - "
                      "it is built as it is, and the DSA layers keep the gather + mul_mm attention:\n${_maya_mla_err}")
      file(REMOVE_RECURSE ${_maya_mla_copy})
      set(_maya_mla OFF)
    endif()
  endif()
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_maya_mla_patch} ${_maya_alloc_patch} ${_maya_gg}/include/ggml.h)
if(_maya_mla)
  add_subdirectory(${_maya_mla_copy} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
else()
  add_subdirectory(${_maya_gg} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
endif()

# the engine reports Maya's release (VERSION) as its version
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/VERSION _maya_version LIMIT_COUNT 1)
add_library(maya_metal STATIC src/metal/glm_metal.cpp src/metal/glm_metal_load.cpp src/metal/expert_pool.cpp
                              src/metal/glm_metal_dflash.cpp src/metal/spec.cpp src/metal/sampler.cpp
                              src/metal/mm3_metal.cpp src/metal/mm3_metal_load.cpp src/metal/mm3_serve.cpp
                              src/metal/q4_metal.cpp src/metal/q4_metal_load.cpp)
target_include_directories(maya_metal PUBLIC src/metal)
target_compile_definitions(maya_metal PUBLIC MAYA_VERSION="${_maya_version}")
target_link_libraries(maya_metal PUBLIC ggml ggml-base ggml-cpu ggml-metal)
if(_maya_mla)
  target_compile_definitions(maya_metal PRIVATE MAYA_METAL_SPARSE_MLA=1)
endif()

add_executable(maya-metal src/metal/main.cpp src/metal/serve.cpp)
target_link_libraries(maya-metal PRIVATE maya_metal)

add_executable(maya-metal-mm3 src/metal/mm3_main.cpp)
target_link_libraries(maya-metal-mm3 PRIVATE maya_metal)

# Qwen4's vision tower for maya-metal-q4 --mmproj: the CUDA engine's CPU tower (src/qwen4moe/q4_vision.cpp, the
# Qwen3-VL tower in FP32, and q4_mmproj.cpp, which reads the projector file) linked as it is, with the GGUF reader
# and the thread pool it uses.  The sources keep their own licence (src/qwen4moe/LICENSE) and their own float rules
# (no contraction, as cmake/qwen4moe.cmake builds them).
set(_maya_q4v ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen4moe)
add_library(maya_q4_vision STATIC ${_maya_q4v}/q4_vision.cpp ${_maya_q4v}/q4_mmproj.cpp ${_maya_q4v}/q4_gguf.cpp
                                  ${_maya_q4v}/q4_quant.cpp ${_maya_q4v}/q4_threads.cpp ${_maya_q4v}/q4_numa.cpp
                                  ${_maya_q4v}/q4_os.cpp ${_maya_q4v}/q4_fitq.cpp
                                  ${_maya_q4v}/q4_fitq_load.cpp)
target_include_directories(maya_q4_vision PUBLIC ${_maya_q4v})
target_compile_options(maya_q4_vision PRIVATE -fno-fast-math -ffp-contract=off)
find_package(Threads REQUIRED)
target_link_libraries(maya_q4_vision PUBLIC Threads::Threads)

# Qwen4-35B-A3B (src/metal/q4_metal.cpp): the CLI and the serve protocol (q4_serve.cpp); pictures through the CPU
# tower above
add_executable(maya-metal-q4 src/metal/q4_main.cpp src/metal/q4_serve.cpp)
target_link_libraries(maya-metal-q4 PRIVATE maya_metal maya_q4_vision)

if(MAYA_METAL_TESTS)
  enable_testing()
  if(_maya_mla)
    # Pure allocator regression: no model weights or Metal device required.
    add_executable(metal_allocator_free_blocks_test tools/test_metal_alloc_free_blocks.c)
    target_include_directories(metal_allocator_free_blocks_test PRIVATE
      ${_maya_mla_copy}/include ${_maya_mla_copy}/src)
    target_compile_options(metal_allocator_free_blocks_test PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(metal_allocator_free_blocks_test PRIVATE -Wl,-dead_strip)
    add_test(NAME metal_allocator_free_blocks COMMAND metal_allocator_free_blocks_test)
  endif()
  # the CUDA engine's GLM gates (src/core/glm_model_test.cpp, glm_model_big_test.cpp) on maya-metal
  add_executable(metal_model_test src/metal/metal_model_test.cpp)
  target_link_libraries(metal_model_test PRIVATE maya_metal)
  add_executable(metal_sampler_test src/metal/metal_sampler_test.cpp)
  target_link_libraries(metal_sampler_test PRIVATE maya_metal)
  add_test(NAME metal_sampler_test COMMAND metal_sampler_test)
  # the --serve protocol as serve/server.py drives it: PAUSE keeps the state, seeded sampling repeats, spec=1 changes
  # nothing (tools/test_metal_serve.py; Python without numpy)
  find_program(MAYA_SERVE_PYTHON3 python3)
  if(MAYA_SERVE_PYTHON3)
    add_test(NAME metal_serve_test
             COMMAND ${MAYA_SERVE_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_metal_serve.py $<TARGET_FILE:maya-metal>
                     ${CMAKE_CURRENT_SOURCE_DIR}/data/glm5-synth.gguf)
  endif()
  add_test(NAME metal_model_test COMMAND metal_model_test small)
  # MiniMax-M3.1 (src/metal/mm3_metal.cpp): the synthetic fixture is generated into the build tree
  # (tools/mm3_metal_fixture.py needs numpy, like the GLM fixture generators)
  add_executable(metal_mm3_test src/metal/metal_mm3_test.cpp)
  target_link_libraries(metal_mm3_test PRIVATE maya_metal)
  find_program(MAYA_MM3_PYTHON3 python3)
  if(MAYA_MM3_PYTHON3)
    add_test(NAME metal_mm3_gen
             COMMAND ${MAYA_MM3_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/mm3_metal_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf)
    set_tests_properties(metal_mm3_gen PROPERTIES FIXTURES_SETUP metal_mm3_gguf)
    add_test(NAME metal_mm3_test
             COMMAND metal_mm3_test ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf
                     ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf.expected.bin)
    add_test(NAME metal_mm3_test_cpu
             COMMAND metal_mm3_test ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf
                     ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf.expected.bin)
    set_tests_properties(metal_mm3_test_cpu PROPERTIES ENVIRONMENT MAYA_MM3_CPU=1)
    set_tests_properties(metal_mm3_test metal_mm3_test_cpu PROPERTIES FIXTURES_REQUIRED metal_mm3_gguf)
    add_test(NAME metal_mm3_serve_test
             COMMAND ${MAYA_MM3_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_mm3_serve.py $<TARGET_FILE:maya-metal-mm3>
                     ${CMAKE_CURRENT_BINARY_DIR}/minimax-m3-synth.gguf)
    set_tests_properties(metal_mm3_serve_test PROPERTIES FIXTURES_REQUIRED metal_mm3_gguf)
  endif()
  # Qwen4 (src/metal/q4_metal.cpp) against llama.cpp's own dumps (tests/qwen4moe/oracle, written by libllama at
  # c1ba741d).  The tiny qwen4exp GGUFs are generated into the build tree by tools/qwen4/make_tiny_gguf.py (numpy);
  # both are test inputs only (Project Maya Attribution License, LICENSES.md), nothing of them is compiled in.
  #   sparse  4 streams, Gated DeltaNet state 32 (the Metal GDN kernel), QSA keeps 2 pools: the 64-token run prunes
  #   full    PLE on layer 0 (64-bit hash multipliers), every merged tensor, top-k above the context
  #   conv    the published files' layout: BF16 weights and table, PLE on layer 1, QSA keeps 2 pools
  #   split   2 streams and a 16-wide DeltaNet state (the hyper-connection and GDN ops run on the CPU), tied output,
  #           every tensor separate, ratio 8, conv kernel 3
  add_executable(metal_q4_test src/metal/metal_q4_test.cpp)
  target_link_libraries(metal_q4_test PRIVATE maya_metal maya_q4_vision)
  find_program(MAYA_Q4_PYTHON3 python3)
  if(MAYA_Q4_PYTHON3)
    set(_maya_q4_dir ${CMAKE_CURRENT_BINARY_DIR}/q4tiny)
    set(_maya_q4_oracle ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4moe/oracle)
    foreach(_v sparse full conv split)
      add_test(NAME metal_q4_gen_${_v}
               COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen4/make_tiny_gguf.py
                       --out ${_maya_q4_dir} --variant q4tiny-${_v})
      set_tests_properties(metal_q4_gen_${_v} PROPERTIES FIXTURES_SETUP metal_q4_${_v})
      # BF16 weights: ggml-cpu rounds the activations to BF16 before each product and ggml-metal does not, so the
      # conv file's gate is wider (the F32 files measure 4e-7 to 5e-6, conv 3e-3)
      if(_v STREQUAL "conv")
        set(_tol 2e-2)
      else()
        set(_tol 1e-3)
      endif()
      add_test(NAME metal_q4_test_${_v}
               COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-${_v}.gguf ${_maya_q4_oracle}/q4tiny-${_v} --tol ${_tol})
      add_test(NAME metal_q4_test_${_v}_cpu
               COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-${_v}.gguf ${_maya_q4_oracle}/q4tiny-${_v} --tol ${_tol})
      set_tests_properties(metal_q4_test_${_v}_cpu PROPERTIES ENVIRONMENT MAYA_Q4_CPU=1)
      set_tests_properties(metal_q4_test_${_v} metal_q4_test_${_v}_cpu PROPERTIES FIXTURES_REQUIRED metal_q4_${_v})
    endforeach()
    # the pruned selection with one query row per gather, and with F16 K and V caches
    add_test(NAME metal_q4_test_sparse_chunk1
             COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-sparse.gguf ${_maya_q4_oracle}/q4tiny-sparse)
    add_test(NAME metal_q4_test_sparse_kvf16
             COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-sparse.gguf ${_maya_q4_oracle}/q4tiny-sparse)
    set_tests_properties(metal_q4_test_sparse_chunk1 PROPERTIES ENVIRONMENT MAYA_Q4_ATTN_CHUNK=1
                         FIXTURES_REQUIRED metal_q4_sparse)
    set_tests_properties(metal_q4_test_sparse_kvf16 PROPERTIES ENVIRONMENT MAYA_Q4_KV_F16=1
                         FIXTURES_REQUIRED metal_q4_sparse)
    # the QSA pick read-back (Q4Options::keep_qsa_picks, MAYA_Q4_QSA_PICKS): the same logits bits with it on, the
    # picks and the picture's share of them consistent, the log one line a token; sparse and conv drop pools, full
    # keeps every pool
    foreach(_v sparse full conv)
      add_test(NAME metal_q4_qsa_picks_${_v} COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-${_v}.gguf - --qsa-picks 1)
      add_test(NAME metal_q4_qsa_picks_${_v}_cpu
               COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-${_v}.gguf - --qsa-picks 1)
      set_tests_properties(metal_q4_qsa_picks_${_v}_cpu PROPERTIES ENVIRONMENT MAYA_Q4_CPU=1)
      set_tests_properties(metal_q4_qsa_picks_${_v} metal_q4_qsa_picks_${_v}_cpu
                           PROPERTIES FIXTURES_REQUIRED metal_q4_${_v})
    endforeach()
    # the --serve protocol as serve/server.py drives it (tools/test_q4_serve.py; Python without numpy): the
    # conversation cache's reuse against cold reads, seeded sampling, the thinking budget's closes, refused requests
    foreach(_v sparse full conv)
      add_test(NAME metal_q4_serve_test_${_v}
               COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_q4_serve.py
                       $<TARGET_FILE:maya-metal-q4> ${_maya_q4_dir}/q4tiny-${_v}.gguf)
      add_test(NAME metal_q4_serve_test_${_v}_cpu
               COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_q4_serve.py
                       $<TARGET_FILE:maya-metal-q4> ${_maya_q4_dir}/q4tiny-${_v}.gguf --cpu)
      set_tests_properties(metal_q4_serve_test_${_v} metal_q4_serve_test_${_v}_cpu
                           PROPERTIES FIXTURES_REQUIRED metal_q4_${_v})
    endforeach()
    # pictures: a prompt with the nonsquare picture on q4tiny-full against libmtmd's run (tests/qwen4moe/vision/
    # e2e.q4o): libmtmd's rows and the CPU tower's own rows, in slices of 256 and of 5 (pools completed inside and
    # across slices); then GENI through the serve protocol (tools/test_q4_serve_vision.py).  Measured: 7.9e-7 after
    # the picture with libmtmd's rows, 1.3e-4 with the tower's (its F16 GELU table, tests/qwen4moe/vision/README.md)
    set(_maya_q4_vision ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4moe/vision)
    foreach(_ub 256 5)
      add_test(NAME metal_q4_vision_e2e_ub${_ub}
               COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-full.gguf ${_maya_q4_vision} --e2e 1 --ubatch ${_ub}
                       --mmproj ${_maya_q4_vision}/mmproj-q4vis-tiny-f32.gguf --tol 1e-4 --tower-tol 1e-3)
      add_test(NAME metal_q4_vision_e2e_ub${_ub}_cpu
               COMMAND metal_q4_test ${_maya_q4_dir}/q4tiny-full.gguf ${_maya_q4_vision} --e2e 1 --ubatch ${_ub}
                       --mmproj ${_maya_q4_vision}/mmproj-q4vis-tiny-f32.gguf --tol 1e-4 --tower-tol 1e-3)
      set_tests_properties(metal_q4_vision_e2e_ub${_ub}_cpu PROPERTIES ENVIRONMENT MAYA_Q4_CPU=1)
      set_tests_properties(metal_q4_vision_e2e_ub${_ub} metal_q4_vision_e2e_ub${_ub}_cpu
                           PROPERTIES FIXTURES_REQUIRED metal_q4_full)
    endforeach()
    add_test(NAME metal_q4_serve_vision_test
             COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_q4_serve_vision.py
                     $<TARGET_FILE:maya-metal-q4> ${_maya_q4_dir}/q4tiny-full.gguf ${_maya_q4_vision})
    add_test(NAME metal_q4_serve_vision_test_cpu
             COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_q4_serve_vision.py
                     $<TARGET_FILE:maya-metal-q4> ${_maya_q4_dir}/q4tiny-full.gguf ${_maya_q4_vision} --cpu)
    set_tests_properties(metal_q4_serve_vision_test metal_q4_serve_vision_test_cpu
                         PROPERTIES FIXTURES_REQUIRED metal_q4_full)
    # quantized weights: llama-quantize copies of wide (F32 source) and conv (BF16 source) against their dumps, 3 probe
    # rows each.  Registered only with -DMAYA_Q4_LLAMA_QUANTIZE=<llama-quantize built from the pinned llama.cpp>.
    # A dump applies to the manifest's bytes only, so cmake/metal_q4_quant.cmake compares the sha256 first and a file
    # with other bytes is reported as skipped.  On arm64 the Q8_0 files have the manifest's bytes from any build, and
    # wide-Q6_K only from a llama-quantize built with -ffp-contract=off.  conv-Q6_K has no gate: the pinned
    # llama-quantize gives it 5 Q8_0 tensors, the manifest's file has 8.
    # Measured on Metal: 1.0e-2 (wide-Q8_0), 9.0e-3 (conv-Q8_0), 1.7e-2 (wide-Q6_K); the gates are ten times that.
    # llama.cpp's own quantized dumps are 1.8e-2 (Q8_0) and 4.8e-2 (Q6_K) away from its F32 dump of wide, so a gate
    # of this width covers a wrong decode of a block and the argmax, and no error below the quantization effect.
    set(MAYA_Q4_LLAMA_QUANTIZE "" CACHE FILEPATH
        "llama-quantize built from the pinned llama.cpp (empty: no quantized Qwen4 parity tests)")
    if(MAYA_Q4_LLAMA_QUANTIZE)
      set(_maya_q4_qdir ${_maya_q4_dir}/quant)
      add_test(NAME metal_q4_gen_quant
               COMMAND ${MAYA_Q4_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen4/make_tiny_gguf.py
                       --out ${_maya_q4_qdir} --variant q4tiny-wide --quantize
                       --llama-quantize ${MAYA_Q4_LLAMA_QUANTIZE})
      set_tests_properties(metal_q4_gen_quant PROPERTIES FIXTURES_SETUP metal_q4_quant)
      foreach(_q wide-Q8_0 conv-Q8_0 wide-Q6_K)
        if(_q MATCHES "Q6_K")
          set(_tol 2e-1)
        else()
          set(_tol 1e-1)
        endif()
        foreach(_be "" "_cpu")
          add_test(NAME metal_q4_test_${_q}${_be}
                   COMMAND ${CMAKE_COMMAND} -DTEST=$<TARGET_FILE:metal_q4_test>
                           -DFILE=${_maya_q4_qdir}/q4tiny-${_q}.gguf -DORACLE=${_maya_q4_oracle}/q4tiny-${_q}
                           -DMANIFEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4moe/tiny_manifest.json -DTOL=${_tol}
                           -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/metal_q4_quant.cmake)
          set_tests_properties(metal_q4_test_${_q}${_be} PROPERTIES FIXTURES_REQUIRED metal_q4_quant
                               SKIP_REGULAR_EXPRESSION "Q4_QUANT_SKIP")
        endforeach()
        set_tests_properties(metal_q4_test_${_q}_cpu PROPERTIES ENVIRONMENT MAYA_Q4_CPU=1)
      endforeach()
      # the quantized kernels apart from the reference's rounding, and apart from the manifest's bytes: each quantized
      # file against a copy with the same weights dequantized to F32 (llama-quantize --allow-requantize), both on
      # Metal.  One token a forward (ggml-metal's matvec kernels) measures 2.7e-7 to 3.2e-7; one slice of 40 tokens
      # (mul_mm, tiles in half precision) 5.6e-4 to 6.3e-4.  A router that picks another expert at one position is a
      # discrete change, so the gate is on the positions before the first such change (wide-Q6_K: position 26).
      # ggml-cpu is left out: it converts the activations to Q8_0 or Q8_K before a product with a quantized weight,
      # and a quantized file is 1e-2 to 2.3e-2 away from its own F32 copy there.
      foreach(_q wide-Q8_0 conv-Q8_0 wide-Q6_K conv-Q6_K)
        string(REGEX REPLACE "-.*" "" _base ${_q})
        add_test(NAME metal_q4_gen_f32copy_${_q}
                 COMMAND ${MAYA_Q4_LLAMA_QUANTIZE} --allow-requantize ${_maya_q4_qdir}/q4tiny-${_q}.gguf
                         ${_maya_q4_qdir}/q4tiny-${_q}-F32.gguf F32 2)
        set_tests_properties(metal_q4_gen_f32copy_${_q} PROPERTIES FIXTURES_REQUIRED metal_q4_quant
                             FIXTURES_SETUP metal_q4_f32copy_${_q})
        add_test(NAME metal_q4_test_${_q}_f32copy
                 COMMAND metal_q4_test ${_maya_q4_qdir}/q4tiny-${_q}.gguf ${_maya_q4_oracle}/q4tiny-${_base}
                         --against ${_maya_q4_qdir}/q4tiny-${_q}-F32.gguf --tol 5e-3 --decode-tol 1e-5)
        set_tests_properties(metal_q4_test_${_q}_f32copy PROPERTIES FIXTURES_REQUIRED metal_q4_f32copy_${_q})
      endforeach()
    endif()
  endif()
  # the same gates on ggml-cpu (the oracle backend), and with the expert pool at its floor and small slices
  add_test(NAME metal_model_test_cpu COMMAND metal_model_test small)
  add_test(NAME metal_model_test_evict COMMAND metal_model_test small)
  set_tests_properties(metal_model_test_cpu PROPERTIES ENVIRONMENT MAYA_METAL_CPU=1)
  set_tests_properties(metal_model_test_evict PROPERTIES
                       ENVIRONMENT "MAYA_METAL_POOL_SLOTS=1;MAYA_METAL_UBATCH=3;MAYA_METAL_ATTN_CHUNK=2")
  # verify windows (speculative decoding): partly wrong drafts must decode exactly as plain decoding does
  add_test(NAME metal_model_window COMMAND metal_model_test window data/glm5-synth.gguf 40)
  # a 2048-token slice gathered 4 tokens a chunk: the graph outgrows any fixed budget (--ubatch 2048 aborted)
  add_test(NAME metal_model_big_slice COMMAND metal_model_test prefill data/glm5-synth.gguf 2048)
  set_tests_properties(metal_model_big_slice PROPERTIES ENVIRONMENT "MAYA_METAL_UBATCH=2048;MAYA_METAL_ATTN_CHUNK=4")
  set_tests_properties(metal_model_test metal_model_test_cpu metal_model_test_evict metal_model_window
                       metal_model_big_slice PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # the 45-layer fixture: its 1.2 GB GGUF is generated into the build tree (tools/glm_big_fixture.py needs numpy)
  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    add_test(NAME metal_model_big_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_big_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(metal_model_big_gen PROPERTIES FIXTURES_SETUP metal_big_gguf)
    add_test(NAME metal_model_big_test COMMAND metal_model_test big ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    add_test(NAME metal_model_big_test_evict
             COMMAND metal_model_test big ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(metal_model_big_test_evict PROPERTIES
                         ENVIRONMENT "MAYA_METAL_POOL_SLOTS=1;MAYA_METAL_UBATCH=64")
    add_test(NAME metal_model_big_window COMMAND metal_model_test window ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf 48)
    add_test(NAME metal_model_big_window_evict
             COMMAND metal_model_test window ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf 48)
    set_tests_properties(metal_model_big_window_evict PROPERTIES ENVIRONMENT "MAYA_METAL_POOL_SLOTS=1")
    # MTP drafting (the NextN block, tools/glm_mtp_fixture.py adds one to the fixtures) decodes as plain decoding does
    add_test(NAME metal_mtp_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_mtp_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-mtp-small.gguf)
    add_test(NAME metal_mtp_big_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_mtp_fixture.py --big
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-mtp-big.gguf)
    set_tests_properties(metal_mtp_gen metal_mtp_big_gen PROPERTIES FIXTURES_SETUP metal_mtp_gguf)
    add_test(NAME metal_model_mtp COMMAND metal_model_test mtp ${CMAKE_CURRENT_BINARY_DIR}/glm5-mtp-small.gguf 40)
    add_test(NAME metal_model_big_mtp COMMAND metal_model_test mtp ${CMAKE_CURRENT_BINARY_DIR}/glm5-mtp-big.gguf 48)
    add_test(NAME metal_model_big_mtp_evict COMMAND metal_model_test mtp ${CMAKE_CURRENT_BINARY_DIR}/glm5-mtp-big.gguf 48)
    set_tests_properties(metal_model_big_mtp_evict PROPERTIES ENVIRONMENT "MAYA_METAL_POOL_SLOTS=1")
    # DFlash2 drafting (tools/glm_dflash_fixture.py: a drafter for the 45-layer fixture, its KV ring wrapping)
    add_test(NAME metal_dflash_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_dflash_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-dflash-drafter.gguf)
    set_tests_properties(metal_dflash_gen PROPERTIES FIXTURES_SETUP metal_mtp_gguf)
    add_test(NAME metal_model_big_dflash COMMAND metal_model_test dflash ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf
                                                 ${CMAKE_CURRENT_BINARY_DIR}/glm5-dflash-drafter.gguf 120)
    # quantized experts (Q8_0): a 512-token prompt slice takes ggml-metal's matrix-matrix expert kernel (at most 1024
    # experts a tensor), all resident and with a small pool
    add_test(NAME metal_q8_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_mtp_fixture.py --big --no-nextn --q8-experts
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-q8.gguf)
    set_tests_properties(metal_q8_gen PROPERTIES FIXTURES_SETUP metal_mtp_gguf)
    add_test(NAME metal_model_big_prefill COMMAND metal_model_test prefill ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-q8.gguf 512)
    add_test(NAME metal_model_big_prefill_evict
             COMMAND metal_model_test prefill ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-q8.gguf 512)
    set_tests_properties(metal_model_big_prefill_evict PROPERTIES ENVIRONMENT "MAYA_METAL_POOL_SLOTS=1")
    # 16 heads: the DSA products take ggml-metal's mul_mm (dsa_mm), the gathers padded and not, tails of 1-4 tokens
    add_test(NAME metal_wide_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_mtp_fixture.py --wide --no-nextn
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-wide.gguf)
    add_test(NAME metal_wide512_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_mtp_fixture.py --wide 512 --no-nextn
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-wide512.gguf)
    set_tests_properties(metal_wide_gen metal_wide512_gen PROPERTIES FIXTURES_SETUP metal_mtp_gguf)
    add_test(NAME metal_model_wide_prefill COMMAND metal_model_test prefill ${CMAKE_CURRENT_BINARY_DIR}/glm5-wide.gguf 300)
    # (the 512-wide latent: ggml_sparse_mla's D=512 kernel, the engine's own latent width)
    add_test(NAME metal_model_wide512_prefill
             COMMAND metal_model_test prefill ${CMAKE_CURRENT_BINARY_DIR}/glm5-wide512.gguf 300)
    # the same with the latent kept F32 (--kv-f32): ggml_sparse_mla's F32 kernel
    add_test(NAME metal_model_wide512_prefill_f32
             COMMAND metal_model_test prefill ${CMAKE_CURRENT_BINARY_DIR}/glm5-wide512.gguf 300)
    set_tests_properties(metal_model_wide512_prefill_f32 PROPERTIES ENVIRONMENT "MAYA_METAL_ATTN_CHUNK=5;MAYA_METAL_KV_F32=1"
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} FIXTURES_REQUIRED metal_mtp_gguf)
    set_tests_properties(metal_model_wide_prefill metal_model_wide512_prefill PROPERTIES ENVIRONMENT "MAYA_METAL_ATTN_CHUNK=5"
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} FIXTURES_REQUIRED metal_mtp_gguf)
    set_tests_properties(metal_model_big_prefill metal_model_big_prefill_evict PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} FIXTURES_REQUIRED metal_mtp_gguf TIMEOUT 3600)
    set_tests_properties(metal_model_mtp metal_model_big_mtp metal_model_big_mtp_evict PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} FIXTURES_REQUIRED metal_mtp_gguf TIMEOUT 3600)
    set_tests_properties(metal_model_big_dflash PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                         FIXTURES_REQUIRED "metal_big_gguf;metal_mtp_gguf" TIMEOUT 3600)
    set_tests_properties(metal_model_big_test metal_model_big_test_evict metal_model_big_window metal_model_big_window_evict PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} FIXTURES_REQUIRED metal_big_gguf TIMEOUT 3600)
  endif()
endif()
