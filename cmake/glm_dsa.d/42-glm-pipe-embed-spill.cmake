# glm-dsa L1-4: the pipelined verify window's part seam on a plain (hc 1) pack.  CPU only, no GPU and no pack
# weights: the 744B arena arithmetic (the 4E write's row set over the first carried layer's latent cache, the hc 4
# arena where the write stays inside the residual pair) and the stage matrix on the CPU twins (where the spill first
# changes a selection, and that everything below the write stays bit-identical).
if(MAYA_BUILD_TESTS)
  enable_testing()
  add_executable(glm_pipe_embed_spill_test tests/glm_dsa/glm_pipe_embed_spill_test.cpp
                 src/core/glm_state_layout.cpp src/core/glm_state_bind.cpp
                 src/core/glm_dsa_cpu_fast_twin.cpp src/core/glm_dsa_cpu_volta_twin.cpp)
  target_include_directories(glm_pipe_embed_spill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                            ${CMAKE_CURRENT_SOURCE_DIR}/src/core ${_maya_gpu_include_directories})
  if(MAYA_ENABLE_HIP)   # hip_compat's cuda_runtime.h (via glm_model.hpp) needs the HIP headers
    target_link_libraries(glm_pipe_embed_spill_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glm_pipe_embed_spill_test COMMAND glm_pipe_embed_spill_test)
endif()
