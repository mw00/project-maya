# engine/src/glimmer/CMakeLists.txt - Muse-Glimmer 1.5 GGUF + DFlash-2 CUDA engine
if(NOT STRATA_ENABLE_CUDA)
  return()
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_engine.cu
  glimmer_v70.cu
  glimmer_tiles70.cu
  ${CMAKE_SOURCE_DIR}/src/kernels/cuda/cvec.cu
  glimmer_vision.cpp
  glimmer_vision_gpu.cu
  nc_kquant_kernels.cu
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/iq_kernels.cu
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/native_mmvq.cu
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/dense_i8_tc.cu
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/rdna_mmvq.cu
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/nvfp4_decode_sm120_absent.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_kernels/pdl_stub.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_artifact/dequant.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_artifact/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_artifact/strata_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_artifact/dequant.cpp
  ${CMAKE_SOURCE_DIR}/src/strata_artifact/gguf_reader.cpp
)
target_include_directories(strata-glimmer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party/ggml
  ${CMAKE_SOURCE_DIR}/include/strata/kernels
  ${CMAKE_SOURCE_DIR}/src/strata_kernels
)
target_compile_definitions(strata-glimmer PRIVATE STRATA_VERIFY_MAX_T=8)
target_compile_definitions(strata-glimmer PRIVATE STRATA_GGUF_MAIN_DISABLED=1)
target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
if(MSVC)
  set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()
target_link_libraries(strata-glimmer PRIVATE
  strata_quant
  strata_zstd_dec
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
