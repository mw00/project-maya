# cmake/nb43.cmake - Dedicated Nanbeige4.3-3B Looped Transformer CUDA engine (maya-nb43).
#
# Supports two build modes:
#   1. Standalone fast build: -DMAYA_NB43_ONLY=ON -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a
#      Compiles only maya-nb43 (src/nb43 + src/kernels/cuda/glm_fast.cu + src/core/glm_dflash.cu + stubs).
#   2. Full Maya CUDA build: included from top-level CMakeLists.txt when MAYA_ENABLE_CUDA=ON and MAYA_NB43=ON.

option(MAYA_NB43 "Build maya-nb43 (Nanbeige4.3-3B Looped Transformer + DFlash2 CUDA engine)" ON)

if(MAYA_NB43_ONLY AND NOT MAYA_ENABLE_CUDA)
  set(MAYA_ENABLE_CUDA ON CACHE BOOL "Build the CUDA targets (Phase 2+)" FORCE)
endif()

if(MAYA_NB43 AND MAYA_ENABLE_CUDA)
  if(NOT CMAKE_CUDA_COMPILER_LOADED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
  endif()

  find_package(Threads REQUIRED)

  set(_nb43_sources
    src/nb43/nb43_blackwell.cu
    src/nb43/nb43_kernels.cu
    src/nb43/nb43_engine.cu
    src/nb43/nb43_main.cu
  )

  if(MAYA_NB43_ONLY)
    list(APPEND _nb43_sources
      src/kernels/cuda/glm_fast.cu
      src/core/glm_dflash.cu
      src/nb43/nb43_stubs.cpp
    )
  endif()

  add_executable(maya-nb43 ${_nb43_sources})

  target_include_directories(maya-nb43 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nb43
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
  )

  set_target_properties(maya-nb43 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
  )

  if(WIN32)
    target_compile_definitions(maya-nb43 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()

  if(MAYA_NB43_ONLY)
    target_compile_definitions(maya-nb43 PRIVATE MAYA_DFLASH_STANDALONE=1)
    if(WIN32)
      target_link_libraries(maya-nb43 PRIVATE CUDA::cudart_static Threads::Threads)
    else()
      target_link_libraries(maya-nb43 PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
    endif()
  else()
    if(TARGET maya_engine)
      target_link_libraries(maya-nb43 PRIVATE maya_engine Threads::Threads)
      if(NOT WIN32)
        target_link_libraries(maya-nb43 PRIVATE ${CMAKE_DL_LIBS})
      endif()
    else()
      if(WIN32)
        target_link_libraries(maya-nb43 PRIVATE CUDA::cudart_static Threads::Threads)
      else()
        target_link_libraries(maya-nb43 PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
      endif()
    endif()
  endif()

  if(MSVC)
    target_compile_options(maya-nb43 PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /O2>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=/utf-8,/W3,/wd4244,/wd4267,/wd4100,/wd4505>
    )
  else()
    target_compile_options(maya-nb43 PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
  endif()

  message(STATUS "Maya: maya-nb43 enabled (arch=${CMAKE_CUDA_ARCHITECTURES}, standalone=${MAYA_NB43_ONLY})")
endif()
