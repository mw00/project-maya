# Project Maya - qwen4moe
#
# Build of maya-qwen4moe, the Qwen4 MoE engine (src/qwen4moe). Included by the top-level CMakeLists.txt, or by
# tests/qwen4moe/CMakeLists.txt for a quick standalone build of the engine and its tests:
#   cmake -S tests/qwen4moe -B build-q4 -G Ninja && cmake --build build-q4 && ctest --test-dir build-q4
#
# The engine is self-contained: it links no other Maya library and includes no header from outside src/qwen4moe
# (tools/check_qwen4moe_clean.py checks this file too). GPU backends follow the top-level switches:
#   MAYA_ENABLE_CUDA  NVIDIA (CUDA)        -> q4_gpu built from src/qwen4moe/gpu/*.cu
#   MAYA_ENABLE_HIP   AMD (HIP/ROCm)       -> the same sources compiled as HIP (src/qwen4moe/gpu/q4_hip.h maps the names)
#   MAYA_ENABLE_SYCL  Intel (SYCL/oneAPI)  -> q4_sycl built from src/qwen4moe/sycl/*.cpp

option(MAYA_QWEN4MOE "Build maya-qwen4moe (the Qwen4 MoE engine)" ON)

if(MAYA_QWEN4MOE)
  get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(_q4_src "${_q4_root}/src/qwen4moe")

  find_package(Threads REQUIRED)

  # engine core: every .cpp directly in src/qwen4moe except the program's entry point
  file(GLOB _q4_core_sources CONFIGURE_DEPENDS "${_q4_src}/*.cpp")
  list(REMOVE_ITEM _q4_core_sources "${_q4_src}/q4_main.cpp")
  add_library(q4_core STATIC ${_q4_core_sources})
  target_include_directories(q4_core PUBLIC "${_q4_src}")
  target_compile_features(q4_core PUBLIC cxx_std_17)
  # the engine is C++17 whatever standard the including project asks for (a later feature fails here, not on a
  # C++17-only toolchain); the tests below may build as C++20
  set_target_properties(q4_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  target_link_libraries(q4_core PUBLIC Threads::Threads)
  if(MSVC)
    target_compile_options(q4_core PRIVATE /W4 /permissive- /utf-8)
    target_compile_definitions(q4_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  else()
    # -ffp-contract=off: no fused a*b+c, so the CPU reference rounds like the specification (bit-exact decoders,
    # the same results on x86 and ARM)
    target_compile_options(q4_core PRIVATE -Wall -Wextra -ffp-contract=off)
  endif()

  set(_q4_backend_libs "")

  # NVIDIA and AMD: one set of kernel sources, compiled by nvcc or by hipcc
  file(GLOB _q4_gpu_sources CONFIGURE_DEPENDS "${_q4_src}/gpu/*.cu")
  if(_q4_gpu_sources AND MAYA_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(q4_gpu STATIC ${_q4_gpu_sources})
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_CUDA=1)
    target_link_libraries(q4_gpu PUBLIC CUDA::cudart)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
      set_target_properties(q4_gpu PROPERTIES CUDA_ARCHITECTURES "70;75;80;86;89;90")
    endif()
    list(APPEND _q4_backend_libs q4_gpu)
  elseif(_q4_gpu_sources AND MAYA_ENABLE_HIP)
    enable_language(HIP)
    find_package(hip REQUIRED)
    set_source_files_properties(${_q4_gpu_sources} PROPERTIES LANGUAGE HIP)
    add_library(q4_gpu STATIC ${_q4_gpu_sources})
    target_include_directories(q4_gpu PUBLIC "${_q4_src}" "${_q4_src}/gpu")
    target_compile_definitions(q4_gpu PUBLIC Q4_WITH_HIP=1)
    target_link_libraries(q4_gpu PUBLIC hip::host)
    list(APPEND _q4_backend_libs q4_gpu)
  endif()

  # Intel: SYCL kernels built with icpx -fsycl
  file(GLOB _q4_sycl_sources CONFIGURE_DEPENDS "${_q4_src}/sycl/*.cpp")
  if(_q4_sycl_sources AND MAYA_ENABLE_SYCL)
    add_library(q4_sycl STATIC ${_q4_sycl_sources})
    target_include_directories(q4_sycl PUBLIC "${_q4_src}" "${_q4_src}/sycl")
    target_compile_definitions(q4_sycl PUBLIC Q4_WITH_SYCL=1)
    target_compile_options(q4_sycl PRIVATE -fsycl)
    target_link_options(q4_sycl PUBLIC -fsycl)
    list(APPEND _q4_backend_libs q4_sycl)
  endif()

  if(EXISTS "${_q4_src}/q4_main.cpp")
    add_executable(maya-qwen4moe "${_q4_src}/q4_main.cpp")
    target_link_libraries(maya-qwen4moe PRIVATE ${_q4_backend_libs} q4_core)
    set_target_properties(maya-qwen4moe PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
      target_compile_options(maya-qwen4moe PRIVATE /utf-8)
    endif()
  endif()

  # tests: one executable per tests/qwen4moe/test_*.cpp, registered with CTest
  if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
    file(GLOB _q4_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/test_*.cpp")
    foreach(_t ${_q4_tests})
      get_filename_component(_n "${_t}" NAME_WE)
      add_executable(q4_${_n} "${_t}")
      target_include_directories(q4_${_n} PRIVATE "${_q4_root}/tests/qwen4moe")
      target_link_libraries(q4_${_n} PRIVATE ${_q4_backend_libs} q4_core)
      add_test(NAME q4_${_n} COMMAND q4_${_n} WORKING_DIRECTORY "${_q4_root}")
    endforeach()
    # the llama.cpp oracle test reads the dumps and the tiny models by absolute path, whatever the working directory
    if(TARGET q4_test_oracle)
      target_compile_definitions(q4_test_oracle PRIVATE Q4_ORACLE_DIR="${_q4_root}/tests/qwen4moe/oracle"
                                                        Q4_MODEL_DIR="${_q4_root}/bench/qwen4moe")
    endif()
  endif()
endif()
