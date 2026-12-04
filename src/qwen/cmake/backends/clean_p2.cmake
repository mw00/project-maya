# The clean-room round (P2): unit tests of the rewritten pieces, built from the spec vectors in tests/data/clean_p2.
# Every test here is CPU-only and needs no model.
if(MAYA_QWEN_BUILD_TESTS)
  set(_cp2_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/clean_p2)
  set(_cp2_data ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/clean_p2)

  function(maya_qwen_clean_p2_test name)
    add_executable(${name} ${ARGN})
    target_compile_features(${name} PRIVATE cxx_std_20)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_cp2_dir})
    target_compile_definitions(${name} PRIVATE MAYA_QWEN_CLEAN_P2_DATA="${_cp2_data}")
    if(NOT MSVC)
      target_compile_options(${name} PRIVATE -ffp-contract=off)
    else()
      target_compile_options(${name} PRIVATE /fp:precise)
    endif()
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  # P-3: artifact/dequant.hpp
  maya_qwen_clean_p2_test(dequant_vectors_test ${_cp2_dir}/dequant_vectors_test.cpp)
  # P-2: kernels/rope_yarn_math.hpp
  maya_qwen_clean_p2_test(rope_yarn_golden_test ${_cp2_dir}/rope_yarn_golden_test.cpp)
  # P-1: hip_compat/dp4a_rdna1.hpp, host emulation of the RDNA1 form
  if(NOT MSVC)   # the host emulation uses GNU inline asm
  maya_qwen_clean_p2_test(dp4a_rdna1_host_test ${_cp2_dir}/dp4a_rdna1_host_test.cpp)
  endif()
  # P-5: src/kernels/cpu/expert_oracle_parts.hpp
  maya_qwen_clean_p2_test(expert_oracle_parts_test ${_cp2_dir}/expert_oracle_parts_test.cpp)
  # P-7: the x86 tier (dot_avx2.cpp, act_avx512.cpp, kq_dots_avx2): against the plain / Avx2 kernels of the quant layer, bit for bit.  maya_qwen_quant is created
  # later in CMakeLists.txt, so the registration is deferred to the end of the directory scope.
  function(maya_qwen_clean_p2_quant_tests)
  if(TARGET maya_qwen_quant AND MAYA_QWEN_CPU_X86)
      maya_qwen_clean_p2_test(dot_avx2_verify ${_cp2_dir}/dot_avx2_verify.cpp)
      target_include_directories(dot_avx2_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/quant)
      target_link_libraries(dot_avx2_verify PRIVATE maya_qwen_quant)
      set_tests_properties(dot_avx2_verify PROPERTIES ENVIRONMENT "MAYA_QWEN_FORMAT_TABLES=${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/format_tables" TIMEOUT 600)
      maya_qwen_clean_p2_test(act_avx512_verify ${_cp2_dir}/act_avx512_verify.cpp)
      target_include_directories(act_avx512_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/quant)
      target_link_libraries(act_avx512_verify PRIVATE maya_qwen_quant)
      set_tests_properties(act_avx512_verify PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)   # needs an AVX-512 CPU: 77 = skipped
      maya_qwen_clean_p2_test(kq_dots_avx2_test ${_cp2_dir}/kq_dots_avx2_test.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/kq_dots_avx2.cpp)
      target_include_directories(kq_dots_avx2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/quant ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(kq_dots_avx2_test PRIVATE maya_qwen_quant)
      if(MSVC)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/kq_dots_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      else()
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/kq_dots_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
      endif()
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL maya_qwen_clean_p2_quant_tests)
endif()
