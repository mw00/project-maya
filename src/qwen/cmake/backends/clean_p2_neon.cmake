# The clean-room round (P2), packet P-8: unit tests of the NEON tier (arm/dot_neon.cpp, arm/arm_act.inc).
# arm64 only; they link maya_qwen_quant, so they test whatever tier files the build has.
if(MAYA_QWEN_BUILD_TESTS AND NOT MAYA_QWEN_CPU_X86 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_cp2_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/clean_p2)
  # the four optimised dots against their in-TU oracles, bit for bit (1.2 million random rows each, edge rows included), and the dispatcher's pick
  add_executable(neon_dot_cmp ${_cp2_dir}/neon_dot_cmp.cpp)
  target_include_directories(neon_dot_cmp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(neon_dot_cmp PRIVATE maya_qwen_quant)
  add_test(NAME neon_dot_cmp COMMAND neon_dot_cmp)
  add_test(NAME neon_dot_cmp_nonfinite COMMAND neon_dot_cmp 300000 --nonfinite)
  # the activation quantisers against a scalar model of the spec (Q8_0, Q8_1) and quantize_q8_K_ref (Q8_K)
  add_executable(neon_act_test ${_cp2_dir}/neon_act_test.cpp)
  target_include_directories(neon_act_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(neon_act_test PRIVATE maya_qwen_quant)
  add_test(NAME neon_act_test COMMAND neon_act_test)
  # speed of oracle vs optimised kernel (interleaved rounds); not a test
  add_executable(neon_dot_bench ${_cp2_dir}/neon_dot_bench.cpp)
  target_link_libraries(neon_dot_bench PRIVATE maya_qwen_quant)
  set_tests_properties(neon_dot_cmp neon_dot_cmp_nonfinite PROPERTIES TIMEOUT 600)
endif()
