# The verify window's commit when a request stops inside it (decode_dflash, decode_spec_pipe): the rows kept, the
# token left to read (last_tok_) and no pick of the round's last token (CPU, plain C++: the loop's rule as a model).

if(MAYA_BUILD_TESTS)
  enable_testing()
  add_executable(glm_verify_commit_test tests/glm_dsa/glm_verify_commit_test.cpp)
  target_include_directories(glm_verify_commit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME glm_verify_commit_test COMMAND glm_verify_commit_test)
endif()
