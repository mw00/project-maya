# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
# Project Maya - glimmer
#
# Build of maya-glimmer, the Muse Glimmer 1.5 30B engine (src/glimmer).
#
# The engine is the Maya stdio-protocol front over llama.cpp's muse-glimmer graph: the model runs in llama.cpp's
# libraries (ggml + llama), built from the checkout setup keeps in third_party/llama.cpp (the pinned commit).
# Build them once into build-glimmer-llama/ (or any folder) and point this build at it with
#   -DMAYA_GLIMMER_LLAMA_DIR=<that folder>
# (tools/glimmer/build_llama.py does the configure+build; see docs/MUSE-GLIMMER.md). Without it the target is
# skipped and the rest of Maya builds as before.

option(MAYA_GLIMMER "Build maya-glimmer (the Muse Glimmer engine)" ON)
set(MAYA_GLIMMER_LLAMA_DIR "" CACHE PATH "llama.cpp build folder with llama + ggml libraries (empty: build-glimmer-llama if it exists)")

if(MAYA_GLIMMER)
  get_filename_component(_gl_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(_gl_src "${_gl_root}/src/glimmer")
  set(_gl_llama "${MAYA_GLIMMER_LLAMA_DIR}")
  if(NOT _gl_llama AND EXISTS "${_gl_root}/build-glimmer-llama/src/llama.lib")
    set(_gl_llama "${_gl_root}/build-glimmer-llama")
  endif()
  if(NOT _gl_llama AND EXISTS "${_gl_root}/build-glimmer-llama/src/llama")
    set(_gl_llama "${_gl_root}/build-glimmer-llama")
  endif()

  if(NOT _gl_llama)
    message(STATUS "maya-glimmer: skipped - no llama.cpp build (set MAYA_GLIMMER_LLAMA_DIR; see docs/MUSE-GLIMMER.md)")
  else()
    # the import/library files a llama.cpp build carries (Windows: src\llama.lib, bin\*.dll; Linux: src/libllama.so)
    find_library(GL_LLAMA_LIB llama HINTS "${_gl_llama}/src" "${_gl_llama}/bin" "${_gl_llama}/lib" NO_DEFAULT_PATH)
    if(NOT GL_LLAMA_LIB)
      message(STATUS "maya-glimmer: skipped - no llama library under ${_gl_llama}")
    else()
      find_package(Git QUIET)
      set(GL_VERSION "0.1.0-dev")
      if(GIT_EXECUTABLE)
        execute_process(COMMAND "${GIT_EXECUTABLE}" describe --tags --always --dirty
                        WORKING_DIRECTORY "${_gl_src}" RESULT_VARIABLE _gl_git_rc
                        OUTPUT_VARIABLE _gl_git_describe OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_gl_git_rc EQUAL 0 AND _gl_git_describe)
          set(GL_VERSION "0.1.0-dev+${_gl_git_describe}")
        endif()
      endif()
      string(REPLACE "\"" "" GL_VERSION "${GL_VERSION}")
      string(REPLACE "\\" "" GL_VERSION "${GL_VERSION}")

      add_executable(maya-glimmer "${_gl_src}/glimmer_main.cpp")
      target_compile_definitions(maya-glimmer PRIVATE GLIMMER_VERSION="${GL_VERSION}")
      target_compile_features(maya-glimmer PRIVATE cxx_std_17)
      set_target_properties(maya-glimmer PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
      target_include_directories(maya-glimmer PRIVATE "${_gl_root}/third_party/llama.cpp/include"
                                                       "${_gl_root}/third_party/llama.cpp/ggml/include"
                                                       "${_gl_root}/third_party/llama.cpp/src"  # llama-ext.h: DFlash staging API
                                                       "${_gl_root}/third_party/llama.cpp/tools/mtmd")  # mtmd.h: vision projector
      find_library(GL_GGML_LIB ggml HINTS "${_gl_llama}/ggml/src" "${_gl_llama}/bin" "${_gl_llama}/lib" NO_DEFAULT_PATH)
      find_library(GL_GGML_BASE_LIB ggml-base HINTS "${_gl_llama}/ggml/src" "${_gl_llama}/bin" "${_gl_llama}/lib"
                   NO_DEFAULT_PATH)
      find_library(GL_MTMD_LIB mtmd HINTS "${_gl_llama}/tools/mtmd" "${_gl_llama}/bin" "${_gl_llama}/lib"
                   NO_DEFAULT_PATH)  # the vision projector (llama.cpp's mtmd: --mmproj)
      if(NOT GL_MTMD_LIB)
        message(FATAL_ERROR "maya-glimmer: the mtmd library was not found under ${_gl_llama} (llama.cpp's vision
"
                            "projector: the --mmproj pictures go through it). Build it with the engine:
"
                            "  py tools/glimmer/build_llama.py   (builds llama + mtmd)")
      endif()
      target_link_libraries(maya-glimmer PRIVATE "${GL_LLAMA_LIB}" "${GL_GGML_LIB}" "${GL_GGML_BASE_LIB}" "${GL_MTMD_LIB}")
      if(WIN32)
        target_link_libraries(maya-glimmer PRIVATE ws2_32)
        # the llama.cpp DLLs sit beside the exe (llama.dll, ggml*.dll, mtmd.dll)
        foreach(_d llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll mtmd.dll)
          if(EXISTS "${_gl_llama}/bin/${_d}")
            add_custom_command(TARGET maya-glimmer POST_BUILD
              COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_gl_llama}/bin/${_d}" "$<TARGET_FILE_DIR:maya-glimmer>")
          endif()
        endforeach()
      endif()
    endif()
  endif()
endif()
