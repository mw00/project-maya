# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/blobs.md
get_filename_component(blob_root "${CMAKE_CURRENT_LIST_DIR}/../../../maya-core" ABSOLUTE)

function(blob_case backend pack path)
  set(name q4_blob_device_${backend})
  set(suite "${q4_runner_${backend}}")
  if(TARGET "${suite}")
    # The suite already selects its built-in or dynamically loaded provider.
    add_entry(${name} blobs/device.cpp)
    register_case(${name} ${name})
    register_case(q4_contract_${backend} ${name} ARGS "\"--contracts\"")
  else()
    set(suite ${name})
    add_executable(${suite} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/device.cpp")
    set_target_properties(${suite} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:maya-core>")
    add_test(NAME ${suite} COMMAND ${suite})
    set_tests_properties(${suite} PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME q4_contract_${backend} COMMAND ${suite} --contracts)
    set_tests_properties(q4_contract_${backend} PROPERTIES SKIP_RETURN_CODE 77)
    if(MAYA_MONOLITH)
      if(backend STREQUAL "sycl")
        target_link_libraries(${suite} PRIVATE q4_sycl)
      else()
        target_link_libraries(${suite} PRIVATE q4_gpu)
      endif()
    else()
      # Match the engine loader's C++17 filesystem ABI. The executable
      # imports no GPU runtime when the provider is in a separate library.
      target_sources(${suite} PRIVATE "${blob_root}/src/backend/packs.cpp")
      set_target_properties(${suite} PROPERTIES CXX_STANDARD 17)
      target_compile_definitions(${suite} PRIVATE Q4_PACK_BUILD="${Q4_PACK_BUILD_ID}"
        Q4_BLOB_PACK Q4_BLOB_VENDOR="${backend}")
      target_link_libraries(${suite} PRIVATE q4_core)
      add_dependencies(${suite} maya-backend-${pack})
    endif()
  endif()
  target_compile_definitions(${suite} PRIVATE Q4_BLOB_PATH="${path}")
  add_custom_target(q4_blob_image_${backend} DEPENDS ${ARGN})
  add_dependencies(${suite} q4_blob_image_${backend})
endfunction()

set(source "${CMAKE_CURRENT_LIST_DIR}/reverse.h")
set(sdk "${blob_root}/include")
file(GLOB sdk_headers CONFIGURE_DEPENDS "${sdk}/maya/*.h")
set(inputs "${source}" ${sdk_headers})
set(base "${CMAKE_CURRENT_BINARY_DIR}/reverse")
if(TARGET q4_gpu AND MAYA_ENABLE_CUDA)
  set(codes)
  foreach(arch IN LISTS Q4_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" sm "${arch}")
    list(APPEND codes "--generate-code=arch=compute_${sm},code=[sm_${sm},compute_${sm}]")
  endforeach()
  add_custom_command(OUTPUT "${base}.fatbin"
    COMMAND "${CMAKE_CUDA_COMPILER}" -x cu --fatbin -std=c++17 --fmad=false ${codes}
      "-I${sdk}" "${source}" -o "${base}.fatbin"
    DEPENDS ${inputs} VERBATIM)
  blob_case(cuda "${_q4_gpu_id}" "${base}.fatbin" "${base}.fatbin")
elseif(TARGET q4_gpu AND MAYA_ENABLE_HIP)
  get_filename_component(hip_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
  find_program(blob_bundler NAMES clang-offload-bundler HINTS "${hip_bin}" REQUIRED)
  set(images)
  foreach(arch IN LISTS Q4_HIP_ARCHITECTURES)
    set(out "${base}.${arch}.hsaco")
    add_custom_command(OUTPUT "${out}"
      COMMAND "${CMAKE_HIP_COMPILER}" -x hip --offload-device-only --offload-arch=${arch}
        -std=c++17 -O2 -ffp-contract=off "-I${sdk}" "${source}" -o "${out}.bundle"
      COMMAND "${blob_bundler}" --type=o --unbundle "--targets=hipv4-amdgcn-amd-amdhsa--${arch}"
        "--input=${out}.bundle" "--output=${out}"
      BYPRODUCTS "${out}.bundle" DEPENDS ${inputs} VERBATIM)
    list(APPEND images "${out}")
  endforeach()
  blob_case(hip "${_q4_gpu_id}" "${base}" ${images})
endif()

if(TARGET q4_sycl)
  get_filename_component(bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
  find_program(blob_clang NAMES clang HINTS "${bin}/compiler" REQUIRED)
  find_program(blob_spirv NAMES llvm-spirv HINTS "${bin}/compiler" REQUIRED)
  add_custom_command(OUTPUT "${base}.spv"
    COMMAND "${blob_clang}" -x cl -cl-std=CL2.0 -target spir64 -O2 -emit-llvm -c
      "-I${sdk}" "${source}" -o "${base}.bc"
    COMMAND "${blob_spirv}" --spirv-max-version=1.2 "${base}.bc" -o "${base}.spv"
    BYPRODUCTS "${base}.bc" DEPENDS ${inputs} VERBATIM)
  blob_case(sycl sycl "${base}.spv" "${base}.spv")
endif()
