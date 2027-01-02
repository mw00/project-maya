# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md

function(module_host_flags target)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
  endif()
endfunction()

# Embed the production registry in the core archive so direct backend
# clients and the executable use the very same module objects.
target_sources(q4_core PRIVATE src/loader/manifest.cpp src/loader/modules.cpp src/exec/program.cpp)

# Core structural modules (side-table I/O, vision runtime and lending).
# Spec: docs/maya-core/spec/backend-table.md
target_sources(q4_core PRIVATE
  q4_exl3_load.cpp
  cpu/cpu_schedule_policy.cpp
  cpu/q4_cpu_exl3.cpp
  cpu/q4_cpu_hybrid_sprint.cpp
  src/mem/side_table.cpp
  src/mem/kv_cache.cpp
  src/mem/kv_cold_store.cpp
  src/mem/prefix_block_pool.cpp
  src/mem/box_index.cpp
  src/vision/vision_lend.cpp
  src/vision/vision_live.cpp
  src/exec/cold_start_policy.cpp
  src/exec/core_blocks.cpp
  src/exec/cpu_model.cpp
  src/exec/cpu_ram_lane.cpp
  src/exec/ds4_exl3_fitq_latch.cpp
  src/exec/ds4_v1243_policy.cpp
  src/exec/engram_pin_policy.cpp
  src/exec/exact_suite.cpp
  src/exec/exl3_ik2_loader.cpp
  src/exec/expert_pool.cpp
  src/exec/fast_ops_policy.cpp
  src/exec/gpu_kv_store.cpp
  src/exec/gpu_model.cpp
  src/exec/hy4_v1243_guards.cpp
  src/exec/ik2_gpustore_box.cpp
  src/exec/inspect.cpp
  src/exec/module_backend.cpp
  src/exec/multi_gpu.cpp
  src/exec/multi_gpu_plan.cpp
  src/exec/multi_gpu_tp.cpp
  src/exec/nc_ik2_v1243_helpers.cpp
  src/exec/parallel_batch.cpp
  src/exec/probe_plan.cpp
  src/exec/step_graph.cpp
  src/loader/gguf_model.cpp
  src/quant/quant_registry.cpp
  src/draft/drafter.cpp
  src/draft/draft_policy_h41k.cpp
  src/draft/dspark_chain.cpp
  src/draft/external_drafter.cpp
  src/draft/module_dflash2.cpp
  src/backend/ext_fallback.cpp
  src/backend/pack_loader_h11.cpp
)

target_include_directories(q4_core PRIVATE src/loader include/maya)
target_link_libraries(q4_core PUBLIC ${CMAKE_DL_LIBS})
if(Q4_PACK_BUILD_ID)
  target_compile_definitions(q4_core PRIVATE Q4_PACK_BUILD="${Q4_PACK_BUILD_ID}")
else()
  target_compile_definitions(q4_core PRIVATE Q4_PACK_BUILD="${Q4_VERSION}")
endif()
if(MAYA_MONOLITH)
  target_compile_definitions(q4_core PRIVATE MAYA_MONOLITH)
endif()

if(MAYA_BUILD_TESTS OR Q4_STANDALONE)
  target_include_directories(q4_core PUBLIC include)
  include("${_q4_root}/tests/maya-core/blobs/build.cmake")
  include("${_q4_root}/tests/maya-core/contracts/build.cmake")
endif()

# Phase 5B H1/P0-01: Single reviewed 6-model production catalogue driving build,
# generated runtime discovery data, and clean modular staging.
set(Q4_PRODUCTION_CATALOGUE_FILE "${_q4_root}/models/production-catalogue.json")
if(NOT EXISTS "${Q4_PRODUCTION_CATALOGUE_FILE}")
  message(FATAL_ERROR "Missing reviewed production catalogue: ${Q4_PRODUCTION_CATALOGUE_FILE}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${Q4_PRODUCTION_CATALOGUE_FILE}")
file(READ "${Q4_PRODUCTION_CATALOGUE_FILE}" _q4_cat_json)
string(JSON _q4_cat_schema GET "${_q4_cat_json}" schema)
if(NOT _q4_cat_schema EQUAL 1)
  message(FATAL_ERROR "Unsupported production catalogue schema: ${_q4_cat_schema}")
endif()
string(JSON _q4_cat_version GET "${_q4_cat_json}" catalogue_version)
if(NOT _q4_cat_version)
  message(FATAL_ERROR "Missing catalogue_version in ${Q4_PRODUCTION_CATALOGUE_FILE}")
endif()
string(JSON _q4_cat_abi_major GET "${_q4_cat_json}" module_abi major)
string(JSON _q4_cat_abi_minor GET "${_q4_cat_json}" module_abi minor)
string(JSON _q4_cat_len LENGTH "${_q4_cat_json}" models)
if(NOT _q4_cat_len EQUAL 6)
  message(FATAL_ERROR "Production catalogue must declare exactly 6 models (got ${_q4_cat_len})")
endif()

set(Q4_PRODUCTION_MODELS "")
set(_q4_cat_cpp_entries "")
math(EXPR _q4_cat_last "${_q4_cat_len} - 1")

function(q4_json_str_array_cpp json_text idx field out_var)
  string(JSON _len LENGTH "${json_text}" models "${idx}" "${field}")
  set(_res "{")
  if(_len GREATER 0)
    math(EXPR _last "${_len} - 1")
    foreach(_i RANGE 0 ${_last})
      string(JSON _val GET "${json_text}" models "${idx}" "${field}" "${_i}")
      if(_i GREATER 0)
        string(APPEND _res ", ")
      endif()
      string(APPEND _res "\"${_val}\"")
    endforeach()
  endif()
  string(APPEND _res "}")
  set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

foreach(_ci RANGE 0 ${_q4_cat_last})
  string(JSON _cid GET "${_q4_cat_json}" models "${_ci}" id)
  string(JSON _cdname GET "${_q4_cat_json}" models "${_ci}" display_name)
  string(JSON _cmver GET "${_q4_cat_json}" models "${_ci}" module_version)
  if(NOT _cid MATCHES "^[a-z0-9][a-z0-9_-]*$")
    message(FATAL_ERROR "Invalid production catalogue model id: ${_cid}")
  endif()
  list(APPEND Q4_PRODUCTION_MODELS "${_cid}")
  q4_json_str_array_cpp("${_q4_cat_json}" "${_ci}" formats _c_fmts)
  q4_json_str_array_cpp("${_q4_cat_json}" "${_ci}" gguf_architecture _c_archs)
  q4_json_str_array_cpp("${_q4_cat_json}" "${_ci}" hf_model_types _c_hfs)
  q4_json_str_array_cpp("${_q4_cat_json}" "${_ci}" variants _c_vars)
  string(APPEND _q4_cat_cpp_entries
    "        {\"${_cid}\", \"${_cdname}\", \"${_cmver}\", ${_q4_cat_abi_major}u, ${_q4_cat_abi_minor}u, ${_c_fmts}, ${_c_archs}, ${_c_hfs}, ${_c_vars}},\n")
endforeach()

function(q4_verify_manifest_against_catalogue id manifest json_text)
  string(JSON _m_ver GET "${json_text}" module_version)
  string(JSON _m_maj GET "${json_text}" module_abi major)
  string(JSON _m_min GET "${json_text}" module_abi minor)
  if(NOT _m_maj EQUAL _q4_cat_abi_major OR NOT _m_min EQUAL _q4_cat_abi_minor)
    message(FATAL_ERROR "Manifest ABI mismatch for ${id} in ${manifest}")
  endif()
  set(_found_cat OFF)
  foreach(_ci RANGE 0 ${_q4_cat_last})
    string(JSON _cid GET "${_q4_cat_json}" models "${_ci}" id)
    if(_cid STREQUAL id)
      set(_found_cat ON)
      string(JSON _cmver GET "${_q4_cat_json}" models "${_ci}" module_version)
      if(NOT _m_ver STREQUAL _cmver)
        message(FATAL_ERROR "Manifest module_version '${_m_ver}' != catalogue '${_cmver}' for ${id}")
      endif()
      # Enforce formats and gguf_architecture match catalogue sets exactly.
      foreach(_field IN ITEMS formats gguf_architecture hf_model_types)
        string(JSON _clen LENGTH "${_q4_cat_json}" models "${_ci}" "${_field}")
        string(JSON _mlen LENGTH "${json_text}" "${_field}")
        if(NOT _clen EQUAL _mlen)
          message(FATAL_ERROR "Manifest ${_field} length (${_mlen}) != catalogue (${_clen}) for ${id}")
        endif()
        if(_clen GREATER 0)
          math(EXPR _clast "${_clen} - 1")
          set(_cvals "")
          set(_mvals "")
          foreach(_j RANGE 0 ${_clast})
            string(JSON _cv GET "${_q4_cat_json}" models "${_ci}" "${_field}" "${_j}")
            string(JSON _mv GET "${json_text}" "${_field}" "${_j}")
            list(APPEND _cvals "${_cv}")
            list(APPEND _mvals "${_mv}")
          endforeach()
          list(SORT _cvals)
          list(SORT _mvals)
          if(NOT _cvals STREQUAL _mvals)
            message(FATAL_ERROR "Manifest ${_field} (${_mvals}) != catalogue (${_cvals}) for ${id}")
          endif()
        endif()
      endforeach()
      break()
    endif()
  endforeach()
  if(NOT _found_cat)
    message(FATAL_ERROR "Model ${id} is not in ${Q4_PRODUCTION_CATALOGUE_FILE}")
  endif()
endfunction()

function(add_model host manifest prefix stage)
  set(_mode "AUTO")
  if(ARGC GREATER 4)
    set(_mode "${ARGV4}")
  endif()
  get_filename_component(folder "${manifest}" DIRECTORY)
  get_filename_component(id "${folder}" NAME)
  if(NOT id MATCHES "^[a-z0-9][a-z0-9_-]*$")
    message(FATAL_ERROR "Invalid model directory: ${folder}")
  endif()
  set(target "${prefix}maya-model-${id}")
  if(_mode STREQUAL "PROD_MODULE")
    set(target "q4_prod_module_${id}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
  file(READ "${manifest}" json)
  string(JSON declared_id GET "${json}" id)
  if(NOT declared_id STREQUAL id)
    message(FATAL_ERROR "Module id differs from its directory: ${manifest}")
  endif()

  file(GLOB sources CONFIGURE_DEPENDS "${folder}/src/*.cpp")
  if(host STREQUAL "q4_core" AND NOT _mode STREQUAL "PROD_MODULE")
    q4_verify_manifest_against_catalogue("${id}" "${manifest}" "${json}")
    string(JSON compat ERROR_VARIABLE missing GET "${json}" legacy_engine)
    if(compat)
      if(legacy_id)
        message(FATAL_ERROR "Only one model can own the compatibility protocol")
      endif()
      set(legacy_id "${id}" PARENT_SCOPE)
    endif()
  endif()
  set(_build_static OFF)
  if(_mode STREQUAL "STATIC")
    set(_build_static ON)
  elseif(_mode STREQUAL "PROD_MODULE" OR _mode STREQUAL "MODULE")
    set(_build_static OFF)
  elseif(MAYA_MONOLITH)
    set(_build_static ON)
  endif()
  set(_q4_mod_build_id "${Q4_PACK_BUILD_ID}")
  if(NOT _q4_mod_build_id)
    set(_q4_mod_build_id "${Q4_VERSION}")
  endif()
  set(_effective_json "${json}")
  if(host STREQUAL "q4_core")
    string(JSON _effective_json SET "${json}" build_id "\"${_q4_mod_build_id}\"")
  endif()
  if(_build_static)
    add_library(${target} OBJECT ${sources})
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Give every static entry a unique C name, including IDs differing only by - and _.
    string(HEX "${id}" key)
    set(entry "model_entry_${key}")
    target_compile_definitions(${target} PRIVATE MAYA_STATIC_ENTRY=${entry})
    target_sources(${host} PRIVATE $<TARGET_OBJECTS:${target}>)
    # Embed bytes, never interpolate JSON as source text.
    string(HEX "${_effective_json}" bytes)
    string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
    string(APPEND declarations "extern \"C\" const maya_module_v1 *${entry}(uint32_t);\n"
                               "static const unsigned char manifest_${key}[] = {${bytes}0};\n")
    string(APPEND registrations "    registry.builtin(reinterpret_cast<const char *>(manifest_${key}), ${entry});\n")
    set(declarations "${declarations}" PARENT_SCOPE)
    set(registrations "${registrations}" PARENT_SCOPE)
  else()
    add_library(${target} MODULE ${sources})
    target_compile_definitions(${target} PRIVATE MAYA_MODULE_BUILD)
    set(output "${stage}/${id}")
    set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME "maya-model-${id}"
      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
      LIBRARY_OUTPUT_DIRECTORY "${output}" RUNTIME_OUTPUT_DIRECTORY "${output}")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      set(exports "${CMAKE_CURRENT_SOURCE_DIR}/src/loader/module.map")
      target_link_options(${target} PRIVATE "LINKER:--version-script=${exports}")
      set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${exports}")
      if(TARGET q4_glibc_compat)
        target_link_libraries(${target} PRIVATE q4_glibc_compat)
      endif()
    endif()
    if(host STREQUAL "q4_core")
      file(GENERATE OUTPUT "${output}/manifest.json" CONTENT "${_effective_json}")
      if(EXISTS "${folder}/catalog.json")
        file(GENERATE OUTPUT "${output}/catalog.json" INPUT "${folder}/catalog.json")
      endif()
    else()
      foreach(file IN ITEMS manifest.json catalog.json)
        if(EXISTS "${folder}/${file}")
          file(GENERATE OUTPUT "${output}/${file}" INPUT "${folder}/${file}")
        endif()
      endforeach()
    endif()
    if(prefix)
      add_dependencies(${host} ${target})
    endif()
  endif()
  target_include_directories(${target} PRIVATE include/maya)
  if(host STREQUAL "q4_core")
    target_compile_definitions(${target} PRIVATE MODULE_BUILD_INFO="${_q4_mod_build_id}")
  else()
    target_compile_definitions(${target} PRIVATE
      MODULE_BUILD_INFO="${Q4_VERSION} ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  endif()
  module_host_flags(${target})
  # A module can customise its target (for instance, add generated sources).
  include("${folder}/module.cmake" OPTIONAL)
endfunction()

function(register_models host root prefix stage)
  set(_is_production OFF)
  if(host STREQUAL "q4_core")
    set(_is_production ON)
  endif()
  set(registry_name discover)
  if(_is_production)
    set(registry_name builtin_registry)
  endif()
  set(declarations "")
  set(registrations "")
  if(_is_production)
    string(APPEND registrations "    registry.set_production_mode(true);\n")
  endif()
  set(manifests "")
  if(_is_production)
    # Drive production registration strictly from the single reviewed 6-model catalogue.
    foreach(_prod_id IN LISTS Q4_PRODUCTION_MODELS)
      set(_prod_manifest "${root}/${_prod_id}/manifest.json")
      if(NOT EXISTS "${_prod_manifest}")
        message(FATAL_ERROR "Missing production model manifest for ${_prod_id}: ${_prod_manifest}")
      endif()
      list(APPEND manifests "${_prod_manifest}")
    endforeach()
  else()
    file(GLOB manifests CONFIGURE_DEPENDS "${root}/*/manifest.json")
    list(SORT manifests)
  endif()

  set(_prod_stage "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/production-models")
  set(_prod_mod_targets "")
  foreach(manifest IN LISTS manifests)
    if(_is_production)
      get_filename_component(_mfolder "${manifest}" DIRECTORY)
      get_filename_component(_mid "${_mfolder}" NAME)
      if(NOT _mid IN_LIST Q4_PRODUCTION_MODELS)
        continue()
      endif()
      add_model("${host}" "${manifest}" "${prefix}" "${stage}" STATIC)
      if(NOT MAYA_MONOLITH)
        add_model("${host}" "${manifest}" "" "${_prod_stage}" PROD_MODULE)
        list(APPEND _prod_mod_targets "q4_prod_module_${_mid}")
      endif()
    else()
      add_model("${host}" "${manifest}" "${prefix}" "${stage}" AUTO)
    endif()
  endforeach()
  if(_is_production AND _prod_mod_targets)
    file(GENERATE OUTPUT "${_prod_stage}/production-catalogue.json" INPUT "${Q4_PRODUCTION_CATALOGUE_FILE}")
    add_custom_target(q4_production_modules DEPENDS ${_prod_mod_targets})
    set_property(GLOBAL PROPERTY Q4_PROD_MODELS_STAGE_DIR "${_prod_stage}")
    # Ensure CLI-only clean builds stage the exact 6 modular libraries + catalogue beside maya-core.
    if(TARGET maya-core)
      set(_cli_stage_cmds "")
      list(APPEND _cli_stage_cmds
        COMMAND "${CMAKE_COMMAND}" -E rm -rf modules
        COMMAND "${CMAKE_COMMAND}" -E make_directory modules
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${Q4_PRODUCTION_CATALOGUE_FILE}"
                modules/production-catalogue.json)
      foreach(_mid IN LISTS Q4_PRODUCTION_MODELS)
        list(APPEND _cli_stage_cmds
          COMMAND "${CMAKE_COMMAND}" -E make_directory "modules/${_mid}"
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:q4_prod_module_${_mid}>"
                  "modules/${_mid}/"
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_prod_stage}/${_mid}/manifest.json"
                  "modules/${_mid}/manifest.json")
      endforeach()
      add_custom_target(q4_stage_production_modules ${_cli_stage_cmds}
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:maya-core>"
        DEPENDS q4_production_modules
        COMMENT "Stage 6 production model modules beside maya-core" VERBATIM)
      add_dependencies(maya-core q4_stage_production_modules)
    endif()
  endif()
  if(NOT _is_production AND NOT MAYA_MONOLITH)
    set(registrations "    registry.scan(paths);\n")
  endif()
  if(_is_production)
    string(APPEND declarations "namespace q4 { const char *legacy_module_id() { return \"${legacy_id}\"; } }\n")
    string(APPEND declarations
      "namespace maya::loader {\n"
      "const std::string &production_catalogue_version() {\n"
      "    static const std::string kVersion = \"${_q4_cat_version}\";\n"
      "    return kVersion;\n"
      "}\n"
      "const std::vector<ProductionCatalogueSpec> &production_catalogue() {\n"
      "    static const std::vector<ProductionCatalogueSpec> kCatalogue = {\n"
      "${_q4_cat_cpp_entries}"
      "    };\n"
      "    return kCatalogue;\n"
      "}\n"
      "} // namespace maya::loader\n")
  endif()
  set(source "${CMAKE_CURRENT_BINARY_DIR}/${host}-registry.cpp")
  configure_file(src/loader/registry.cpp.in "${source}" @ONLY)
  target_sources(${host} PRIVATE "${source}")
  if(NOT _is_production)
    target_link_libraries(${host} PRIVATE q4_core)
    target_include_directories(${host} PRIVATE src/loader include/maya)
  endif()
endfunction()

register_models(q4_core "${_q4_root}/models" "" "")

if(TARGET maya_test_cpu AND Q4_BUILD_CPU_TESTS)
  set(fixtures "${_q4_root}/tests/maya-core/modules")
  set(stage "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/test-models")
  add_library(q4_module_cases OBJECT "${fixtures}/test_modules.cpp")
  module_host_flags(q4_module_cases)
  target_link_libraries(q4_module_cases PRIVATE q4_core)
  target_include_directories(q4_module_cases PRIVATE src/loader include/maya)
  target_link_libraries(maya_test_cpu PRIVATE q4_module_cases)
  register_models(maya_test_cpu "${fixtures}/models" "test-" "${stage}")
  target_compile_definitions(q4_module_cases PRIVATE
    Q4_FIXTURE_MODELS="${fixtures}/models" Q4_STAGE_MODELS="${stage}"
    Q4_TEST_MONOLITH="$<IF:$<BOOL:${MAYA_MONOLITH}>,ON,OFF>")
endif()
