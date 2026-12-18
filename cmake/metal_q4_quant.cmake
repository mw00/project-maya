# One quantized Qwen4 parity run for ctest (cmake/metal_backend.cmake, tests metal_q4_test_<file>):
#
#   cmake -DTEST=<metal_q4_test> -DFILE=<gguf> -DORACLE=<dump dir> -DMANIFEST=<tiny_manifest.json> -DTOL=<rel L2>
#         -P cmake/metal_q4_quant.cmake
#
# A dump under tests/qwen4moe/oracle was written from the bytes the manifest's section "quantized" lists, and the bytes
# of a quantized file depend on the llama-quantize build.  metal_q4_test is run only on a file with the manifest's
# sha256.  For any other file the line "Q4_QUANT_SKIP ..." is printed and ctest reports the test as skipped
# (SKIP_REGULAR_EXPRESSION).
foreach(_v TEST FILE ORACLE MANIFEST TOL)
  if(NOT DEFINED ${_v})
    message(FATAL_ERROR "metal_q4_quant.cmake: -D${_v}=... is required")
  endif()
endforeach()
if(NOT EXISTS "${FILE}")
  message(FATAL_ERROR "metal_q4_quant.cmake: ${FILE} is absent")
endif()
get_filename_component(_name "${FILE}" NAME)
file(READ "${MANIFEST}" _json)
string(JSON _n LENGTH "${_json}" quantized)
math(EXPR _last "${_n} - 1")
set(_want "")
foreach(_i RANGE ${_last})
  string(JSON _f GET "${_json}" quantized ${_i} file)
  if(_f STREQUAL _name)
    string(JSON _want GET "${_json}" quantized ${_i} sha256)
  endif()
endforeach()
if(_want STREQUAL "")
  message(FATAL_ERROR "metal_q4_quant.cmake: ${_name} is not in section \"quantized\" of ${MANIFEST}")
endif()
file(SHA256 "${FILE}" _got)
if(NOT _got STREQUAL _want)
  message("Q4_QUANT_SKIP ${_name}: sha256 ${_got}, manifest ${_want}")
  return()
endif()
execute_process(COMMAND "${TEST}" "${FILE}" "${ORACLE}" --tol ${TOL} RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "metal_q4_quant.cmake: metal_q4_test on ${_name}: ${_rc}")
endif()
