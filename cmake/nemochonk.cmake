# maya-nemochonk: NemoChonk (Mistral 5 Nano / Flash) on maya-qwen4moe's engine libraries (docs/nemochonk/SPEC.md).
# Its own model and forward pass (src/nemochonk); the GGUF reader, the quant decoders, the threads and the protocol
# are q4_core's.
if(TARGET q4_core AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../src/nemochonk/nc_main.cpp")
  set(_nc_src "${CMAKE_CURRENT_LIST_DIR}/../src/nemochonk")
  file(GLOB _nc_core_sources CONFIGURE_DEPENDS "${_nc_src}/*.cpp")
  list(REMOVE_ITEM _nc_core_sources "${_nc_src}/nc_main.cpp")
  add_library(nc_core STATIC ${_nc_core_sources})
  target_include_directories(nc_core PUBLIC "${_nc_src}")
  target_link_libraries(nc_core PUBLIC q4_core)
  set_target_properties(nc_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  add_executable(maya-nemochonk "${_nc_src}/nc_main.cpp")
  target_link_libraries(maya-nemochonk PRIVATE nc_core)
  set_target_properties(maya-nemochonk PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endif()
