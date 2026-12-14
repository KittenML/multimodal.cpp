# models/kyutai/cpu: Kyutai TTS 1.6B on x86-64 AVX2/FMA CPUs, pure C++ (no torch, no Python).
# Selected by the models/kyutai dispatcher for non-GPU builds; defines the OBJECT library mm_model_kyutai and the
# single MM_DECLARE_PLUGINS(kyutai) for this build (plugin "kyutai", lanes.json backend "kyutai-cpu").
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  message(FATAL_ERROR "models/kyutai/cpu needs an x86-64 AVX2/FMA target")
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/engine.cmake")
add_library(mm_model_kyutai OBJECT plugin_cpu.cc)
target_link_libraries(mm_model_kyutai PUBLIC mm_core_iface mm_kyutai_cpu_engine)
target_include_directories(mm_model_kyutai PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
mm_target(mm_model_kyutai)
set_target_properties(mm_model_kyutai PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON)
add_executable(kyutai_cli tools/kyutai_cli.cc)
target_link_libraries(kyutai_cli PRIVATE mm_kyutai_cpu_engine)

if(MM_BUILD_TESTS AND MM_KYUTAI_AUX_GGUF)
  add_executable(kyutai_aux_gguf_test tests/aux_gguf_test.cc)
  target_link_libraries(kyutai_aux_gguf_test PRIVATE mm_kyutai_cpu_engine)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME kyutai_aux_gguf COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/aux_gguf_ctest.py"
    "${PROJECT_SOURCE_DIR}/tools/safetensors_to_gguf.py" "$<TARGET_FILE:kyutai_aux_gguf_test>"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(kyutai_aux_gguf PROPERTIES LABELS cpu TIMEOUT 120)
endif()
