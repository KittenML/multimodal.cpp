# Multimodal.cpp tests (ctest labels: cpu = runs anywhere with no model files, gpu = needs a device and model packs).
function(mm_add_test name)
  cmake_parse_arguments(T "" "" "SOURCES;LIBS;LABELS" ${ARGN})
  add_executable(${name} ${T_SOURCES})
  target_link_libraries(${name} PRIVATE ${T_LIBS})
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core" "${PROJECT_SOURCE_DIR}/core/src")
  mm_target(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}" TIMEOUT 300
    ENVIRONMENT "MM_SOURCE_DIR=${PROJECT_SOURCE_DIR}")
endfunction()

mm_add_test(mm_json_test SOURCES core/json_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_registry_test SOURCES core/registry_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_layout_test SOURCES core/abi_layout_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_platform_test SOURCES core/platform_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_abi_stub_test SOURCES core/abi_stub_test.cc LIBS multimodal_core LABELS cpu)
mm_add_test(mm_kokoro_lang_test SOURCES core/kokoro_lang_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_data_archive_test SOURCES core/data_archive_test.cc LIBS mm_core_static LABELS cpu)
# The C ABI header compiles as C11 and links against the shared library.
add_executable(mm_header_c_test core/multimodal_h_test.c)
target_link_libraries(mm_header_c_test PRIVATE multimodal_core)
set_target_properties(mm_header_c_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mm_header_c_test PRIVATE -Wall -Wextra -Werror -pedantic)
endif()
add_test(NAME mm_header_c_test COMMAND mm_header_c_test)
set_tests_properties(mm_header_c_test PROPERTIES LABELS cpu)

# Kernel registration lint (kernels/*/*/kernels.def), the X-macro rule of vc/kernel_registry.h.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME mm_xmacro_lint COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/lint_xmacro.py" "${PROJECT_SOURCE_DIR}")
  set_tests_properties(mm_xmacro_lint PROPERTIES LABELS cpu)
  add_test(NAME mm_asr_thread_default COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/test_usable_cpus.py")
  set_tests_properties(mm_asr_thread_default PROPERTIES LABELS cpu)
  add_test(NAME mm_catalog_manifest_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_multimodal_catalog.py" --root "${PROJECT_SOURCE_DIR}")
  set_tests_properties(mm_catalog_manifest_test PROPERTIES LABELS cpu)
  add_test(NAME mm_runner_licenses COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_runner_licenses.py")
  set_tests_properties(mm_runner_licenses PROPERTIES LABELS cpu)
  if(UNIX AND TARGET multimodal AND TARGET multimodal-server AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME multimodal_runner_lifetime COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/cli_frontend/lifetime.py"
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:multimodal-server>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
    set_tests_properties(multimodal_runner_lifetime PROPERTIES LABELS cpu TIMEOUT 30)
  endif()
endif()

if(MM_BUILD_CLI AND NOT CMAKE_CROSSCOMPILING)
  find_package(nlohmann_json 3.10 REQUIRED)
  set(catalog_source "${PROJECT_SOURCE_DIR}/tools/multimodal")
  add_executable(mm_catalog_test catalog_test.cc "${catalog_source}/catalog.cc")
  target_include_directories(mm_catalog_test PRIVATE "${catalog_source}")
  target_link_libraries(mm_catalog_test PRIVATE nlohmann_json::nlohmann_json)
  mm_target(mm_catalog_test)
  add_test(NAME mm_catalog_test COMMAND mm_catalog_test "${PROJECT_SOURCE_DIR}/models/catalog")
  set_tests_properties(mm_catalog_test PROPERTIES LABELS cpu)
  if(Python3_Interpreter_FOUND)
    add_test(NAME mm_catalog_config_test COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/test_multimodal_catalog.py" --root "${PROJECT_SOURCE_DIR}"
      --config "$<TARGET_FILE:mm_catalog_test>")
    set_tests_properties(mm_catalog_config_test PROPERTIES LABELS cpu)
  endif()
endif()

if(Python3_Interpreter_FOUND AND NOT CMAKE_CROSSCOMPILING)
  add_test(NAME mm_safetensors_to_gguf_cli COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_safetensors_to_gguf_cli.py")
  set_tests_properties(mm_safetensors_to_gguf_cli PROPERTIES LABELS cpu TIMEOUT 30)
endif()

option(MM_BUILD_COHERE_EMBEDDING_PROBE "Build the experimental Cohere CPU embedding probe" OFF)
if(MM_BUILD_COHERE_EMBEDDING_PROBE)
  if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "The Cohere embedding probe requires a native build")
  endif()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  find_package(ggml 1.2 CONFIG REQUIRED)
  find_package(nlohmann_json 3.10 REQUIRED)
  set(cohere_source "${PROJECT_SOURCE_DIR}/models/cohere_asr")
  add_executable(mm_cohere_embedding_probe cohere_embedding_probe.cc "${cohere_source}/gguf_pack.cc")
  target_include_directories(mm_cohere_embedding_probe PRIVATE "${cohere_source}")
  target_link_libraries(mm_cohere_embedding_probe PRIVATE ggml::ggml nlohmann_json::nlohmann_json)
  mm_target(mm_cohere_embedding_probe)
  add_test(NAME mm_cohere_embedding COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_cohere_embedding.py" "$<TARGET_FILE:mm_cohere_embedding_probe>")
  set_tests_properties(mm_cohere_embedding PROPERTIES LABELS cpu TIMEOUT 30)
endif()
