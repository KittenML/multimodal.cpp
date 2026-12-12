add_executable(multimodal main.cc android.cc catalog.cc cli_options.cc download.cc iphone.cc request.cc runner.cc)
target_link_libraries(multimodal PRIVATE mm_core_iface nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
target_include_directories(multimodal PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(multimodal SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/models/sano/hip/third_party/httplib")
# The frontend must reach the CPU check before any AVX2 instruction runs.
set(MM_CPU_FLAGS "")
mm_target(multimodal)
if(MM_CPU_ISA STREQUAL "AVX2")
  target_compile_definitions(multimodal PRIVATE MM_REQUIRE_AVX2)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/serve.cc")
  target_sources(multimodal PRIVATE serve.cc)
  target_compile_definitions(multimodal PRIVATE MM_HAVE_SERVE CPPHTTPLIB_LISTEN_BACKLOG=256)
  if(MM_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/multimodal_serve/CMakeLists.txt")
    target_compile_definitions(multimodal PRIVATE MM_TEST_QUEUE_LIMIT)
    add_subdirectory("${PROJECT_SOURCE_DIR}/tests/multimodal_serve" "${CMAKE_CURRENT_BINARY_DIR}/serve-tests")
  endif()
endif()

set(mm_release "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${mm_release}")
file(READ "${mm_release}" MM_GGUF_RELEASE_JSON)
# Keep individual raw string literals within MSVC's literal size limit.
string(REPLACE "\n" ")mm_release\"\nR\"mm_release(" MM_GGUF_RELEASE_JSON "${MM_GGUF_RELEASE_JSON}")
configure_file(gguf_release.h.in gguf_release.h @ONLY)

find_package(OpenSSL QUIET)
if(OpenSSL_FOUND)
  target_compile_definitions(multimodal PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
  target_link_libraries(multimodal PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()
if(WIN32)
  target_compile_definitions(multimodal PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  target_link_libraries(multimodal PRIVATE ws2_32)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_path(MM_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS ENV HIP_PATH ENV ROCM_PATH
    PATHS /opt/rocm PATH_SUFFIXES include)
  if(MM_HIP_INCLUDE_DIR)
    target_include_directories(multimodal SYSTEM PRIVATE "${MM_HIP_INCLUDE_DIR}")
    target_compile_definitions(multimodal PRIVATE MM_HAVE_HIP_HEADERS)
  endif()
endif()

set(mm_build_backend cpu)
if(MM_GPU STREQUAL "CUDA")
  set(mm_build_backend cuda)
elseif(MM_GPU STREQUAL "HIP")
  set(mm_build_backend rocm)
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(mm_build_backend metal)
endif()
set(MM_MULTIMODAL_DEFAULT_BACKEND "${mm_build_backend}" CACHE STRING "Default multimodal package backend")

file(RELATIVE_PATH mm_prefix_from_bin "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_PREFIX}")
if(NOT DEFINED MM_CLI_VERSION)
  set(MM_CLI_VERSION "${PROJECT_VERSION}")
endif()
if(NOT MM_CLI_VERSION MATCHES "^[A-Za-z0-9][A-Za-z0-9._+-]*$")
  message(FATAL_ERROR "Invalid multimodal CLI version")
endif()
target_compile_definitions(multimodal PRIVATE
  MM_CLI_VERSION="${MM_CLI_VERSION}"
  MM_BUILD_BACKEND="${MM_MULTIMODAL_DEFAULT_BACKEND}"
  MM_INSTALL_PREFIX_RELATIVE_DIR="${mm_prefix_from_bin}"
  MM_INSTALL_LIBEXEC_DIR="${CMAKE_INSTALL_LIBEXECDIR}"
  MM_CATALOG_INSTALL_PATH="${CMAKE_INSTALL_DATADIR}/multimodal/catalog"
  MM_CATALOG_SOURCE_PATH="${PROJECT_SOURCE_DIR}/models/catalog")

if(MM_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
  add_test(NAME multimodal_help COMMAND multimodal --help)
  set_tests_properties(multimodal_help PROPERTIES LABELS cpu PASS_REGULAR_EXPRESSION "Usage: multimodal")
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME multimodal_version COMMAND "${Python3_EXECUTABLE}" -c
      "import subprocess, sys
r = subprocess.run([sys.argv[1], '--version'], text=True, capture_output=True, timeout=10, check=True)
if r.stdout != 'multimodal ' + sys.argv[2] + chr(10) or r.stderr: sys.exit(repr((r.stdout, r.stderr)))"
      "$<TARGET_FILE:multimodal>" "${MM_CLI_VERSION}")
    set_tests_properties(multimodal_version PROPERTIES LABELS cpu TIMEOUT 15)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_library(mm_multimodal_test_hip SHARED "${PROJECT_SOURCE_DIR}/tests/cli_frontend/fake_hip.c")
      set_target_properties(mm_multimodal_test_hip PROPERTIES
        OUTPUT_NAME amdhip64 SOVERSION 7 LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gpu-test")
      add_test(NAME multimodal_gpu COMMAND "${Python3_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/tests/cli_frontend/gpu.py" "$<TARGET_FILE:multimodal>"
        "${PROJECT_SOURCE_DIR}/models/catalog" "$<TARGET_FILE:mm_multimodal_test_hip>"
        "${MM_MULTIMODAL_DEFAULT_BACKEND}")
      set_tests_properties(multimodal_gpu PROPERTIES LABELS cpu TIMEOUT 60)
    endif()
    foreach(mm_check errors download routes runner_errors)
      if(EXISTS "${PROJECT_SOURCE_DIR}/tests/cli_frontend/${mm_check}.py" AND (UNIX OR mm_check STREQUAL "errors"))
        set(mm_check_args "$<TARGET_FILE:multimodal>")
        if(mm_check STREQUAL "errors")
          list(APPEND mm_check_args "${PROJECT_SOURCE_DIR}/models/catalog" "${MM_MULTIMODAL_DEFAULT_BACKEND}")
        elseif(mm_check STREQUAL "routes" OR mm_check STREQUAL "runner_errors")
          list(APPEND mm_check_args "${MM_MULTIMODAL_DEFAULT_BACKEND}")
        endif()
        add_test(NAME multimodal_${mm_check} COMMAND "${Python3_EXECUTABLE}"
          "${PROJECT_SOURCE_DIR}/tests/cli_frontend/${mm_check}.py" ${mm_check_args})
        # download waits out its network-retry backoff (181 s) once.
        if(mm_check STREQUAL "download")
          set(mm_check_timeout 300)
        else()
          set(mm_check_timeout 60)
        endif()
        set_tests_properties(multimodal_${mm_check} PROPERTIES LABELS cpu TIMEOUT ${mm_check_timeout})
      endif()
    endforeach()
  endif()
endif()
