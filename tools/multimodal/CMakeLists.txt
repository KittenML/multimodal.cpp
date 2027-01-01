add_executable(multimodal main.cc android.cc catalog.cc cli_options.cc download.cc iphone.cc mcp.cc request.cc runner.cc voices.cc
  "${PROJECT_SOURCE_DIR}/server/src/speakers.cc")
if(NOT ANDROID)
  target_sources(multimodal PRIVATE listen.cc)  # the packaged Android FFmpeg cannot read a microphone yet
endif()
target_link_libraries(multimodal PRIVATE mm_core_iface nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
target_include_directories(multimodal PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(multimodal SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/models/sano/hip/third_party/httplib")
# Functions that nothing calls are left out of the program.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_options(multimodal PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(multimodal PRIVATE -Wl,--gc-sections)
endif()
# The frontend must reach the CPU check before any AVX2 instruction runs.
set(MM_CPU_FLAGS "")
mm_target(multimodal)
if(MM_CPU_ISA STREQUAL "AVX2")
  target_compile_definitions(multimodal PRIVATE MM_REQUIRE_AVX2)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/serve.cc")
  target_sources(multimodal PRIVATE serve.cc playground.cc)
  target_compile_definitions(multimodal PRIVATE MM_HAVE_SERVE CPPHTTPLIB_LISTEN_BACKLOG=256)
  if(MM_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/multimodal_serve/CMakeLists.txt")
    target_compile_definitions(multimodal PRIVATE MM_TEST_QUEUE_LIMIT)
    add_subdirectory("${PROJECT_SOURCE_DIR}/tests/multimodal_serve" "${CMAKE_CURRENT_BINARY_DIR}/serve-tests")
  endif()
endif()

# Files compiled in as bytes, 32 a line: MSVC limits a string literal to 64 KiB, adjacent literals included.
function(mm_embed file variable)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(READ "${file}" bytes HEX)
  string(REPEAT "." 64 line)
  string(REGEX REPLACE "(${line})" "\\1\n" bytes "${bytes}")
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${bytes}")
  set(${variable} "${bytes}" PARENT_SCOPE)
endfunction()
mm_embed("${PROJECT_SOURCE_DIR}/tools/gguf-release.json" MM_GGUF_RELEASE_BYTES)
configure_file(gguf_release.h.in gguf_release.h @ONLY)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/index.html" MM_UI_HTML)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/style.css" MM_UI_CSS)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/app.js" MM_UI_JS)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/i18n.js" MM_UI_I18N)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/transcribe.js" MM_UI_TRANSCRIBE)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/voices.js" MM_UI_VOICES)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/pictures.js" MM_UI_PICTURES)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/library.js" MM_UI_LIBRARY)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/cast.js" MM_UI_CAST)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/music.js" MM_UI_MUSIC)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/upscale.js" MM_UI_UPSCALE)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/design.js" MM_UI_DESIGN)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/stream.js" MM_UI_STREAM)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/cloud.js" MM_UI_CLOUD)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/mic.js" MM_UI_MIC)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/microphone.js" MM_UI_MICROPHONE)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/textfile.js" MM_UI_TEXTFILE)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/dictate.js" MM_UI_DICTATE)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/figtree.woff2" MM_UI_FONT)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/kitten.svg" MM_UI_KITTEN)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/lake.webp" MM_UI_LAKE_WEBP)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/sign.webp" MM_UI_SIGN_WEBP)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/breezy-kite.webp" MM_UI_BREEZY_KITE_WEBP)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/flight.webp" MM_UI_FLIGHT_WEBP)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/flight.webm" MM_UI_FLIGHT_WEBM)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/orchard.webp" MM_UI_ORCHARD_WEBP)
mm_embed("${CMAKE_CURRENT_SOURCE_DIR}/ui/examples/orchard.webm" MM_UI_ORCHARD_WEBM)
configure_file(ui.h.in ui.h @ONLY)

find_package(OpenSSL QUIET)
if(OpenSSL_FOUND)
  target_compile_definitions(multimodal PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
  target_link_libraries(multimodal PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()
if(WIN32)
  target_compile_definitions(multimodal PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  target_link_libraries(multimodal PRIVATE ws2_32 winmm advapi32 shell32 user32)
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
set(MM_PACKAGE_VERSION "" CACHE STRING "Release package version for --version; empty = the project version")
set(mm_version "${PROJECT_VERSION}")
if(MM_PACKAGE_VERSION)
  set(mm_version "${MM_PACKAGE_VERSION}")
endif()

# The oldest GPU this package has CUDA code for; an older one gets the CPU (cli_options.cc). "75-real;100-virtual" gives
# 75, "native" or "all" give 0 (no floor). Without a list, MultimodalToolchain.cmake's default starts at 75.
set(mm_cuda_archs 75)
if(DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(mm_cuda_archs ${CMAKE_CUDA_ARCHITECTURES})
  list(FILTER mm_cuda_archs INCLUDE REGEX "^[0-9]+")
endif()
set(mm_cuda_floor 0)
if(mm_cuda_archs)
  list(SORT mm_cuda_archs COMPARE NATURAL)
  list(GET mm_cuda_archs 0 mm_cuda_floor)
  string(REGEX MATCH "^[0-9]+" mm_cuda_floor "${mm_cuda_floor}")
endif()

file(RELATIVE_PATH mm_prefix_from_bin "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_PREFIX}")
target_compile_definitions(multimodal PRIVATE
  MM_BUILD_BACKEND="${MM_MULTIMODAL_DEFAULT_BACKEND}"
  MM_CUDA_MIN_CAPABILITY=${mm_cuda_floor}
  MM_VERSION="${mm_version}"
  MM_INSTALL_PREFIX_RELATIVE_DIR="${mm_prefix_from_bin}"
  MM_INSTALL_LIBEXEC_DIR="${CMAKE_INSTALL_LIBEXECDIR}"
  MM_CATALOG_INSTALL_PATH="${CMAKE_INSTALL_DATADIR}/multimodal/catalog"
  MM_CATALOG_SOURCE_PATH="${PROJECT_SOURCE_DIR}/models/catalog")

if(MM_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
  add_test(NAME multimodal_help COMMAND multimodal --help)
  set_tests_properties(multimodal_help PROPERTIES LABELS cpu PASS_REGULAR_EXPRESSION "Usage: multimodal")
  # A missing catalog shows --version never loads it.
  add_test(NAME multimodal_version COMMAND multimodal --version)
  string(REPLACE "." "\\." mm_version_regex "${mm_version}")
  set_tests_properties(multimodal_version PROPERTIES LABELS cpu
    ENVIRONMENT "MULTIMODAL_CATALOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/no-catalog"
    PASS_REGULAR_EXPRESSION "^multimodal ${mm_version_regex}\n$")
  add_executable(mm_log_lines_test "${PROJECT_SOURCE_DIR}/tests/cli_frontend/log_lines_test.cc")
  target_include_directories(mm_log_lines_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  mm_target(mm_log_lines_test)
  add_test(NAME multimodal_log_lines COMMAND mm_log_lines_test)
  set_tests_properties(multimodal_log_lines PROPERTIES LABELS cpu)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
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
    foreach(mm_check errors download routes runner_errors list)
      if(EXISTS "${PROJECT_SOURCE_DIR}/tests/cli_frontend/${mm_check}.py" AND (UNIX OR mm_check MATCHES "^(errors|list)$"))
        set(mm_check_args "$<TARGET_FILE:multimodal>")
        if(mm_check STREQUAL "list")
          list(APPEND mm_check_args "${PROJECT_SOURCE_DIR}/models/catalog")
        elseif(mm_check STREQUAL "errors")
          list(APPEND mm_check_args "${PROJECT_SOURCE_DIR}/models/catalog" "${MM_MULTIMODAL_DEFAULT_BACKEND}")
        elseif(mm_check STREQUAL "routes" OR mm_check STREQUAL "runner_errors")
          list(APPEND mm_check_args "${MM_MULTIMODAL_DEFAULT_BACKEND}")
        endif()
        add_test(NAME multimodal_${mm_check} COMMAND "${Python3_EXECUTABLE}"
          "${PROJECT_SOURCE_DIR}/tests/cli_frontend/${mm_check}.py" ${mm_check_args})
        # download_retries waits out the network-retry backoff (181 s) once; list starts the CLI some hundred times.
        if(mm_check MATCHES "^(download|list)$")
          set(mm_check_timeout 300)
        elseif(mm_check STREQUAL "runner_errors")  # 23 s under AddressSanitizer, over 60 on a busy machine
          set(mm_check_timeout 180)
        elseif(mm_check STREQUAL "routes" AND MM_SANITIZE STREQUAL "address")
          # The playback fixture can wait 60 s by itself before the other route checks finish.
          set(mm_check_timeout 120)
        else()
          set(mm_check_timeout 60)
        endif()
        set_tests_properties(multimodal_${mm_check} PROPERTIES LABELS cpu TIMEOUT ${mm_check_timeout})
        # Both start stand-in HTTP servers on free ports; one can take the port the other command picked for its runner.
        if(mm_check MATCHES "^(routes|runner_errors)$")
          set_tests_properties(multimodal_${mm_check} PROPERTIES RESOURCE_LOCK mm_cli_fixture_ports)
        endif()
        if(mm_check STREQUAL "download")  # mostly waiting: both parts start first under ctest -j
          add_test(NAME multimodal_download_retries COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/cli_frontend/download.py" ${mm_check_args} retries)
          set_tests_properties(multimodal_download_retries PROPERTIES LABELS cpu TIMEOUT ${mm_check_timeout})
          set_tests_properties(multimodal_download multimodal_download_retries PROPERTIES COST 200)
        endif()
      endif()
    endforeach()
    add_test(NAME multimodal_backend_file_cache COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tests/cli_frontend/backend_file_cache.py" "$<TARGET_FILE:multimodal>")
    set_tests_properties(multimodal_backend_file_cache PROPERTIES LABELS cpu TIMEOUT 60)
    if(WIN32)  # download.py joins pieces on the other systems; this one counts the reads
      add_test(NAME multimodal_join_pieces COMMAND "${Python3_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/tests/cli_frontend/join_pieces.py" "$<TARGET_FILE:multimodal>")
      set_tests_properties(multimodal_join_pieces PROPERTIES LABELS cpu TIMEOUT 60)
    endif()
  endif()
endif()
