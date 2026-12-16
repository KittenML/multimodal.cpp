if(MM_BUILD_CLI)
  # The Cohere request check reads --control before any model loads.
  add_executable(multimodal-cli multimodal-cli/main.cc ../core/src/registry/json_lite.cc)
  target_link_libraries(multimodal-cli PRIVATE multimodal_core)
  target_include_directories(multimodal-cli PRIVATE "${PROJECT_SOURCE_DIR}")
  mm_target(multimodal-cli)
  set_target_properties(multimodal-cli PROPERTIES BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "${MM_EXE_INSTALL_RPATH}")
  install(TARGETS multimodal-cli RUNTIME DESTINATION ${MM_EXE_INSTALL_DIR})
  if(MM_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME mm_cli_help COMMAND multimodal-cli --help)
    set_tests_properties(mm_cli_help PROPERTIES PASS_REGULAR_EXPRESSION "Usage: multimodal-cli")
    if(TARGET mm_model_cohere_asr)
      add_test(NAME mm_cohere_cli_preflight COMMAND "${CMAKE_COMMAND}"
        "-DCLI=$<TARGET_FILE:multimodal-cli>"
        "-DLANES=${CMAKE_SOURCE_DIR}/config/lanes.json"
        -P "${CMAKE_SOURCE_DIR}/tests/cohere_cli_preflight.cmake")
      set_tests_properties(mm_cohere_cli_preflight PROPERTIES LABELS cpu TIMEOUT 120)
      set(MM_COHERE_TEST_PACK "" CACHE FILEPATH "Pinned full BF16 Cohere GGUF for pack validation")
      set(MM_COHERE_TEST_AUDIO "" CACHE FILEPATH "WAV fixture for Cohere pack validation")
      if(MM_COHERE_TEST_PACK AND MM_COHERE_TEST_AUDIO)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME mm_cohere_pack_tensors COMMAND Python3::Interpreter
          "${PROJECT_SOURCE_DIR}/tests/test_cohere_pack_tensors.py"
          "$<TARGET_FILE:multimodal-cli>" "${MM_COHERE_TEST_PACK}" "${MM_COHERE_TEST_AUDIO}")
        set_tests_properties(mm_cohere_pack_tensors PROPERTIES LABELS cpu TIMEOUT 30)
      endif()
    endif()
    if("stub" IN_LIST MM_MODELS)
      add_test(NAME mm_cli_output COMMAND "${CMAKE_COMMAND}"
        "-DCLI=$<TARGET_FILE:multimodal-cli>"
        "-DLANES=${CMAKE_SOURCE_DIR}/config/lanes.json"
        "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-output"
        -P "${CMAKE_SOURCE_DIR}/tests/cli_output.cmake")
      set_tests_properties(mm_cli_output PROPERTIES TIMEOUT 30)
    endif()
  endif()
endif()

# The multimodal frontend starts runners with posix_spawn, which Android provides from API 28.
string(REGEX REPLACE "^android-" "" mm_android_api "${ANDROID_PLATFORM}")
if(MM_BUILD_CLI AND (NOT ANDROID OR (mm_android_api MATCHES "^[0-9]+$" AND mm_android_api GREATER_EQUAL 28)))
  find_package(nlohmann_json 3.10 QUIET)
  if(nlohmann_json_FOUND)
    add_subdirectory(multimodal)
  else()
    message(STATUS "multimodal frontend unavailable: nlohmann_json 3.10 or newer is required")
  endif()
endif()
