# Load with CMAKE_PROJECT_llama.cpp_INCLUDE in the publisher's CPU project.
function(multimodal_add_tq2_cpu_sdk)
  if(NOT TARGET kitten-decoder OR NOT TARGET kitten-text)
    message(FATAL_ERROR "Enable the publisher's KITTEN_CPU and LLAMA_BUILD_KITTEN_TTS options")
  endif()

  set(kitten_sources "${CMAKE_SOURCE_DIR}/tools/kitten-tts")
  set(sdk "${CMAKE_BINARY_DIR}/multimodal-sdk")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/kitten_tq2_cpu.h"
    "${sdk}/include/kitten_tq2_cpu.h" COPYONLY)
  add_library(kitten_tq2_cpu SHARED
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/kitten_tq2_cpu.cpp" "${kitten_sources}/assets.cpp")
  target_include_directories(kitten_tq2_cpu PRIVATE
    "${kitten_sources}" "${CMAKE_SOURCE_DIR}/vendor/nlohmann")
  target_compile_features(kitten_tq2_cpu PRIVATE cxx_std_20)
  target_compile_definitions(kitten_tq2_cpu PRIVATE KITTEN_TTS_NATIVE=0)
  target_link_libraries(kitten_tq2_cpu PRIVATE llama-common llama kitten-text kitten-decoder)
  set_target_properties(kitten_tq2_cpu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${sdk}/lib"
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endfunction()

cmake_language(DEFER CALL multimodal_add_tq2_cpu_sdk)
