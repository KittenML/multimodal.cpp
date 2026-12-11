# Load with CMAKE_PROJECT_llama.cpp_INCLUDE for an Android TQ2_1 SDK.
if(NOT ANDROID)
  message(FATAL_ERROR "Use the Android NDK")
endif()
set(KITTEN_BUILD_CLI OFF)
add_subdirectory("${CMAKE_SOURCE_DIR}/vendor/kitten-text-processing" kitten-text-processing)

function(multimodal_add_android_tq2_sdk)
  if(NOT TARGET llama-common)
    message(FATAL_ERROR "Enable LLAMA_BUILD_COMMON")
  endif()
  find_path(ort_include onnxruntime_cxx_api.h PATHS "${MM_KT2_ANDROID_ORT_ROOT}/include"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  find_library(ort_library onnxruntime PATHS "${MM_KT2_ANDROID_ORT_ROOT}/lib"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  set(kitten_sources "${CMAKE_SOURCE_DIR}/tools/kitten-tts")
  set(sdk "${CMAKE_BINARY_DIR}/multimodal-sdk")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/kitten_tq2_cpu.h"
    "${sdk}/include/kitten_tq2_cpu.h" COPYONLY)
  configure_file("${CMAKE_SOURCE_DIR}/LICENSE" "${sdk}/share/NOTICE.llama" COPYONLY)
  configure_file("${CMAKE_SOURCE_DIR}/vendor/kitten-text-processing/LICENSE"
    "${sdk}/share/LICENSE.kitten-text-processing" COPYONLY)
  configure_file("${CMAKE_SOURCE_DIR}/vendor/kitten-text-processing/LICENSE-SACREMOSES"
    "${sdk}/share/LICENSE.sacremoses" COPYONLY)
  add_library(kitten_tq2_cpu SHARED
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/kitten_tq2_cpu.cpp"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/android_ort_decoder.cpp"
    "${kitten_sources}/assets.cpp" "${kitten_sources}/text.cpp")
  target_include_directories(kitten_tq2_cpu PRIVATE "${kitten_sources}"
    "${CMAKE_SOURCE_DIR}/vendor/nlohmann" "${ort_include}")
  target_compile_features(kitten_tq2_cpu PRIVATE cxx_std_20)
  target_compile_definitions(kitten_tq2_cpu PRIVATE KITTEN_TTS_NATIVE=0 KT2CPU_USE_ORT)
  target_link_libraries(kitten_tq2_cpu PRIVATE llama-common llama KittenTextProcessing::normalizer "${ort_library}")
  set_target_properties(kitten_tq2_cpu PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${sdk}/lib"
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endfunction()

cmake_language(DEFER CALL multimodal_add_android_tq2_sdk)
