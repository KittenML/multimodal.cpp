# KittenTTS 0.8 and KittenTTS 2 (mini, nano, pico). MM_KITTEN_TTS_PLUGINS selects the plugins this directory builds:
#   kitten         The published ONNX graphs on ONNX Runtime (MM_KITTEN_ORT_ROOT). With MM_KITTEN_NATIVE_ROOT it takes
#                  text through the Lite engine's frontend. This is the release runner (packaging/runners.json).
#   kitten_native  The Lite engine (lite/) end to end on the CPU, from a native FP32 pack (MM_KITTEN_NATIVE_ROOT).
#   kitten2        KittenTTS 2 on the kt2n engine (kt2n/) with MM_GPU=CUDA or HIP, or on the TQ2_1 CPU SDK
#                  (MM_KT2CPU_ROOT, built from tq2/ in the publisher's llama.cpp project).
# The Lite SDK is lite/ built as its own project with KITTEN_BUILD_C_LIBRARY=ON (docs/build.md#kittentts).
set(MM_KITTEN_TTS_PLUGINS "kitten" CACHE STRING "KittenTTS plugins to build: kitten, kitten_native and/or kitten2")
foreach(_plugin IN LISTS MM_KITTEN_TTS_PLUGINS)
  if(NOT _plugin MATCHES "^(kitten|kitten_native|kitten2)$")
    message(FATAL_ERROR "MM_KITTEN_TTS_PLUGINS entry '${_plugin}' must be kitten, kitten_native or kitten2")
  endif()
endforeach()
if(NOT MM_KITTEN_TTS_PLUGINS)
  message(FATAL_ERROR "MM_KITTEN_TTS_PLUGINS is empty")
endif()

add_library(mm_model_kitten_tts OBJECT register.cc)
target_link_libraries(mm_model_kitten_tts PUBLIC mm_core_iface)
mm_target(mm_model_kitten_tts)

set(MM_KITTEN_NATIVE_ROOT "" CACHE PATH "Kitten Lite SDK prefix (models/kitten_tts/lite built with KITTEN_BUILD_C_LIBRARY)")
if(MM_KITTEN_NATIVE_ROOT)
  include(lite_sdk.cmake)
  target_link_libraries(mm_model_kitten_tts PUBLIC mm_kitten_lite_sdk)
endif()

if("kitten" IN_LIST MM_KITTEN_TTS_PLUGINS)
  set(MM_KITTEN_ORT_ROOT "" CACHE PATH "ONNX Runtime SDK for KittenTTS")
  if(NOT MM_KITTEN_ORT_ROOT)
    message(FATAL_ERROR "The kitten plugin requires MM_KITTEN_ORT_ROOT")
  endif()
  find_path(MM_KITTEN_ORT_INCLUDE onnxruntime_cxx_api.h
    PATHS "${MM_KITTEN_ORT_ROOT}/include" "${MM_KITTEN_ORT_ROOT}/headers"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  find_library(MM_KITTEN_ORT_LIB onnxruntime
    PATHS "${MM_KITTEN_ORT_ROOT}/lib" "${MM_KITTEN_ORT_ROOT}/jni/arm64-v8a"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  if(WIN32)
    find_file(MM_KITTEN_ORT_DLL onnxruntime.dll
      PATHS "${MM_KITTEN_ORT_ROOT}/lib" "${MM_KITTEN_ORT_ROOT}/bin"
      NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  endif()
  target_sources(mm_model_kitten_tts PRIVATE plugin.cc)
  target_link_libraries(mm_model_kitten_tts PUBLIC ${CMAKE_DL_LIBS})  # cuda_graph.h opens libkt08_cuda.so
  target_include_directories(mm_model_kitten_tts SYSTEM PRIVATE "${MM_KITTEN_ORT_INCLUDE}")
  target_link_libraries(mm_model_kitten_tts PUBLIC "${MM_KITTEN_ORT_LIB}")
  target_compile_definitions(mm_model_kitten_tts PRIVATE MM_KITTEN_TTS_ONNX=1)
endif()

if("kitten_native" IN_LIST MM_KITTEN_TTS_PLUGINS)
  if(NOT MM_KITTEN_NATIVE_ROOT)
    message(FATAL_ERROR "The kitten_native plugin requires MM_KITTEN_NATIVE_ROOT")
  endif()
  target_sources(mm_model_kitten_tts PRIVATE native_plugin.cc)
  target_compile_definitions(mm_model_kitten_tts PRIVATE MM_KITTEN_TTS_NATIVE=1)
  if(APPLE)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(mm_model_kitten_tts PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

if("kitten2" IN_LIST MM_KITTEN_TTS_PLUGINS)
  if(MM_GPU MATCHES "^(CUDA|HIP)$" AND NOT ANDROID)
    set(MM_KT2N_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kt2n" CACHE PATH "Path to the KittenTTS 2 GPU engine")
    if(MM_KT2N_SOURCE_DIR STREQUAL "")
      set(MM_KT2N_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kt2n")
    endif()
    if(NOT EXISTS "${MM_KT2N_SOURCE_DIR}/include/kt2n/engine.h")
      message(FATAL_ERROR "KittenTTS 2 engine headers missing in MM_KT2N_SOURCE_DIR=${MM_KT2N_SOURCE_DIR}")
    endif()
    set(KT2N_BUILD_TEXT ON)
    if(MM_GPU STREQUAL "HIP")
      set(KT2N_HIP ON)
      set(KT2N_CUDA OFF)
      set(KT2N_HIP_ARCHS "${CMAKE_HIP_ARCHITECTURES}")
    else()
      set(KT2N_HIP OFF)
      set(KT2N_CUDA ON)
      set(KT2N_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    add_subdirectory("${MM_KT2N_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/kt2n" EXCLUDE_FROM_ALL)
    set(_kitten2_source kt2n_plugin.cc)
    target_link_libraries(mm_model_kitten_tts PUBLIC kt2n_engine kt2n_cli_core)
    # The engine subdirectory is EXCLUDE_FROM_ALL, so its own install rules never run.
    if(MM_INSTALL_RUNNER)
      install(TARGETS kt2n_engine LIBRARY DESTINATION "${MM_EXE_INSTALL_DIR}" NAMELINK_SKIP
        RUNTIME DESTINATION "${MM_EXE_INSTALL_DIR}")
    endif()
  elseif(MM_GPU STREQUAL "OFF" AND UNIX)
    set(MM_KT2CPU_ROOT "" CACHE PATH "Prefix containing the KittenTTS 2 TQ2_1 CPU SDK")
    if(NOT MM_KT2CPU_ROOT)
      message(FATAL_ERROR "Set MM_KT2CPU_ROOT to the KittenTTS 2 TQ2_1 CPU SDK prefix")
    endif()
    find_path(MM_KT2CPU_INCLUDE kitten_tq2_cpu.h PATHS "${MM_KT2CPU_ROOT}/include"
      NO_CACHE NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(MM_KT2CPU_LIBRARY kitten_tq2_cpu PATHS "${MM_KT2CPU_ROOT}/lib"
      NO_CACHE NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    if(ANDROID)
      set(MM_KT2_ANDROID_ORT_ROOT "" CACHE PATH "The Android ONNX Runtime SDK used by KittenTTS 2")
      if(NOT EXISTS "${MM_KT2_ANDROID_ORT_ROOT}/lib/libonnxruntime.so")
        message(FATAL_ERROR "Set MM_KT2_ANDROID_ORT_ROOT to the Android ONNX Runtime SDK used by KittenTTS 2")
      endif()
    endif()
    set(_kitten2_source tq2_plugin.cc)
    target_include_directories(mm_model_kitten_tts SYSTEM PRIVATE "${MM_KT2CPU_INCLUDE}")
    target_link_libraries(mm_model_kitten_tts PUBLIC "${MM_KT2CPU_LIBRARY}")
  else()
    message(FATAL_ERROR "The kitten2 plugin requires the Linux CUDA or HIP build, or a CPU SDK")
  endif()
  target_sources(mm_model_kitten_tts PRIVATE ${_kitten2_source})
  set_source_files_properties(${_kitten2_source} PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fvisibility=hidden;-fvisibility-inlines-hidden>")
  target_compile_definitions(mm_model_kitten_tts PRIVATE MM_KITTEN_TTS_KITTEN2=1)
endif()
