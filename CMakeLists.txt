cmake_minimum_required(VERSION 3.28)
project(multimodal
  VERSION 0.1.7
  DESCRIPTION "Multimodal.cpp native inference for speech, images, and video"
  LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(MultimodalOptions)   # MM_GPU, MM_CPU_ISA, MM_MODELS, MM_GPL, tests
include(MultimodalToolchain) # languages, exact numerics, ISA flags, mm_cuda_target / mm_cpu_target helpers

include(GNUInstallDirs)
set(MM_INSTALL_RUNNER "" CACHE STRING "Install the server and its libraries as this multimodal runner")
set(MM_INSTALL_SDK_DIRS "" CACHE STRING "SDK prefixes to install beside the multimodal runner")
if(MM_INSTALL_RUNNER)
  if(NOT MM_INSTALL_RUNNER MATCHES "^[a-z0-9][a-z0-9-]*$")
    message(FATAL_ERROR "MM_INSTALL_RUNNER must be a lowercase runner name")
  endif()
  set(CMAKE_INSTALL_BINDIR "libexec/multimodal/${MM_INSTALL_RUNNER}")
  set(CMAKE_INSTALL_LIBDIR "${CMAKE_INSTALL_BINDIR}")
  set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME MultimodalRunner)
endif()
set(MM_INSTALL_ORIGIN "$ORIGIN")
if(APPLE)
  set(MM_INSTALL_ORIGIN "@loader_path")
endif()
if(MM_INSTALL_RUNNER)
  set(MM_EXE_INSTALL_RPATH "${MM_INSTALL_ORIGIN}")
  set(CMAKE_INSTALL_RPATH "${MM_INSTALL_ORIGIN}")
else()
  file(RELATIVE_PATH _vc_install_lib_from_bin "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
  set(MM_EXE_INSTALL_RPATH "${MM_INSTALL_ORIGIN}/${_vc_install_lib_from_bin}")
endif()
set(MM_EXE_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")

# Kokoro and Mithi use the shared CPU executor.
if(MM_WITH_TTS08)
  set(ENABLE_CUDA OFF)
  set(ENABLE_NATIVE_ARCH OFF)
  set(KITTEN_BUILD_PYTHON_MODULE OFF)
  set(KITTEN_BUILD_EXTRAS OFF)
  if(MM_CPU_ISA STREQUAL "AVX2")
    set(ENABLE_X86_AVX2 ON)
  elseif(MM_CPU_ISA STREQUAL "NEON")
    set(ENABLE_ARM_ISA_DISPATCH ON)
  endif()
  if("mithi" IN_LIST MM_MODELS)
    set(KITTEN_BUILD_C_LIBRARY ON)
  endif()
  if(APPLE AND NOT IOS AND "kokoro" IN_LIST MM_MODELS AND NOT DEFINED KITTEN_ACCELERATE)
    set(KITTEN_ACCELERATE ON)  # Kokoro's CPU engine turns it on at run time on SME2 Macs
  endif()
  add_subdirectory(models/kitten_tts/tts08 "${CMAKE_BINARY_DIR}/tts08" EXCLUDE_FROM_ALL)
endif()

if(MM_BUILD_TESTS)
  enable_testing()
endif()

find_package(Threads REQUIRED)
set(MM_EDGE_WAN_SDK "" CACHE PATH "Prefix with the independent Edge-dit Wan C API")
# Usage requirements every Multimodal.cpp target shares: the public and internal headers (core/include).
add_library(mm_core_iface INTERFACE)
target_include_directories(mm_core_iface INTERFACE "${PROJECT_SOURCE_DIR}/core/include"
  "${PROJECT_SOURCE_DIR}/core/platform/include")
target_compile_features(mm_core_iface INTERFACE cxx_std_20)
target_link_libraries(mm_core_iface INTERFACE Threads::Threads)
if(MM_SANITIZE_FLAGS)  # every Multimodal.cpp link (shared library, tests, tools) needs the sanitizer runtimes
  target_link_options(mm_core_iface INTERFACE ${MM_SANITIZE_FLAGS})
endif()

add_subdirectory(kernels)
if(ANDROID AND "mithi" IN_LIST MM_MODELS)
  # Use headers from a pinned source so cross-compilation avoids host include directories.
  include(FetchContent)
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03
    OVERRIDE_FIND_PACKAGE)
  FetchContent_MakeAvailable(nlohmann_json)
endif()
# The voice detector (Silero VAD): the server cuts recordings with it, and KittenASR asks it whether anybody speaks.
add_library(mm_voice STATIC server/src/voice_detector.cc)
target_include_directories(mm_voice PUBLIC server/src)
target_link_libraries(mm_voice PUBLIC mm_core_iface)
set_target_properties(mm_voice PROPERTIES POSITION_INDEPENDENT_CODE ON)
mm_target(mm_voice)
add_subdirectory(models)      # plugins; must precede core (core links the enabled plugins)
add_subdirectory(core)
add_subdirectory(tools)
option(MM_BUILD_SERVER "Build multimodal-server (needs Boost >= 1.74 and nlohmann_json)" OFF)
if(MM_BUILD_SERVER)
  add_subdirectory(server)
  if(MM_INSTALL_RUNNER)
    install(FILES config/lanes.json config/silero_vad_16k.safetensors DESTINATION libexec/multimodal/share/multimodal)
  else()
    install(FILES config/lanes.json config/silero_vad_16k.safetensors DESTINATION share/multimodal)
  endif()
endif()
include(MultimodalPackaging)
if(MM_BUILD_TESTS)
  add_subdirectory(tests)
endif()

# Windows reads a program's arguments, paths and environment variables in the machine's ANSI code page unless its
# manifest asks for UTF-8, so a user folder such as C:\Users\jörg cannot be opened. Every program built here asks.
function(mm_utf8_programs directory)
  get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "EXECUTABLE")
      target_sources(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tools/multimodal/utf8.manifest")
    endif()
  endforeach()
  get_property(subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(subdirectory IN LISTS subdirectories)
    mm_utf8_programs("${subdirectory}")
  endforeach()
endfunction()
if(WIN32)
  mm_utf8_programs("${PROJECT_SOURCE_DIR}")  # last, so that every target exists
endif()

mm_print_summary()
