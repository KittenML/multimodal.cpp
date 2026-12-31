# Multimodal.cpp Mithi CPU engine (library + CLI). Standalone or as a subdirectory.
#   cmake -S models/mithi/engine -B build/mithi -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build/mithi
# Needs: nlohmann-json3-dev, OpenMP, the tts08 engine (models/kitten_tts/tts08, built static with its own flags).
cmake_minimum_required(VERSION 3.18)
project(mithi_engine CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
get_filename_component(_repo "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(TTS08_DIR "${_repo}/models/kitten_tts/tts08" CACHE PATH "models/kitten_tts/tts08")

find_package(OpenMP REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
find_package(Threads REQUIRED)

if(NOT TARGET kitten_tts08)
  # tts08 C library target built static (all engine sources, its own -O3 flags); whole-archive keeps the
  # self-registering CPU backend object. kitten/tts08 numerics are untouched (no engine source is modified).
  set(KITTEN_BUILD_C_LIBRARY ON CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(KITTEN_BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
  set(ENABLE_CUDA OFF CACHE BOOL "" FORCE)
  add_subdirectory(${TTS08_DIR} tts08 EXCLUDE_FROM_ALL)
endif()

add_library(mithi_engine STATIC src/model.cc src/engine.cc src/frontend.cc)
# InferenceModel::share_weights_from (models/kitten_tts/tts08/src/engine/weight_share.cpp, from the Kokoro CPU lane) is not
# part of the kitten_tts08 library target. Compile that one TU with kitten_tts08's own definitions, options and include
# directories (so the class layout matches) into a small STATIC library linked after mithi_engine: a static library
# member is only pulled while the symbol is still undefined, so a build that also links the kokoro plugin's
# mm_kokoro_static (which carries the same TU) gets exactly one definition from whichever comes first, and mithi_cli
# (which never links mm_kokoro_static) always gets it.
set(_wshare "${TTS08_DIR}/src/engine/weight_share.cpp")
if(EXISTS "${_wshare}")
  add_library(mithi_tts08_wshare STATIC "${_wshare}")
  target_compile_definitions(mithi_tts08_wshare PRIVATE $<TARGET_PROPERTY:kitten_tts08,COMPILE_DEFINITIONS>)
  target_compile_options(mithi_tts08_wshare PRIVATE $<TARGET_PROPERTY:kitten_tts08,COMPILE_OPTIONS>)
  target_include_directories(mithi_tts08_wshare PRIVATE $<TARGET_PROPERTY:kitten_tts08,INCLUDE_DIRECTORIES>)
  target_link_libraries(mithi_tts08_wshare PRIVATE OpenMP::OpenMP_CXX)
  set_target_properties(mithi_tts08_wshare PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                        VISIBILITY_INLINES_HIDDEN ON)
  target_link_libraries(mithi_engine PUBLIC mithi_tts08_wshare)
endif()
target_include_directories(mithi_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                           PRIVATE ${TTS08_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src "${_repo}/core/include")
target_link_libraries(mithi_engine PUBLIC "$<LINK_LIBRARY:WHOLE_ARCHIVE,kitten_tts08>" OpenMP::OpenMP_CXX
                      nlohmann_json::nlohmann_json Threads::Threads)
# -ffp-contract=off keeps the scalar float/double glue (decode(), SineGen, sampler, LayerNorm) rounding exactly as
# written, like the reference; explicit FMA intrinsics stay FMAs.
if(MSVC)
  target_compile_options(mithi_engine PRIVATE /O2 /fp:strict)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(mithi_engine PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(mithi_engine PRIVATE -O3 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(mithi_engine PRIVATE -mavx2 -mfma)
  endif()
endif()

add_executable(mithi_cli tools/mithi_cli.cc)
target_link_libraries(mithi_cli PRIVATE mithi_engine)
