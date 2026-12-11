# The Kokoro-82M plugin has CPU, CUDA, HIP and ARM backends.
# Each <dir>/backend.cmake (included when present) adds its sources with target_sources(mm_model_kokoro PRIVATE ...),
# links its libraries and defines MM_KOKORO_HAS_<DIR>=1 only when its toolchain is enabled (e.g. MM_GPU STREQUAL CUDA).
# The text front end is the out-of-process misaki helper pool (frontend/, GPL-isolated, implementation frames).
add_library(mm_model_kokoro OBJECT plugin.cc gguf_pack.cc frontend/g2p_helper.cc)
target_link_libraries(mm_model_kokoro PUBLIC mm_core_iface ${CMAKE_DL_LIBS})
mm_target(mm_model_kokoro)
set_target_properties(mm_model_kokoro PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
foreach(_kokoro_dir IN ITEMS cpu cuda hip arm)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_kokoro_dir}/backend.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/${_kokoro_dir}/backend.cmake")
  endif()
endforeach()
# kokoro-g2p: the C++ text front end (frontend/kokoro_g2p.cc + vendored audio.cpp G2P, Apache-2.0), one process per
# G2P helper; it lands next to multimodal-server (an Android app packages it and passes its path in g2p_cmd).
# eSpeak-ng and MeCab are dlopen()ed by this process only. iOS cannot spawn processes: no helper there.
if(NOT IOS)
  set(_kokoro_ac "${CMAKE_CURRENT_SOURCE_DIR}/frontend/third_party/audiocpp")
  add_executable(kokoro-g2p frontend/kokoro_g2p.cc gguf_pack.cc "${_kokoro_ac}/src/espeak_phonemizer.cpp"
    "${_kokoro_ac}/src/g2p_multilingual.cpp" "${PROJECT_SOURCE_DIR}/core/src/registry/json_lite.cc")
  target_include_directories(kokoro-g2p PRIVATE "${_kokoro_ac}/include")
  target_link_libraries(kokoro-g2p PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(kokoro-g2p PROPERTIES CXX_STANDARD 17)
  if(MSVC)
    target_compile_options(kokoro-g2p PRIVATE /O2 /utf-8)
    target_compile_definitions(kokoro-g2p PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  else()
    target_compile_options(kokoro-g2p PRIVATE -O2 -Wno-deprecated-declarations)
  endif()
  add_dependencies(mm_model_kokoro kokoro-g2p)
  install(TARGETS kokoro-g2p RUNTIME DESTINATION ${MM_EXE_INSTALL_DIR})
  # kokoro_gguf_check: GGUF-derived fast-path tensors vs the legacy converter files (correctness gate).
  add_executable(kokoro_gguf_check tools/kokoro_gguf_check.cc gguf_pack.cc)
  set_target_properties(kokoro_gguf_check PROPERTIES CXX_STANDARD 17)
endif()
