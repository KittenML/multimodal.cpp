# Chatterbox Turbo uses the GPT-2-medium T3 speech-token LM, S3Gen meanflow decoder and HiFT vocoder.
# Backend directories (cpu/, cuda/, hip/) register enabled sources through backend.cmake.
# The backend selected from lanes.json determines the model loader.
add_library(mm_model_turbo OBJECT plugin.cc)
target_link_libraries(mm_model_turbo PUBLIC mm_core_iface)
target_include_directories(mm_model_turbo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
mm_target(mm_model_turbo)
set_target_properties(mm_model_turbo PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(WIN32)
  message(STATUS "turbo: Native backends are unavailable on Windows. For Chatterbox Turbo, build ggml_tts with the audio.cpp SDK and select chatterbox-turbo-ggml (see docs/build.md#development-builds).")
else()
  foreach(_vc_turbo_dir IN ITEMS cpu cuda hip)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vc_turbo_dir}/backend.cmake")
      include("${CMAKE_CURRENT_SOURCE_DIR}/${_vc_turbo_dir}/backend.cmake")
    endif()
  endforeach()
endif()
