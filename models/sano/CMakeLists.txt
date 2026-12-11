# SanoTTS piper-lite, voice amy at 22.05 kHz. GPL-3.0 weights and eSpeak-ng require MM_GPL=ON.
# Backend directories (cpu/, cuda/, hip/, arm/) register enabled sources through backend.cmake.
# The backend selected from lanes.json determines the model loader.
add_library(mm_model_sano OBJECT plugin.cc)
target_link_libraries(mm_model_sano PUBLIC mm_core_iface)
target_include_directories(mm_model_sano PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
mm_target(mm_model_sano)
set_target_properties(mm_model_sano PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
foreach(_vc_sano_dir IN ITEMS cpu cuda hip arm)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vc_sano_dir}/backend.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/${_vc_sano_dir}/backend.cmake")
  endif()
endforeach()
