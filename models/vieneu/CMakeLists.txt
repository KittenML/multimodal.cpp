# VieNeu-TTS v3 Turbo uses a 12-layer backbone, 16-step acoustic decoder and MOSS-Audio-Tokenizer-Nano codec at 48 kHz.
# Backend directories (cpu/, cuda/, hip/, arm/) register enabled sources through backend.cmake.
# The backend selected from lanes.json determines the model loader.
add_library(mm_model_vieneu OBJECT plugin.cc)
target_link_libraries(mm_model_vieneu PUBLIC mm_core_iface)
target_include_directories(mm_model_vieneu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
mm_target(mm_model_vieneu)
set_target_properties(mm_model_vieneu PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
foreach(_vc_vieneu_dir IN ITEMS cpu cuda hip arm)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vc_vieneu_dir}/backend.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/${_vc_vieneu_dir}/backend.cmake")
  endif()
endforeach()
