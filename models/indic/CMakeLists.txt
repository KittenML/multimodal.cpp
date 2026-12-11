# IndicConformer 600M multilingual, with CTC and RNNT heads.
# Backend directories (cpu/, cuda/, hip/, phone/) register enabled sources through backend.cmake.
# The backend selected from lanes.json determines the model loader.
add_library(mm_model_indic OBJECT plugin.cc)
target_link_libraries(mm_model_indic PUBLIC mm_core_iface)
target_include_directories(mm_model_indic PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
mm_target(mm_model_indic)
set_target_properties(mm_model_indic PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
foreach(_vc_indic_dir IN ITEMS cpu cuda hip phone ggml)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vc_indic_dir}/backend.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/${_vc_indic_dir}/backend.cmake")
  endif()
endforeach()
