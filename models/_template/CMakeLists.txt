# Template for models/<name>/CMakeLists.txt (copy the directory, replace "template" with the model's name).
add_library(mm_model_template OBJECT plugin.cc)
target_link_libraries(mm_model_template PUBLIC mm_core_iface)
mm_target(mm_model_template)
set_target_properties(mm_model_template PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
