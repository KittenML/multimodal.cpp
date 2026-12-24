# The GGUF weight loader (pack_file.h) that the native ggml plugins share.
if(NOT TARGET mm_gguf_pack)
  add_library(mm_gguf_pack STATIC "${CMAKE_CURRENT_LIST_DIR}/pack_file.cc")
  target_link_libraries(mm_gguf_pack PUBLIC ggml::ggml)
  mm_target(mm_gguf_pack)
  set_target_properties(mm_gguf_pack PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endif()
