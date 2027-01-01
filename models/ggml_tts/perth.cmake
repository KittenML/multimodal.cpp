# The Perth watermark (perth.h) that the Chatterbox models share.
if(NOT TARGET mm_perth)
  add_library(mm_perth STATIC "${CMAKE_CURRENT_LIST_DIR}/perth.cc")
  target_link_libraries(mm_perth PUBLIC mm_core_iface)
  mm_target(mm_perth)
  set_target_properties(mm_perth PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endif()
