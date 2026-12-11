# Used only when models/turbo/CMakeLists.txt is the turbo-cuda variant (one backend directory per build defines
# mm_model_turbo). The shared plugin build uses backend.cmake.
add_library(mm_model_turbo OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/plugin_cpu.cc)
target_link_libraries(mm_model_turbo PUBLIC mm_core_iface)
mm_target(mm_model_turbo)
set_target_properties(mm_model_turbo PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
include(${CMAKE_CURRENT_SOURCE_DIR}/backend.cmake)
