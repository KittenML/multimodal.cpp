if(NOT TARGET mm_kitten_lite_sdk)
  find_path(MM_KITTEN_NATIVE_INCLUDE kitten_tts08.h PATHS "${MM_KITTEN_NATIVE_ROOT}/include"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  find_library(MM_KITTEN_NATIVE_LIB kitten_tts08 PATHS "${MM_KITTEN_NATIVE_ROOT}/lib"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  add_library(mm_kitten_lite_sdk INTERFACE)
  target_include_directories(mm_kitten_lite_sdk SYSTEM INTERFACE "${MM_KITTEN_NATIVE_INCLUDE}")
  target_link_libraries(mm_kitten_lite_sdk INTERFACE "${MM_KITTEN_NATIVE_LIB}")
  target_compile_definitions(mm_kitten_lite_sdk INTERFACE MM_KITTEN_TEXT=1)
endif()
