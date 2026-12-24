if(NOT TARGET mm_kitten_lite_sdk)
  find_path(MM_KITTEN_NATIVE_INCLUDE kitten_tts08.h PATHS "${MM_KITTEN_NATIVE_ROOT}/include"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  find_library(MM_KITTEN_NATIVE_LIB kitten_tts08 PATHS "${MM_KITTEN_NATIVE_ROOT}/lib"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  add_library(mm_kitten_lite_sdk INTERFACE)
  target_include_directories(mm_kitten_lite_sdk SYSTEM INTERFACE "${MM_KITTEN_NATIVE_INCLUDE}")
  target_link_libraries(mm_kitten_lite_sdk INTERFACE "${MM_KITTEN_NATIVE_LIB}")
  # A static Linux or macOS Lite SDK built with OpenMP leaves its runtime symbols
  # for the final runner link (MSVC links its OpenMP runtime from the objects). Shared SDKs carry their runtime dependency.
  if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$" AND MM_KITTEN_NATIVE_LIB MATCHES "\\.a$")  # not iOS: its Lite library carries its own OpenMP runtime
    # Linux: the shared libgomp, which the recipes ship. The libgomp.a of Ubuntu (x86-64) and of the gcc image
    # (arm64) is not position independent and cannot go into libmultimodal.so.
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(mm_kitten_lite_sdk INTERFACE "$<LINK_ONLY:OpenMP::OpenMP_CXX>")
    endif()
  endif()
  if(ANDROID)
    # Static, so the package needs no libomp.so. Without OpenMP the `threads` option does nothing.
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(mm_kitten_lite_sdk INTERFACE "$<LINK_ONLY:OpenMP::OpenMP_CXX>")
    target_link_options(mm_kitten_lite_sdk INTERFACE -static-openmp)
  endif()
  target_compile_definitions(mm_kitten_lite_sdk INTERFACE MM_KITTEN_TEXT=1)
endif()
