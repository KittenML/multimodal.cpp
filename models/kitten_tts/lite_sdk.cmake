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
    # arm64: link libgomp statically (the compiler knows where its libgomp.a is), so the runner needs no libgomp.so.1.
    # x86-64: Ubuntu's libgomp.a is not PIC and cannot go into libmultimodal.so; the recipe ships libgomp.so.1 instead.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT OpenMP_gomp_LIBRARY AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libgomp.a
        OUTPUT_VARIABLE MM_LIBGOMP_A OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(IS_ABSOLUTE "${MM_LIBGOMP_A}" AND EXISTS "${MM_LIBGOMP_A}")
        set(OpenMP_gomp_LIBRARY "${MM_LIBGOMP_A}" CACHE FILEPATH "static libgomp")
      endif()
    endif()
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(mm_kitten_lite_sdk INTERFACE "$<LINK_ONLY:OpenMP::OpenMP_CXX>")
    endif()
  endif()
  target_compile_definitions(mm_kitten_lite_sdk INTERFACE MM_KITTEN_TEXT=1)
endif()
