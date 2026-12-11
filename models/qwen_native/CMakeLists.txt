set(MM_QWEN_NATIVE_SDK "" CACHE PATH "Prefix containing the pinned qwentts.cpp C API and libqwen")
find_path(MM_QWEN_NATIVE_INCLUDE qwen.h PATHS "${MM_QWEN_NATIVE_SDK}/include"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(MM_QWEN_NATIVE_LIBRARY qwen PATHS "${MM_QWEN_NATIVE_SDK}/lib" "${MM_QWEN_NATIVE_SDK}/lib64"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
add_library(mm_model_qwen_native OBJECT plugin.cc)
target_include_directories(mm_model_qwen_native SYSTEM PRIVATE "${MM_QWEN_NATIVE_INCLUDE}")
target_link_libraries(mm_model_qwen_native PUBLIC mm_core_iface "${MM_QWEN_NATIVE_LIBRARY}")
mm_target(mm_model_qwen_native)
