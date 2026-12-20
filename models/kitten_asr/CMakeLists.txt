if(NOT UNIX AND NOT WIN32)
  message(FATAL_ERROR "The KittenASR native plugin requires Linux, macOS, Android, or Windows")
endif()

set(MM_KITTEN_ASR_ROOT "" CACHE PATH "KittenASR SDK prefix (tools/build_kitten_asr_sdk.sh builds it from kasr/)")
if(NOT MM_KITTEN_ASR_ROOT)
  message(FATAL_ERROR "The kitten_asr plugin requires MM_KITTEN_ASR_ROOT")
endif()
find_path(MM_KITTEN_ASR_INCLUDE kasr.h PATHS "${MM_KITTEN_ASR_ROOT}/include"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(MM_KITTEN_ASR_LIB kasr PATHS "${MM_KITTEN_ASR_ROOT}/lib"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)

# SDKs may omit the optional batch symbol without changing the API version.
# Preserve serial compatibility with those installed libraries.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
function(mm_check_kitten_asr_batch)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES "${MM_KITTEN_ASR_INCLUDE}")
  set(CMAKE_REQUIRED_LIBRARIES "${MM_KITTEN_ASR_LIB}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  unset(MM_KITTEN_ASR_HAS_BATCH CACHE)
  check_cxx_source_compiles([=[
    #include <kasr.h>
    int main() {
      return kasr_transcribe_batch(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr);
    }
  ]=] MM_KITTEN_ASR_HAS_BATCH)
  cmake_pop_check_state()
endfunction()
mm_check_kitten_asr_batch()

add_library(mm_model_kitten_asr OBJECT plugin.cc native.cc native_result.cc)
target_include_directories(mm_model_kitten_asr SYSTEM PRIVATE "${MM_KITTEN_ASR_INCLUDE}")
target_link_libraries(mm_model_kitten_asr PUBLIC mm_core_iface "${MM_KITTEN_ASR_LIB}")
if(MM_KITTEN_ASR_HAS_BATCH)
  target_compile_definitions(mm_model_kitten_asr PRIVATE MM_KITTEN_ASR_HAS_BATCH=1)
endif()
mm_target(mm_model_kitten_asr)

if(WIN32)
  find_file(MM_KITTEN_ASR_DLL kasr.dll PATHS "${MM_KITTEN_ASR_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
  install(FILES "${MM_KITTEN_ASR_DLL}" DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
  install(FILES "${MM_KITTEN_ASR_LIB}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
install(FILES
  "${MM_KITTEN_ASR_ROOT}/share/licenses/kitten-asr/LICENSE-kitten-asr"
  "${MM_KITTEN_ASR_ROOT}/share/licenses/kitten-asr/NOTICE-kitten-asr"
  "${MM_KITTEN_ASR_ROOT}/share/licenses/kitten-asr/LICENSE-llama.cpp"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/kitten-asr)
