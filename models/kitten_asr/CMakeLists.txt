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

add_library(mm_model_kitten_asr OBJECT plugin.cc native.cc native_result.cc)
target_include_directories(mm_model_kitten_asr SYSTEM PRIVATE "${MM_KITTEN_ASR_INCLUDE}")
target_link_libraries(mm_model_kitten_asr PUBLIC mm_core_iface mm_voice "${MM_KITTEN_ASR_LIB}")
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
