# models/mithi/phone/frontend.cmake: the native Mithi text front end (Linux, macOS, Windows, Android, iOS).
# Included by models/mithi/phone/CMakeLists.txt (standalone x86 / Android NDK build), by phone/backend.cmake and, for
# the desktop engines, by models/mithi/CMakeLists.txt. Third-party sources (pinned tags and SHA-256) are in MFE_TP;
# third_party/fetch.cmake downloads them there when they are missing.
#   mithi_fe          static library, no GPL: Maya normaliser, misaki-C++ (spaCy en_core_web_sm port), Mithi glue,
#                     IndicBERT SentencePiece; talks to the GPL helper over pipes
#   multimodal-gpl-g2p  executable, GPL-3.0: espeak-ng 1.52.0 + phonemizer semantics (out of process, implementation)
#   mithi_fe_native   executable: drop-in for frontend/mithi_fe_helper.py (same JSON-lines protocol), no Python
#   mithi_fe_cli      parity / timing driver
set(MFE_DIR ${CMAKE_CURRENT_LIST_DIR})
set(MFE_TP "${MFE_DIR}/third_party/sources" CACHE PATH "third-party source root (models/mithi/phone/third_party/fetch.cmake)")
option(MFE_BUILD_GPL_HELPER "build the out-of-process espeak-ng helper (GPL-3.0)" ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT TARGET mfe_utf8proc)
  if(NOT EXISTS "${MFE_TP}/espeak-ng-1.52.0/CMakeLists.txt" OR NOT EXISTS "${MFE_TP}/include/nlohmann/json.hpp")
    set(TP "${MFE_TP}")
    include(${MFE_DIR}/third_party/fetch.cmake)
  endif()
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)  # sentencepiece 0.2.0 and pcre2 10.42 ask for less, which CMake 4 refuses

  add_library(mfe_utf8proc STATIC ${MFE_TP}/utf8proc-2.8.0/utf8proc.c)
  target_include_directories(mfe_utf8proc PUBLIC ${MFE_TP}/utf8proc-2.8.0)
  target_compile_definitions(mfe_utf8proc PUBLIC UTF8PROC_STATIC)

  set(PCRE2_BUILD_PCRE2_8 OFF CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_PCRE2_32 ON CACHE BOOL "" FORCE)
  set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
  set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
  set(PCRE2_STATIC_PIC ON CACHE BOOL "" FORCE)
  if(NOT TARGET pcre2-32-static)
    add_subdirectory(${MFE_TP}/pcre2-10.42 ${CMAKE_BINARY_DIR}/mfe_pcre2 EXCLUDE_FROM_ALL)
  endif()

  set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
  set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
  set(SPM_BUILD_TEST OFF CACHE BOOL "" FORCE)
  add_subdirectory(${MFE_TP}/sentencepiece-0.2.0 ${CMAKE_BINARY_DIR}/mfe_spm EXCLUDE_FROM_ALL)

  add_library(mithi_fe STATIC
    ${MFE_DIR}/frontend/pystr.cc ${MFE_DIR}/frontend/g2p_client.cc ${MFE_DIR}/frontend/spacy_en.cc
    ${MFE_DIR}/frontend/misaki_en.cc ${MFE_DIR}/frontend/maya_norm.cc ${MFE_DIR}/frontend/mithi_fe.cc)
  target_include_directories(mithi_fe PUBLIC ${MFE_DIR}/frontend ${MFE_TP}/include ${MFE_TP}/sentencepiece-0.2.0/src
    ${CMAKE_BINARY_DIR}/mfe_pcre2/interface ${CMAKE_BINARY_DIR}/mfe_pcre2)
  target_link_libraries(mithi_fe PUBLIC mfe_utf8proc pcre2-32-static sentencepiece-static)
  target_compile_features(mithi_fe PUBLIC cxx_std_17)
  if(ANDROID)
    target_link_libraries(mithi_fe PUBLIC log)  # sentencepiece logs through __android_log_write
  endif()
  if(MSVC)
    target_compile_options(mithi_fe PRIVATE /utf-8 /bigobj)  # the sources hold Indic text
  else()
    target_compile_options(mithi_fe PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-function)
  endif()
  if(WIN32)  # vc/windows_process.h, to start the eSpeak helper
    target_include_directories(mithi_fe PUBLIC ${MFE_DIR}/../../../core/include)
    target_compile_definitions(mithi_fe PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()

  add_executable(mithi_fe_cli ${MFE_DIR}/tools/mithi_fe_cli.cc)
  target_link_libraries(mithi_fe_cli PRIVATE mithi_fe)
  add_executable(mithi_fe_native ${MFE_DIR}/tools/mithi_fe_native.cc)
  target_link_libraries(mithi_fe_native PRIVATE mithi_fe)
  if(MSVC)
    target_compile_options(mithi_fe_cli PRIVATE /utf-8)
    target_compile_options(mithi_fe_native PRIVATE /utf-8)
  endif()
  if(ANDROID)
    target_link_options(mithi_fe_cli PRIVATE -static-libstdc++)
    target_link_options(mithi_fe_native PRIVATE -static-libstdc++)
  endif()

  if(MFE_BUILD_GPL_HELPER)
    foreach(_o USE_MBROLA USE_LIBSONIC USE_LIBPCAUDIO USE_KLATT USE_SPEECHPLAYER USE_ASYNC BUILD_TESTING)
      set(${_o} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(_mfe_bsl ${BUILD_SHARED_LIBS})
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)  # so espeak-ng's option() takes this value, and only here
    set(BUILD_SHARED_LIBS OFF)
    set(_mfe_testing ${CMAKE_TESTING_ENABLED})
    set(CMAKE_TESTING_ENABLED OFF)  # espeak-ng adds its tests whatever BUILD_TESTING says, and they are not built here
    add_subdirectory(${MFE_TP}/espeak-ng-1.52.0 ${CMAKE_BINARY_DIR}/mfe_espeak EXCLUDE_FROM_ALL)
    set(CMAKE_TESTING_ENABLED ${_mfe_testing})
    set(BUILD_SHARED_LIBS ${_mfe_bsl})
    # eSpeak holds its data path in 160 bytes (230 on Windows); a model pack in a user's cache can be longer
    target_compile_definitions(espeak-ng PRIVATE N_PATH_HOME=4096)
    # The reference espeak-ng (espeakng-loader 0.2.4) is an x86 build, where `char` is signed; on aarch64 it is
    # unsigned and espeak-ng's byte handling differs (s010: Odia U+0B71 spelled letter by letter on all 3 phones,
    # 49/50 adversarial calls). Build the helper's espeak-ng with signed char everywhere to match the reference.
    if(NOT MSVC)  # MSVC's char is signed already
      target_compile_options(espeak-ng PRIVATE -fsigned-char)
      target_compile_options(ucd PRIVATE -fsigned-char)
    endif()
    add_executable(multimodal-gpl-g2p ${MFE_DIR}/gpl_g2p/multimodal_gpl_g2p.cc)
    # link the archives only: espeak-ng's interface includes carry a compat/wchar.h that breaks C++ headers
    add_dependencies(multimodal-gpl-g2p espeak-ng ucd)
    target_include_directories(multimodal-gpl-g2p PRIVATE ${MFE_TP}/espeak-ng-1.52.0/src/include)
    target_link_libraries(multimodal-gpl-g2p PRIVATE $<TARGET_LINKER_FILE:espeak-ng> $<TARGET_LINKER_FILE:ucd>)
    if(MSVC)
      target_compile_options(multimodal-gpl-g2p PRIVATE /utf-8)
    else()
      target_compile_options(multimodal-gpl-g2p PRIVATE -fsigned-char)
      target_link_libraries(multimodal-gpl-g2p PRIVATE m)
    endif()
    if(WIN32)  # the archives are linked statically: without this their headers say __declspec(dllimport)
      target_compile_definitions(espeak-ng PRIVATE LIBESPEAK_NG_EXPORT)
      target_compile_definitions(multimodal-gpl-g2p PRIVATE LIBESPEAK_NG_EXPORT)
    endif()
    if(ANDROID)
      target_link_options(multimodal-gpl-g2p PRIVATE -static-libstdc++)
    endif()
  endif()
endif()
