# Windows, Android and iPhone build of the two static libraries that the KittenTTS 2 engine's text normaliser links (fst and
# pcre2-8), with the license texts the package carries. Linux and macOS use tools/build_kt2n_text_deps.sh, which pins
# the same sources. Build the "install" target, then configure with -DKT2N_TEXT_DEPS=PREFIX.
cmake_minimum_required(VERSION 3.28)
project(kt2n_text_deps LANGUAGES C CXX)
include(FetchContent)

set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT ON CACHE BOOL "" FORCE)
if(IOS)  # an iPhone app may not run memory it has written
  set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
endif()
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)  # PCRE2 10.42 asks for an older CMake than CMake 4 accepts

# openfst.org refuses some cloud hosts, so OpenFst has a mirror.
FetchContent_Declare(openfst
  URL "https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-1.8.3.tar.gz?download=1"
      "https://src.fedoraproject.org/repo/pkgs/openfst/openfst-1.8.3.tar.gz/sha512/26717ee019a05412d29ea611af651a443823999aab4e9834d2da7ce67d9aa1434ccacbcd19c0247386129272ddaec286f608be4d118ebef68d74c29a3b861d54/openfst-1.8.3.tar.gz"
  URL_HASH SHA256=077714159d5cf3e38a80b6c6656d3ccc2c8b8b6c50bb41bb65c5fec10796bf53
  DOWNLOAD_NAME openfst-1.8.3.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(pcre2
  URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz
  URL_HASH SHA256=c33b418e3b936ee3153de2c61cc638e7e4fe3156022a5c77d0711bcbb9d64f1f
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(openfst pcre2)

set(_fst "${openfst_SOURCE_DIR}/src")
# OpenFst 1.8.3 calls std::shared_ptr::unique(), which C++20 removed and MSVC's library no longer has.
foreach(_header IN ITEMS edit-fst.h impl-to-fst.h symbol-table.h)
  file(READ "${_fst}/include/fst/${_header}" _text)
  string(REGEX REPLACE "([a-z]+_)\\.unique\\(\\)" "(\\1.use_count() == 1)" _text "${_text}")
  file(WRITE "${_fst}/include/fst/${_header}" "${_text}")
endforeach()
# Its bi-table.h names a member that does not exist, in a function nothing calls; newer Clang refuses that.
file(READ "${_fst}/include/fst/bi-table.h" _text)
string(REPLACE "selector_(table.s_)" "selector_(table.selector_)" _text "${_text}")
file(WRITE "${_fst}/include/fst/bi-table.h" "${_text}")
add_library(fst STATIC
  "${_fst}/lib/compat.cc" "${_fst}/lib/encode.cc" "${_fst}/lib/flags.cc" "${_fst}/lib/fst.cc"
  "${_fst}/lib/fst-types.cc" "${_fst}/lib/mapped-file.cc" "${_fst}/lib/properties.cc"
  "${_fst}/lib/symbol-table.cc" "${_fst}/lib/symbol-table-ops.cc" "${_fst}/lib/weight.cc" "${_fst}/lib/util.cc")
target_include_directories(fst PRIVATE "${_fst}/include")
target_compile_features(fst PRIVATE cxx_std_17)
target_compile_definitions(fst PRIVATE FST_NO_DYNAMIC_LINKING NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
if(MSVC)
  target_compile_options(fst PRIVATE /utf-8 /bigobj)
endif()

install(TARGETS fst ARCHIVE DESTINATION lib)
install(DIRECTORY "${_fst}/include/fst" DESTINATION include FILES_MATCHING PATTERN "*.h" PATTERN "*.inc")
# PCRE2 installs its own headers and library; on Windows the library goes in under the name the engine links.
if(WIN32)
  install(FILES "$<TARGET_FILE:pcre2-8-static>" DESTINATION lib RENAME pcre2-8.lib)
endif()

install(FILES "${openfst_SOURCE_DIR}/COPYING" DESTINATION share/licenses/openfst)
install(FILES "${pcre2_SOURCE_DIR}/LICENCE" DESTINATION share/licenses/pcre2)
install(FILES ../LICENSE ../NOTICE DESTINATION share/licenses/kitten-tts-kt2n)
install(DIRECTORY ../licenses DESTINATION share/licenses/kitten-tts-kt2n)
