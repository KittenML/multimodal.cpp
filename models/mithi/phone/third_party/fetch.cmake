# Fetch the third-party sources of the native Mithi front end into TP (default: sources/ next to this script):
#   cmake [-DTP=dir] [-DLICENSES=dir] -P fetch.cmake        (frontend.cmake also includes it when they are missing)
# CMake only, so Linux, macOS and Windows run the same steps. Not vendored in the repo (size); every archive is pinned
# by release tag and SHA-256.
#   utf8proc 2.8.0      MIT        Unicode 15.0.0 = Python 3.12's unicodedata (NFKD, categories, combining classes)
#   sentencepiece 0.2.0 Apache-2.0 IndicBERT tokenizer (same unigram model file as the Python package)
#   pcre2 10.42         BSD-3      spaCy tokenizer regexes (10.42: \w = \p{L}\p{N}_ under UCP, like Python re)
#   nlohmann/json 3.11.3 MIT       data files
#   espeak-ng 1.52.0    GPL-3.0    ONLY linked into the out-of-process helper (gpl_g2p/), never into the front end
if(NOT TP)
  set(TP "${CMAKE_CURRENT_LIST_DIR}/sources")
endif()
get_filename_component(TP "${TP}" ABSOLUTE)

function(mfe_get file url sha256)  # keeps a file that already has this hash; fails on any other content
  file(DOWNLOAD "${url}" "${TP}/src/${file}" EXPECTED_HASH SHA256=${sha256} STATUS status)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "cannot download ${url}: ${status}")
  endif()
endfunction()

mfe_get(utf8proc-2.8.0.tar.gz https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.8.0.tar.gz
  a0a60a79fe6f6d54e7d411facbfcc867a6e198608f2cd992490e46f04b1bcecc)
mfe_get(sentencepiece-0.2.0.tar.gz https://github.com/google/sentencepiece/archive/refs/tags/v0.2.0.tar.gz
  9970f0a0afee1648890293321665e5b2efa04eaec9f1671fcf8048f456f5bb86)
mfe_get(pcre2-10.42.tar.gz https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz
  c33b418e3b936ee3153de2c61cc638e7e4fe3156022a5c77d0711bcbb9d64f1f)
mfe_get(json-3.11.3.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
  9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6)
mfe_get(espeak-ng-1.52.0.tar.gz https://github.com/espeak-ng/espeak-ng/archive/refs/tags/1.52.0.tar.gz
  bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23)

foreach(name utf8proc-2.8.0 sentencepiece-0.2.0 pcre2-10.42 espeak-ng-1.52.0)
  if(NOT IS_DIRECTORY "${TP}/${name}")  # unpack aside, then rename: an interrupted run leaves no half tree
    file(REMOVE_RECURSE "${TP}/unpack")
    file(ARCHIVE_EXTRACT INPUT "${TP}/src/${name}.tar.gz" DESTINATION "${TP}/unpack")
    file(RENAME "${TP}/unpack/${name}" "${TP}/${name}")
    file(REMOVE_RECURSE "${TP}/unpack")
  endif()
endforeach()
file(COPY_FILE "${TP}/src/json-3.11.3.hpp" "${TP}/src/json.hpp")
file(COPY "${TP}/src/json.hpp" DESTINATION "${TP}/include/nlohmann")

if(LICENSES)  # what a release package ships with the programs built from these sources
  file(GLOB espeak_licenses "${TP}/espeak-ng-1.52.0/COPYING*")
  file(COPY ${espeak_licenses} DESTINATION "${LICENSES}/espeak-ng")
  file(COPY "${TP}/utf8proc-2.8.0/LICENSE.md" DESTINATION "${LICENSES}/utf8proc")
  file(COPY "${TP}/pcre2-10.42/LICENCE" DESTINATION "${LICENSES}/pcre2")
  file(COPY "${TP}/sentencepiece-0.2.0/LICENSE" DESTINATION "${LICENSES}/sentencepiece")
  foreach(part absl darts_clone esaxx protobuf-lite)
    file(COPY_FILE "${TP}/sentencepiece-0.2.0/third_party/${part}/LICENSE" "${LICENSES}/sentencepiece/LICENSE.${part}")
  endforeach()
endif()
