#!/bin/bash
# Fetch the third-party sources of the native Mithi front end to the sources directory next to this script.
# Not vendored in the repo (size); every archive is pinned by release tag and SHA-256.
#   utf8proc 2.8.0      MIT        Unicode 15.0.0 = Python 3.12's unicodedata (NFKD, categories, combining classes)
#   sentencepiece 0.2.0 Apache-2.0 IndicBERT tokenizer (same unigram model file as the Python package)
#   pcre2 10.42         BSD-3      spaCy tokenizer regexes (10.42: \w = \p{L}\p{N}_ under UCP, like Python re)
#   nlohmann/json 3.11.3 MIT       data files
#   espeak-ng 1.52.0    GPL-3.0    ONLY linked into the out-of-process helper (gpl_g2p/), never into the front end
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TP=${TP:-"$here/sources"}
mkdir -p "$TP/src"
TP=$(cd -- "$TP" && pwd)
cd -- "$TP/src"
get() {  # name url sha256
  local f=$1 h
  [ -s "$f" ] || { curl -fsSL --retry 3 -o "$f.part" "$2" && mv "$f.part" "$f"; }
  h=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$h" = "$3" ] || { echo "SHA-256 mismatch for $f: $h" >&2; exit 3; }
}
get utf8proc-2.8.0.tar.gz https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.8.0.tar.gz \
  a0a60a79fe6f6d54e7d411facbfcc867a6e198608f2cd992490e46f04b1bcecc
get sentencepiece-0.2.0.tar.gz https://github.com/google/sentencepiece/archive/refs/tags/v0.2.0.tar.gz \
  9970f0a0afee1648890293321665e5b2efa04eaec9f1671fcf8048f456f5bb86
get pcre2-10.42.tar.gz https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz \
  c33b418e3b936ee3153de2c61cc638e7e4fe3156022a5c77d0711bcbb9d64f1f
get json-3.11.3.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp \
  9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6
get espeak-ng-1.52.0.tar.gz https://github.com/espeak-ng/espeak-ng/archive/refs/tags/1.52.0.tar.gz \
  bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23
for t in utf8proc-2.8.0 sentencepiece-0.2.0 pcre2-10.42 espeak-ng-1.52.0; do
  [ -d "$TP/$t" ] || { mkdir -p "$TP/$t" && tar -xzf "$t.tar.gz" -C "$TP/$t" --strip-components=1; }
done
mkdir -p "$TP/include/nlohmann" && cp json-3.11.3.hpp "$TP/include/nlohmann/json.hpp"
