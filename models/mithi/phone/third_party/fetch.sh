#!/bin/bash
# Fetch the third-party sources of the native Mithi front end to the sources directory next to this script.
# Not vendored in the repo (size); every archive is pinned by tag and its SHA-256 is recorded in $TP/SHA256SUMS
# on first fetch (first-seen pin; compare on later fetches).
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
get() {  # name url
  local f=$1; [ -s "$f" ] || curl -fsSL --retry 3 -o "$f.part" "$2" && { [ -s "$f" ] || mv "$f.part" "$f"; }
  local h; h=$(sha256sum "$f" | cut -d' ' -f1)
  if grep -q " $f\$" "$TP/SHA256SUMS" 2>/dev/null; then grep " $f\$" "$TP/SHA256SUMS" | grep -q "^$h " || { echo "SHA MISMATCH $f"; exit 3; }
  else echo "$h $f" >> "$TP/SHA256SUMS"; fi
}
get utf8proc-2.8.0.tar.gz https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.8.0.tar.gz
get sentencepiece-0.2.0.tar.gz https://github.com/google/sentencepiece/archive/refs/tags/v0.2.0.tar.gz
get pcre2-10.42.tar.gz https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz
get json-3.11.3.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
get espeak-ng-1.52.0.tar.gz https://github.com/espeak-ng/espeak-ng/archive/refs/tags/1.52.0.tar.gz
for t in utf8proc-2.8.0 sentencepiece-0.2.0 pcre2-10.42 espeak-ng-1.52.0; do
  [ -d "$TP/$t" ] || { mkdir -p "$TP/$t" && tar -xzf "$t.tar.gz" -C "$TP/$t" --strip-components=1; }
done
mkdir -p "$TP/include/nlohmann" && cp json-3.11.3.hpp "$TP/include/nlohmann/json.hpp"
cat "$TP/SHA256SUMS"
