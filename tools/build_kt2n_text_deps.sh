#!/usr/bin/env bash
# Build the static OpenFst and PCRE2 libraries that the KittenTTS 2 GPU engine's text normaliser links
# (models/kitten_tts/kt2n, KT2N_BUILD_TEXT). Linux and macOS. Then configure with -DKT2N_TEXT_DEPS=PREFIX.
set -euo pipefail

usage='usage: build_kt2n_text_deps.sh PREFIX'
prefix=${1:?$usage}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd)
cache="$prefix/sources"
mkdir -p "$cache"

# Each entry: name|URL [mirror URL ...]|sha256. openfst.org refuses some cloud hosts, so OpenFst has a mirror.
sources=(
  "openfst-1.8.3|https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-1.8.3.tar.gz?download=1 https://src.fedoraproject.org/repo/pkgs/openfst/openfst-1.8.3.tar.gz/sha512/26717ee019a05412d29ea611af651a443823999aab4e9834d2da7ce67d9aa1434ccacbcd19c0247386129272ddaec286f608be4d118ebef68d74c29a3b861d54/openfst-1.8.3.tar.gz|077714159d5cf3e38a80b6c6656d3ccc2c8b8b6c50bb41bb65c5fec10796bf53"
  "pcre2-10.42|https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz|c33b418e3b936ee3153de2c61cc638e7e4fe3156022a5c77d0711bcbb9d64f1f"
)
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

for entry in "${sources[@]}"; do
  IFS='|' read -r name urls digest <<< "$entry"
  archive="$cache/$name.tar.gz"
  if [[ ! -f $archive ]]; then
    read -ra mirrors <<< "$urls"
    for url in "${mirrors[@]}"; do
      curl -fsSL --retry 6 --retry-delay 10 "$url" -o "$archive.part" && [[ $(sha256 "$archive.part") == "$digest" ]] && break
      rm -f "$archive.part"
    done
    [[ -f $archive.part ]] || { printf 'could not download %s\n' "$name" >&2; exit 1; }
    mv "$archive.part" "$archive"
  fi
  if [[ $(sha256 "$archive") != "$digest" ]]; then
    rm -f "$archive"
    printf 'source checksum mismatch: %s\n' "$name" >&2
    exit 1
  fi
  source="$cache/$name"
  # As root, tar keeps the archive's owner, which fails where that user ID does not exist (rootless containers).
  [[ -d $source ]] || tar --no-same-owner -xzf "$archive" -C "$cache"
  if [[ $name == openfst-* ]]; then
    library="$prefix/lib/libfst.a"
    # OpenFst 1.8.3 copy assignment is diagnosed by GCC 15 before instantiation.
    sed -i.bak -e 's/\(isymbols_\) = impl\.isymbols_ ? impl\.isymbols_->Copy() : nullptr;/\1.reset(impl.isymbols_ ? impl.isymbols_->Copy() : nullptr);/' \
               -e 's/\(osymbols_\) = impl\.osymbols_ ? impl\.osymbols_->Copy() : nullptr;/\1.reset(impl.osymbols_ ? impl.osymbols_->Copy() : nullptr);/' \
      "$source/src/include/fst/fst.h"
    sed -i.bak -e 's/selector_(table\.s_)/selector_(table.selector_)/' "$source/src/include/fst/bi-table.h"
    flags=(--disable-bin)
  else
    library="$prefix/lib/libpcre2-8.a"
    flags=(--enable-jit --disable-pcre2grep --disable-pcre2test)
  fi
  [[ -f $library ]] && continue
  (cd "$source" && CFLAGS="-O3 -fPIC" CXXFLAGS="-O3 -fPIC -std=c++17" \
     ./configure "--prefix=$prefix" --enable-static --disable-shared "${flags[@]}" &&
   make "-j$jobs" && make install)
done
printf 'Configure with -DKT2N_TEXT_DEPS=%s\n' "$prefix"
