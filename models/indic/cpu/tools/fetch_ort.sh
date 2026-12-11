#!/usr/bin/env bash
# Install the pinned Linux x86-64 ONNX Runtime C/C++ SDK. Usage: fetch_ort.sh DEST
set -euo pipefail
D=${1:?destination directory is required}
V=1.20.1
release=onnxruntime-linux-x64-$V
release_sha=67db4dc1561f1e3fd42e619575c82c601ef89849afc7ea85a003abbac1a1a105
nuget_sha=/IZ7tO4xeqphNGAHn6dU+Ate5kmugmsQKwJpl2qJBAq4rtl2j2hQWlUn+KoxYcwS4ToIw4KzXVdzHuhMaw1HjQ==
mkdir -p "$D"
D=$(cd "$D" && pwd)
if [[ -e "$D/$release" ]]; then
  if [[ ! -f "$D/$release/include/onnxruntime_cxx_api.h" || ! -f "$D/$release/lib/libonnxruntime.so.1" ]]; then
    printf 'Incomplete ONNX Runtime SDK in %s\n' "$D/$release" >&2
    exit 1
  fi
  printf 'MM_INDIC_ORT_ROOT=%s\n' "$D/$release"
  exit 0
fi

work=$(mktemp -d "$D/.onnxruntime-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
archive=$D/$release.tgz
if [[ ! -f "$archive" ]]; then
  archive=$work/$release.tgz
  if ! curl -fsSL -o "$archive" "https://github.com/microsoft/onnxruntime/releases/download/v$V/$release.tgz"; then
    rm -f -- "$archive"
  fi
fi
if [[ -f "$archive" ]]; then
  printf '%s  %s\n' "$release_sha" "$archive" | sha256sum --check --status || {
    printf 'ONNX Runtime release SHA-256 mismatch\n' >&2
    exit 1
  }
  tar -xf "$archive" -C "$work"
else
  package=$work/onnxruntime.nupkg
  url=https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$V/microsoft.ml.onnxruntime.$V.nupkg
  curl -fsSL --retry 2 -o "$package" "$url"
  python3 - "$package" "$nuget_sha" "$work/$release" <<'PY'
import base64
import hashlib
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

package, checksum, output = sys.argv[1:]
with open(package, "rb") as stream:
    digest = hashlib.sha512()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
if base64.b64encode(digest.digest()).decode() != checksum:
    raise SystemExit("ONNX Runtime NuGet SHA-512 mismatch")
output = Path(output)
(output / "include").mkdir(parents=True)
(output / "lib").mkdir()
with ZipFile(package) as archive:
    members = list(archive.infolist())
    for member in members:
        if member.is_dir():
            continue
        name = Path(member.filename).name
        if member.filename.startswith("build/native/include/"):
            target = output / "include" / name
        elif member.filename.startswith("runtimes/linux-x64/native/libonnxruntime"):
            target = output / "lib" / name
        elif member.filename in {"LICENSE", "ThirdPartyNotices.txt", "ThirdPartyNotices.md"}:
            target = output / name
        else:
            continue
        with archive.open(member) as original, target.open("xb") as stream:
            shutil.copyfileobj(original, stream)
lib = output / "lib/libonnxruntime.so"
if not lib.is_file():
    raise SystemExit("ONNX Runtime NuGet package has no Linux x86-64 shared library")
soname = output / "lib/libonnxruntime.so.1"
if not soname.exists():
    soname.symlink_to(lib.name)
PY
fi
[[ -f "$work/$release/include/onnxruntime_cxx_api.h" && -f "$work/$release/lib/libonnxruntime.so.1" ]] || {
  printf 'Pinned package is missing required ONNX Runtime SDK files\n' >&2
  exit 1
}
mv -T -- "$work/$release" "$D/$release"
printf 'MM_INDIC_ORT_ROOT=%s\n' "$D/$release"
