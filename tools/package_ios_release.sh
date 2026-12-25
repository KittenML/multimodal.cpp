#!/usr/bin/env bash
# Build the iPhone runner app on macOS. With no runner arguments, use the release set.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=$(mkdir -p "${1:?usage: package_ios_release.sh OUT [RUNNER...]}" && cd "$1" && pwd)
shift

if [[ $# == 0 ]]; then
  runners=$(PYTHONPATH="$repo/tools" python3 - "$repo/packaging/runners.json" <<'PY'
import json
import sys

from package_release import ios_runners

with open(sys.argv[1]) as source:
    print(*(name for name, _, _ in ios_runners(json.load(source)["platforms"])))
PY
  )
  read -r -a selected <<< "$runners"
  set -- "${selected[@]}"
fi

tools="$out/build-tools"
mkdir -p "$tools/bin" "$tools/boost" "$tools/json"
llvm="$(brew --prefix llvm@19)/bin"
for tool in clang clang++ llvm-ar llvm-nm llvm-ranlib llvm-strip llvm-libtool-darwin llvm-install-name-tool; do
  ln -sf "$llvm/$tool" "$tools/bin/$tool-19"
done
ln -sf "$(brew --prefix lld@19)/bin/ld64.lld" "$tools/bin/ld64.lld"
brew_bin="$(brew --prefix)/bin"
export PATH="$tools/bin:$brew_bin:$PATH"

IOS_SDK=$(xcrun --sdk iphoneos --show-sdk-path)
export IOS_SDK
resource=$("$llvm/clang" -print-resource-dir)
mkdir -p "$resource/lib/darwin"
cp "$(xcrun --sdk iphoneos clang -print-resource-dir)/lib/darwin/libclang_rt.ios.a" "$resource/lib/darwin/"
cp -R "$(brew --prefix boost)/include/boost" "$tools/boost/"
cp -R "$(brew --prefix nlohmann-json)/include/nlohmann" "$tools/json/"
export IOS_BOOST_INCLUDE="$tools/boost" IOS_JSON_INCLUDE="$tools/json"
# Some bundled dependencies still use CMake policies older than CMake 4 accepts by default.
export CMAKE_POLICY_VERSION_MINIMUM=${CMAKE_POLICY_VERSION_MINIMUM:-3.5}
export JOBS=${JOBS:-3}

printf 'Runners: %s\n' "$*"
exec "$brew_bin/bash" "$repo/packaging/ios/build_ios.sh" app "$out" "$@"
