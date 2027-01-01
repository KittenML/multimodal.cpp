#!/bin/bash
# packaging/ios/runner/package_app.sh OUT RUNNER... : link the runner app and package OUT/MultimodalRunner.ipa from the
# frameworks in OUT/Frameworks (built by build_ios.sh framework RUNNER OUT). Ad-hoc signed: the CLI re-signs it for the
# user's Apple ID on first use.
set -euo pipefail
out=$(cd "${1:?OUT}" && pwd); shift
repo=$(cd "$(dirname "$0")/../../.." && pwd); here=$repo/packaging/ios/runner
: "${IOS_SDK:=/opt/ios/iPhoneOS.sdk}" "${IOS_JSON_INCLUDE:=/opt/hdr/json/include}"
if [ "$(uname)" = Linux ]; then
  CXX=("clang++${IOS_LLVM_SUFFIX:--19}" --target=arm64-apple-ios17.0 -isysroot "$IOS_SDK" -fuse-ld=lld -Wl,-adhoc_codesign)
else
  CXX=(xcrun --sdk iphoneos clang++ -arch arm64 -miphoneos-version-min=17.0)
fi
A="$out/Payload/MultimodalRunner.app"; rm -rf "$out/Payload"; mkdir -p "$A/Frameworks"
"${CXX[@]}" -std=c++20 -O2 -fobjc-arc -x objective-c++ "-F$IOS_SDK/System/Library/SubFrameworks" -I"$IOS_JSON_INCLUDE" \
  -c "$here/main.mm" -o "$out/runner-main.o"
"${CXX[@]}" -Wl,-dead_strip -Wl,-rpath,@executable_path/Frameworks "$out/runner-main.o" -lc++ \
  -framework Foundation -framework UIKit -framework CoreGraphics -o "$A/MultimodalRunner"
runners=
for runner in "$@"; do
  test -f "$out/Frameworks/$runner.framework/$runner"
  cp -R "$out/Frameworks/$runner.framework" "$A/Frameworks/"
  runners+="<string>$runner</string>"
done
source_sha=$(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || cat "$repo/.git_sha" 2>/dev/null || echo unknown)
version=${MM_IOS_APP_VERSION:-$(date -u +%Y%m%d.%H%M)}
sed -e "s|@RUNNERS@|$runners|" -e "s|@SOURCE@|$source_sha|" -e "s|@VERSION@|$version|" "$here/Info.plist" > "$A/Info.plist"
# The CLI reads this next to the ipa: the app version decides re-installation, the runners which models can run.
{
  printf '{"version": "%s", "source": "%s", "runners": [' "$version" "$source_sha"
  sep=; for runner in "$@"; do printf '%s"%s"' "$sep" "$runner"; sep=', '; done
  printf ']}\n'
} > "$out/MultimodalRunner.json"
printf 'APPL????' > "$A/PkgInfo"
cp "$repo/config/lanes.json" "$repo/config/silero_vad_16k.safetensors" "$A/"
cp "$repo/packaging/licenses/silero-vad.txt" "$A/silero-vad-LICENSE"
# The WeSpeaker plugin links code translated from umap-learn and hdbscan.
cp "$repo/NOTICE" "$A/NOTICE"
cp "$repo/packaging/licenses/arm-optimized-routines.txt" "$A/arm-optimized-routines-LICENSE"
cp "$repo/packaging/licenses/umap-learn.txt" "$A/umap-learn-LICENSE"
cp "$repo/packaging/licenses/hdbscan.txt" "$A/hdbscan-LICENSE"
# Metal's long-attention kernel (tools/ggml_metal_fa_sg.patch, in the cohere-asr and kitten2 runners' ggml).
cp "$repo/packaging/licenses/pytorch.txt" "$A/pytorch-LICENSE"
cp "$repo/packaging/licenses/mlx.txt" "$A/mlx-LICENSE"
if [ -d "$out/espeak-ng-data" ]; then
  cp -R "$out/espeak-ng-data" "$A/espeak-ng-data"
fi
[ ! -f "$out/espeak-ng-COPYING" ] || cp "$out/espeak-ng-COPYING" "$A/espeak-ng-COPYING"
# Plain libraries a runner dlopen()s (libespeak-ng.dylib for sano).
for library in "$out/Frameworks/"*.dylib; do
  [ -f "$library" ] || continue
  cp "$library" "$A/Frameworks/"
  if command -v rcodesign >/dev/null; then rcodesign sign "$A/Frameworks/${library##*/}" >/dev/null
  else codesign --force -s - "$A/Frameworks/${library##*/}"; fi
done
for runner in "$@"; do
  if command -v rcodesign >/dev/null; then rcodesign sign "$A/Frameworks/$runner.framework" >/dev/null
  else codesign --force -s - "$A/Frameworks/$runner.framework"; fi
done
entitlements="$here/MultimodalRunner.entitlements"
if command -v rcodesign >/dev/null; then rcodesign sign --entitlements-xml-path "$entitlements" "$A" >/dev/null
else codesign --force -s - --entitlements "$entitlements" "$A"; fi
(cd "$out" && rm -f MultimodalRunner.ipa && zip -q -r -X MultimodalRunner.ipa Payload)
ls -la "$out/MultimodalRunner.ipa"
