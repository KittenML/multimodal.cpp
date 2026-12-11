#!/bin/bash
# Build the native front end and GPL helper for x86. Writes the result to $B/rc.
set -u
B=${B:-build/mithi-fe-x86}
mkdir -p "$B"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
args=()
if [[ -n ${MFE_TP:-} ]]; then
  args+=("-DMFE_TP=$MFE_TP")
fi
{
  cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release "${args[@]}" &&
  cmake --build "$B" --parallel "${JOBS:-$(nproc)}" --target mithi_fe_cli multimodal-gpl-g2p
} > "$B/build.log" 2>&1
rc=$?
echo "$rc" > "$B/rc"
exit "$rc"
tail -5 $B/build.log
