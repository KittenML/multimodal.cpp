#!/usr/bin/env bash
# Linux x86-64 CPU; arguments: SDK prefix, Tiny int4 decoder, Tiny int4 encoder.
set -euo pipefail
sdk=${1:?SDK prefix required}
decoder=${2:?Tiny int4 decoder required}
encoder=${3:?Tiny int4 encoder required}
dir=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gcc -shared -fPIC "$dir/fail_large_kv.c" -ldl -o "$tmp/fail_large_kv.so"
gcc "$dir/adaptive_oom.c" -I "$sdk/include" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lkasr -o "$tmp/adaptive_oom"
LD_PRELOAD="$tmp/fail_large_kv.so" "$tmp/adaptive_oom" "$decoder" "$encoder"
