#!/usr/bin/env bash
# Build libvieneu_frontend.a (Rust staticlib, C ABI in vnfe.h). Rented host / build box only.
# usage: build_frontend.sh WORK_DIR   -> WORK_DIR/target/release/libvieneu_frontend.a, WORK_DIR/sea/sea_g2p.bin
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=${1:?WORK_DIR}
mkdir -p "$work"
bash "$here/prepare_sea_g2p.sh" "$work/sea" >/dev/null
rm -rf "$work/crate" && mkdir -p "$work/crate" && cp -r "$here/src" "$here/Cargo.toml" "$work/crate/"
[[ -f "$here/Cargo.lock" ]] && cp "$here/Cargo.lock" "$work/crate/"
sed -i "s#SEA_G2P_DIR#$work/sea/sea_g2p-0.9.1#" "$work/crate/Cargo.toml"
export PATH=$HOME/.cargo/bin:$PATH
cd "$work/crate"
CARGO_TARGET_DIR="$work/target" "${CARGO:-cargo}" build --release ${VNFE_CARGO_FLAGS:-}
cp Cargo.lock "$work/Cargo.lock.used"
"${PYTHON:-python3}" "$here/../../../../tools/cargo_notices.py" Cargo.toml "$work/licenses"
echo "built the VieNeu frontend in $work/target/release"
