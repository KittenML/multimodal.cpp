#!/usr/bin/env bash
# Builds SEA-G2P's C ABI (Apache-2.0; github.com/pnnbao97/sea-g2p @ e825173 = the v0.9.1 normaliser/G2P + the capi
# feature) as static libraries for the VieNeu text frontend. Linux cross-builds need rustup and the Android NDK.
#   SRC_SEA=sources/sea-g2p OUT=deps/sea-g2p bash build_seag2p.sh
set -euo pipefail
SRC_SEA=${SRC_SEA:-sources/sea-g2p}
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
  mkdir -p "${OUT:-deps/sea-g2p}/macos/include"
  apple_sdk=$(cd "${OUT:-deps/sea-g2p}/macos" && pwd)
  cd "$SRC_SEA"
  git checkout -q e825173f235d08ea19315b2b279fb11153b44cea
  if ! grep -q staticlib Cargo.toml; then
    sed -i '' 's/crate-type = \["cdylib", "rlib"\]/crate-type = ["cdylib", "rlib", "staticlib"]/' Cargo.toml
  fi
  cargo build --locked --release --no-default-features --features capi
  cp target/release/libsea_g2p_rs.a "$apple_sdk/"
  cp include/sea_g2p.h "$apple_sdk/include/"
  shasum -a 256 "$apple_sdk/libsea_g2p_rs.a"
  exit
fi
OUT=$(realpath -m "${OUT:-deps/sea-g2p}")
NDK=$(realpath -m "${ANDROID_NDK:-android/android-ndk-r27d}")
NB=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
. "$HOME/.cargo/env"
cd "$SRC_SEA" && git checkout -q e825173
grep -q staticlib Cargo.toml || sed -i 's/crate-type = \["cdylib", "rlib"\]/crate-type = ["cdylib", "rlib", "staticlib"]/' Cargo.toml
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NB/aarch64-linux-android24-clang CC_aarch64_linux_android=$NB/aarch64-linux-android24-clang AR_aarch64_linux_android=$NB/llvm-ar
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
cargo build --release --no-default-features --features capi
cargo build --release --no-default-features --features capi --target aarch64-linux-android
cargo build --release --no-default-features --features capi --target aarch64-unknown-linux-gnu
for t in x86:release android:aarch64-linux-android/release a64:aarch64-unknown-linux-gnu/release; do
  d=$OUT/${t%%:*}; mkdir -p $d/include; cp target/${t#*:}/libsea_g2p_rs.a $d/; cp include/sea_g2p.h $d/include/
done
sha256sum $OUT/*/libsea_g2p_rs.a
