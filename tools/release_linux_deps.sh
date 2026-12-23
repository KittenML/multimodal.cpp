#!/usr/bin/env bash
set -euo pipefail

elevate=()
if (( EUID != 0 )); then elevate=(sudo); fi

apt=("${elevate[@]}" apt-get)
"${apt[@]}" update -qq
"${apt[@]}" install -y --no-install-recommends \
  build-essential cmake ninja-build git curl ca-certificates python3 pkg-config \
  bzip2 unzip xz-utils libboost-dev nlohmann-json3-dev libssl-dev libsoxr-dev \
  libsentencepiece-dev libmp3lame-dev libopus-dev libpulse-dev libasound2-dev nasm \
  libopenblas-dev libpng-dev libicu-dev patchelf
"${apt[@]}" clean
if [[ $(uname -m) == aarch64 ]]; then
  # The Cohere runner's ggml builds every Arm CPU variant; GCC 13 rejects the +sme one.
  "${apt[@]}" install -y --no-install-recommends gcc-14 g++-14
fi

case "${MULTIMODAL_BACKEND:-cpu}" in
  rocm)
    "${apt[@]}" install -y --no-install-recommends \
      hipblas-dev hipblaslt-dev rocblas-dev=5.2.0.70204-93~24.04 rocrand-dev hipcub-dev
    ;;
  cuda)
    "${apt[@]}" install -y --no-install-recommends \
      libcudnn9-cuda-12=9.8.0.87-1 libcudnn9-dev-cuda-12=9.8.0.87-1
    ;;
esac
"${apt[@]}" clean
