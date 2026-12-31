#!/usr/bin/env bash
set -euo pipefail

elevate=()
if (( EUID != 0 )); then elevate=(sudo); fi

packages=(
  build-essential cmake ninja-build git curl ca-certificates python3 pkg-config
  bzip2 unzip xz-utils libboost-dev nlohmann-json3-dev libssl-dev libsoxr-dev
  libsentencepiece-dev libmp3lame-dev libopus-dev libpulse-dev libasound2-dev nasm
  libopenblas-dev libpng-dev libicu-dev patchelf
)
# --list prints the packages of a CPU build and changes nothing: install.sh says what it will install.
if [[ ${1:-} == --list ]]; then
  # Debian 12 and Raspberry Pi OS 12 have no GCC 14 package.
  if [[ $(uname -m) == aarch64 ]] && ! command -v g++-14 >/dev/null &&
    ! grep -qx 'VERSION_CODENAME=bookworm' /etc/os-release; then packages+=(gcc-14 g++-14); fi
  printf '%s\n' "${packages[@]}"
  exit
fi

apt=("${elevate[@]}" apt-get)
"${apt[@]}" update -qq
# The GPU libraries come from the vendor's apt repository: the build images have it, a computer with only the toolkit
# may not. Say so before anything is installed.
case "${MULTIMODAL_BACKEND:-cpu}" in
  cuda)
    vendor_package=libcudnn9-dev-cuda-12=9.8.0.87-1
    vendor_hint="add NVIDIA's CUDA apt repository (\"deb (network)\" at https://developer.nvidia.com/cuda-downloads); only the turbo engine needs cuDNN, so for the others leave MULTIMODAL_BACKEND unset"
    ;;
  rocm)
    vendor_package=rocblas-dev=5.2.0.70204-93~24.04
    vendor_hint="add AMD's ROCm 7.2.4 apt repository (https://rocm.docs.amd.com)"
    ;;
  *) vendor_package= ;;
esac
if [[ -n $vendor_package ]] && ! apt-cache show "$vendor_package" >/dev/null 2>&1; then
  echo "error: apt cannot find $vendor_package" >&2
  echo "hint: $vendor_hint" >&2
  exit 1
fi
# The Linux CPU packages build on Debian 12, whose CMake (3.25) is older than the project needs.
# shortcut: comes from bookworm-backports; when Debian stops updating it, apt-get update fails: pin a Kitware archive.
if grep -qx 'VERSION_CODENAME=bookworm' /etc/os-release; then
  echo 'deb http://deb.debian.org/debian bookworm-backports main' |
    "${elevate[@]}" tee /etc/apt/sources.list.d/bookworm-backports.list >/dev/null
  "${apt[@]}" update -qq
  # curl first: without it the backports cmake brings a libcurl4 that Debian 12's own curl cannot be installed with.
  "${apt[@]}" install -y --no-install-recommends curl
  "${apt[@]}" install -y --no-install-recommends -t bookworm-backports cmake
fi
"${apt[@]}" install -y --no-install-recommends "${packages[@]}"
"${apt[@]}" clean
# The gcc build image keeps a copy of glibc's pthread.h, made from the headers it was built with. Once apt upgrades
# libc6-dev (a Debian 12 point release changed pthread_cond_t) that copy is stale and C++ files stop compiling.
if grep -qx 'VERSION_CODENAME=bookworm' /etc/os-release; then
  "${elevate[@]}" rm -f /usr/local/lib/gcc/*/*/include-fixed/pthread.h
fi
if [[ $(uname -m) == aarch64 ]] && ! command -v g++-14 >/dev/null; then
  # The Cohere runner's ggml builds every Arm CPU variant; GCC 13 rejects the +sme one.
  if [[ $(gcc -dumpversion) == 14* ]]; then
    # The gcc:14 build image has GCC 14 only under the plain names; the Arm recipes ask for gcc-14.
    "${elevate[@]}" ln -sf "$(command -v gcc)" /usr/local/bin/gcc-14
    "${elevate[@]}" ln -sf "$(command -v g++)" /usr/local/bin/g++-14
  elif ! grep -qx 'VERSION_CODENAME=bookworm' /etc/os-release; then
    # Debian 12 and Raspberry Pi OS 12 have no GCC 14 package: package_release.py uses their GCC 12.
    "${apt[@]}" install -y --no-install-recommends gcc-14 g++-14
  fi
fi

case "${MULTIMODAL_BACKEND:-cpu}" in
  rocm)
    "${apt[@]}" install -y --no-install-recommends \
      hipblas-dev hipblaslt-dev rocblas-dev=5.2.0.70204-93~24.04 rocrand-dev hipcub-dev rocm-cmake
    ;;
  cuda)
    "${apt[@]}" install -y --no-install-recommends \
      libcudnn9-cuda-12=9.8.0.87-1 libcudnn9-dev-cuda-12=9.8.0.87-1
    ;;
esac
"${apt[@]}" clean
