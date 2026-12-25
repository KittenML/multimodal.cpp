#!/bin/sh
set -eu

repo=KittenML/multimodal.cpp
prefix=${MULTIMODAL_PREFIX:-"$HOME/.local"}
tag=
backend=
variant=
only=
usage='usage: sh install.sh [--backend cpu|cuda|rocm] [--kitten] [release-tag]
       sh install.sh --only NAME,NAME [--backend cpu|cuda|rocm] [branch, tag or commit]'

die() {
    printf 'error: %s\nhint: %s\n' "$1" "$2" >&2
    exit "${3:-1}"
}

stage() {
    if [ -t 2 ]; then printf '%-12s %s\n' "$1" "$2" >&2; fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --backend)
            case "${2:-}" in
                cpu|cuda|rocm) backend=$2; shift ;;
                *) die 'expected cpu, cuda, or rocm after --backend' "$usage" ;;
            esac ;;
        --kitten) variant=-kitten ;;
        --only)
            [ -n "${2:-}" ] || die 'expected engine or model names after --only' "$usage"
            only=$2
            shift ;;
        -h|--help) printf '%s\n' "$usage"; exit 0 ;;
        -*) die "unknown argument '$1'" "$usage" ;;
        *) [ -z "$tag" ] || die 'expected at most one release tag' "$usage"; tag=$1 ;;
    esac
    shift
done
tag=${tag:-${MULTIMODAL_VERSION:-}}
requested=$backend
[ -z "$only" ] || [ -z "$variant" ] || die 'use --kitten or --only, not both' '--only takes model names, such as --only kitten-tts-nano-0.8'
case "$prefix" in /*) ;; *) die 'the install prefix must be an absolute path' 'set MULTIMODAL_PREFIX to a writable directory' ;; esac

arch=$(uname -m)
system=$(uname -s)
# Android (Termux) reports Linux; its phones get their own CPU archive, installed exactly like Linux.
if [ "$(uname -o 2>/dev/null || true)" = Android ]; then system=Android; fi
case "${PREFIX:-}" in /data/data/com.termux/*) system=Android ;; esac
case "$system:$arch" in
    Linux:x86_64|Linux:amd64)
        grep -Eq '^[[:space:]]*flags[[:space:]]*:.*[[:space:]]avx2([[:space:]]|$)' /proc/cpuinfo 2>/dev/null ||
            die 'this CPU has no AVX2' 'use an AVX2-capable x86-64 machine or the ARM64 package on ARM64 hardware' 2
        platform=linux-x64
        if [ -z "$backend" ]; then
            if devices=$(nvidia-smi -L 2>/dev/null) && printf '%s\n' "$devices" | grep -q '^GPU [0-9]'; then
                backend=cuda
            elif [ -c /dev/kfd ] && grep -Fsxq 0x1002 /sys/class/drm/card[0-9]*/device/vendor 2>/dev/null; then
                backend=rocm
            else
                backend=cpu
            fi
        fi
        ;;
    Android:aarch64|Android:arm64)
        [ "${backend:-cpu}" = cpu ] || die "Android has no $backend archive" 'pass --backend cpu' 2
        [ -z "$only" ] || die 'a phone cannot build the package that --only needs' 'see docs/build.md to build it on a computer' 2
        # The Android runners are built for ARMv8.2 with dot-product and FP16 (asimddp, asimdhp in /proc/cpuinfo).
        if [ -r /proc/cpuinfo ]; then
            for feature in asimddp asimdhp; do
                grep -Eq "^Features[[:space:]]*:.*[[:space:]]$feature([[:space:]]|\$)" /proc/cpuinfo ||
                    die 'this CPU lacks the ARMv8.2 dot-product and FP16 instructions the Android package needs' \
                        'use a phone with an ARMv8.2-A or newer CPU (Cortex-A55, A75 or later)' 2
            done
        fi
        platform=android-arm64
        backend=cpu
        ;;
    Android:*) die 'Android packages require a 64-bit ARM phone (arm64-v8a)' 'see docs/build.md for source builds' 2 ;;
    Linux:aarch64|Linux:arm64)
        [ "${backend:-cpu}" = cpu ] || die "Linux ARM64 has no $backend archive" 'pass --backend cpu' 2
        platform=linux-arm64
        backend=cpu
        ;;
    Darwin:arm64|Darwin:x86_64)
        [ "$arch" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ] ||
            die 'macOS packages require Apple silicon' 'see docs/build.md for source builds' 2
        [ "${backend:-cpu}" = cpu ] || die "macOS has no $backend archive" 'use the default Metal and CPU archive' 2
        platform=macos-arm64
        backend=metal
        ;;
    *) die 'no prebuilt archive for this OS and architecture' 'see docs/build.md for source builds' 2 ;;
esac

# Choose before downloading a package that cannot start: CPU archives need glibc 2.36, CUDA and ROCm ones 2.38.
case "$platform" in
    linux-*)
        glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{ print $2 }') || glibc=
        if [ -n "$glibc" ]; then
            number=$(printf '%s\n' "$glibc" | awk -F. '{ print $1 * 1000 + $2 }')
            [ "$number" -ge 2036 ] ||
                die "this system has glibc $glibc; the Linux packages need 2.36 or newer" 'see docs/build.md for source builds' 2
            if [ "$number" -lt 2038 ] && [ "$backend" != cpu ] && [ -z "$only" ]; then
                [ -z "$requested" ] ||
                    die "the $backend package needs glibc 2.38; this system has $glibc" 'pass --backend cpu' 2
                printf 'note: the %s package needs glibc 2.38 and this system has %s: installing the CPU package\n' \
                    "$backend" "$glibc" >&2
                backend=cpu
            fi
        fi
        ;;
esac

# Android has one archive per ABI, named without a backend.
package=$platform-$backend
if [ "$platform" = android-arm64 ]; then package=$platform; fi
package=$package$variant
xz_available=0
if command -v xz >/dev/null || tar --version 2>/dev/null | grep -q 'liblzma/'; then xz_available=1; fi

case "$tag" in
    [!a-zA-Z0-9]*) die 'invalid release tag' 'pass a published release tag' 3 ;;
    */*) [ -n "$only" ] || die 'invalid release tag' 'pass a published release tag' 3 ;;
    *[!a-zA-Z0-9._+/-]*) die 'invalid release tag' 'pass a published release tag' 3 ;;
esac

command -v curl >/dev/null || die 'curl is required' 'install curl and rerun the installer' 3
token=${GH_TOKEN:-$(gh auth token 2>/dev/null || true)}
api="https://api.github.com/repos/$repo/releases"
github_get() {
    printf '%s\n' "${token:+Authorization: Bearer $token}" | curl -q --fail --location -H @- "$@"
}

# Read release and asset fields at their JSON nesting levels, ignoring escaped text in notes.
release_page() {
    LC_ALL=C awk -v pin="$tag" -v package="$package" -v xz_available="$xz_available" '
        function asset_ids(base,    direct, asset, part, last, list, i, id) {
            direct = ids[base "\""]
            if (direct) return direct
            if (!ids[base ".part001\""]) return ""
            for (asset in ids) {
                if (index(asset, base ".part") != 1) continue
                part = substr(asset, length(base ".part") + 1)
                if (part ~ /^[0-9][0-9][0-9]"$/ && part + 0 > last) last = part + 0
            }
            list = "0"
            for (i = 1; i <= last; i++) {
                id = ids[base sprintf(".part%03d\"", i)]
                list = list " " (id ? id : "0")
            }
            return list
        }
        function field(t) {
            if (!depth && t != "[") exit 1
            if (t == "[" || t == "{") {
                if (!depth && seen++) exit 1
                if (depth == 1) {
                    if (t != "{") exit 1
                    count++
                    name = draft = date = ""
                    for (asset in ids) delete ids[asset]
                }
                if (depth == 2) assets = (key == "\"assets\"" && t == "[")
                if (depth == 3 && assets) file = id = state = ""
                stack[++depth] = t
            } else if (t == "]" || t == "}") {
                if (!depth || stack[depth] != (t == "]" ? "[" : "{")) exit 1
                if (depth == 4 && assets && state == "\"uploaded\"" && id ~ /^[0-9]+$/) ids[file] = id
                if (depth == 3) assets = 0
                if (depth == 2 && draft == "false" && (pin == "" || name == pin) &&
                    name ~ /^[A-Za-z0-9][A-Za-z0-9._+-]*$/ && date ~ /^[0-9][0-9TZ:.-]*$/) {
                    base = "\"multimodal-" name "-" package
                    format = "tar.gz"
                    archive = asset_ids(base "." format)
                    if (xz_available && (alternate = asset_ids(base ".tar.xz"))) {
                        format = "tar.xz"
                        archive = alternate
                    }
                    sums = ids["\"SHA256SUMS\""]
                    if (archive && sums && date > newest) {
                        newest = date
                        candidate = date " " name " " sums " " format " " archive "|" asset_ids(base "-runtime." format)
                    }
                }
                depth--
            } else if (t == ":") {
                key = previous
                return
            } else if (!key) {
                previous = t
                return
            } else if (depth == 2) {
                if (key == "\"tag_name\"") name = substr(t, 2, length(t) - 2)
                if (key == "\"draft\"") draft = t
                if (key == "\"published_at\"") date = substr(t, 2, length(t) - 2)
            } else if (depth == 4 && assets) {
                if (key == "\"name\"") file = t
                if (key == "\"id\"") id = t
                if (key == "\"state\"") state = t
            }
            key = previous = ""
        }
        {
            while (length($0)) {
                sub(/^[[:space:]]+/, "")
                if (!length($0)) break
                if (!match($0, /^("(\\.|[^"\\])*"|[][{},:]|true|false|null|-?[0-9]+([.][0-9]+)?([Ee][-+]?[0-9]+)?)/)) exit 1
                token = substr($0, 1, RLENGTH)
                $0 = substr($0, RLENGTH + 1)
                field(token)
            }
        }
        END {
            if (!seen || depth) exit 1
            print count + 0, candidate
        }'
}

if [ -z "$only" ]; then
    page=1
    candidates=
    while :; do
        releases=$(github_get --silent -H 'Accept: application/vnd.github+json' "$api?per_page=100&page=$page") || {
            printf 'Could not list GitHub releases for %s; check the connection and set GH_TOKEN for private access.\n' "$repo" >&2
            exit 3
        }
        result=$(printf '%s\n' "$releases" | release_page) ||
            die 'could not read the GitHub release list' 'retry the installer' 3
        read -r count candidate <<EOF
$result
EOF
        if [ -n "$candidate" ]; then candidates="$candidates$candidate
"; fi
        [ "$count" -eq 100 ] || break
        page=$((page + 1))
    done
    if [ -z "$candidates" ]; then
        printf 'No release with a %s package was found%s; build from source: docs/build.md\n' "$package" "${tag:+ for $tag}" >&2
        exit 3
    fi
    read -r published tag sums_id format archives <<EOF
$(printf '%s' "$candidates" | LC_ALL=C sort -r | head -n 1)
EOF
fi

if [ -z "$only" ]; then
    archive="multimodal-$tag-$package.$format"
    tmp=$(mktemp -d) || die 'could not create a download directory' 'check the permissions and free space in TMPDIR' 3
else
    build_dir=${MULTIMODAL_BUILD_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/multimodal-build}
    case "$build_dir" in /*) ;; *) die 'the build directory must be an absolute path' 'set MULTIMODAL_BUILD_DIR to a writable directory' ;; esac
    mkdir -p "$build_dir" && tmp=$(mktemp -d "$build_dir/install.XXXXXX") ||
        die "could not write to $build_dir" 'set MULTIMODAL_BUILD_DIR to a writable directory' 3
fi
installed=
trap 'rm -rf "$tmp"; if [ -n "$installed" ]; then rm -rf "$installed"; fi' 0
trap 'exit 130' INT
trap 'exit 143' TERM

download_asset() {
    asset=$1 id=$2
    if [ -t 2 ]; then set -- --progress-bar; else set -- --silent; fi
    if [ -n "$token" ]; then
        github_get --retry 2 "$@" -H 'Accept: application/octet-stream' -o "$tmp/$asset" "$api/assets/$id" ||
            die "could not download $asset" 'check the release tag and GH_TOKEN access' 3
    else
        curl -q --fail --location --retry 2 "$@" -o "$tmp/$asset" "https://github.com/$repo/releases/download/$tag/$asset" ||
            die "could not download $asset" 'check the release tag or set GH_TOKEN for private access' 3
    fi
}

download_archive() (
    archive=$1; shift
    [ "$#" -gt 0 ] || die "the release is missing $archive" 'check the release assets and tag' 3
    stage downloading "$archive"
    if [ "$1" != 0 ]; then
        download_asset "$archive" "$1"
    else
        shift
        number=1
        for part_id do
            part=$(printf '%s.part%03d' "$archive" "$number")
            [ "$part_id" != 0 ] || die "the release is missing $part" 'check the release assets and tag' 3
            download_asset "$part" "$part_id"
            cat "$tmp/$part" >> "$tmp/$archive" ||
                die "could not append $part to $archive" 'check available disk space' 3
            rm -f "$tmp/$part"
            number=$((number + 1))
        done
    fi
    stage verifying "$archive"
    expected=$(awk -v file="$archive" '{ sub(/\r$/, ""); if ($2 == file || $2 == "*" file) print $1 }' "$tmp/SHA256SUMS")
    if command -v sha256sum >/dev/null; then
        actual=$(sha256sum < "$tmp/$archive")
    elif command -v shasum >/dev/null; then
        actual=$(shasum -a 256 < "$tmp/$archive")
    else
        die 'no SHA256 utility found' 'install sha256sum or shasum' 3
    fi
    [ "${#expected}" = 64 ] && [ "$(printf '%s' "$expected" | tr A-F a-f)" = "${actual%% *}" ] ||
        die "checksum verification failed for $archive" 'check SHA256SUMS on the release and retry' 3
)

# --only: build a package with just these engines from source. It is then installed like a downloaded one.
# MULTIMODAL_REPOSITORY is where the sources come from, MULTIMODAL_BUILD_DIR where they and the build files stay.
cuda_image=nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43
rocm_image=rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
mac_formulae='bash cmake ninja boost nlohmann-json coreutils libomp openblas libpng icu4c pkgconf lame opus nasm rust'

say() { printf '%-12s %s\n' "$1" "$2" >&2; }

# Sets $apt, or stops: installing packages needs apt-get, as root or through sudo.
need_apt() {
    command -v apt-get >/dev/null ||
        die "building from source needs $*" 'install it, or use Debian or Ubuntu; see docs/build.md' 2
    apt=apt-get
    [ "$(id -u)" = 0 ] && return 0
    command -v sudo >/dev/null ||
        die "installing $* needs root and there is no sudo" 'run the installer as root, or install sudo' 2
    apt='sudo apt-get'
}

# The installed developer kit that can build for this GPU. Docker is preferred: it needs none of this.
toolkit_ready() {
    if [ "$backend" = cuda ]; then
        nvcc=$(command -v nvcc || printf '%s\n' "${CUDA_PATH:-/usr/local/cuda}/bin/nvcc")
        [ -x "$nvcc" ] && "$nvcc" --version | grep -q 'release 12\.' || return 1
        toolkit=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
        set -- "$toolkit"/lib64/libcublas.so.*
        [ -e "$1" ] || return 1
        export CUDA_PATH="$toolkit" PATH="$toolkit/bin:$PATH"
    else
        toolkit=${ROCM_PATH:-/opt/rocm}
        [ -x "$toolkit/bin/hipcc" ] || return 1
        for library in hipblas hipblaslt rocblas rocrand hipcub; do
            [ -d "$toolkit/include/$library" ] || return 1
        done
        export ROCM_PATH="$toolkit" PATH="$toolkit/bin:$PATH" LD_LIBRARY_PATH="$toolkit/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

choose_gpu_build() {
    if [ "$backend" = cuda ]; then
        wanted='the CUDA 12.8 toolkit (https://developer.nvidia.com/cuda-12-8-1-download-archive)'
        nvidia-smi -L 2>/dev/null </dev/null | grep -q '^GPU [0-9]' ||
            die 'nvidia-smi finds no NVIDIA GPU' 'install the NVIDIA driver, or add --backend cpu' 2
    else
        wanted='ROCm 7.2 with hipblas-dev hipblaslt-dev rocblas-dev rocrand-dev hipcub-dev (https://rocm.docs.amd.com)'
    fi
    get_docker='install Docker with: curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker "$USER" (then log in again)'
    if command -v docker >/dev/null && docker info >/dev/null 2>&1 </dev/null; then
        # The Docker image is Ubuntu 24.04: what it builds needs glibc 2.38 here.
        if [ -z "${number:-}" ] || [ "$number" -ge 2038 ]; then method=docker; return; fi
        toolkit_ready || die "a $backend build made in Docker needs glibc 2.38 and this system has $glibc" \
            "install $wanted to build on this system, or add --backend cpu" 2
    else
        toolkit_ready || die "building for the $backend GPU needs Docker or $wanted" \
            "$get_docker; or install the toolkit; or add --backend cpu for a CPU-only package" 2
    fi
}

# Build GPU code for the GPUs in this computer only, when the release also builds it: much faster than every target.
local_gpu_targets() {
    if [ "$backend" = cuda ] && [ -z "${CUDAARCHS:-}" ]; then
        found=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null </dev/null | tr -d '. \r' | sort -u) || return 0
        list=
        for target in $found; do
            case "$target" in 75|80|86|89|90|100|120) list="$list${list:+;}$target" ;; *) return 0 ;; esac
        done
        [ -z "$list" ] || export CUDAARCHS="$list"
    elif [ "$backend" = rocm ] && [ -z "${HIPARCHS:-}" ]; then
        list=
        for version in $(awk '$1 == "gfx_target_version" && $2 > 0 { print $2 }' \
                /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | sort -u); do
            target=$(printf 'gfx%d%x%x' $((version / 10000)) $((version / 100 % 100)) $((version % 100)))
            case "$target" in gfx1030|gfx110[0-2]|gfx115[01]|gfx120[01]|gfx942|gfx950) list="$list${list:+;}$target" ;; *) return 0 ;; esac
        done
        [ -z "$list" ] || export HIPARCHS="$list"
    fi
}

check_machine() {
    if [ "$platform" = macos-arm64 ]; then
        [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ] ||
            die 'macOS packages need macOS 15 or later' 'update macOS' 2
        xcode-select -p >/dev/null 2>&1 ||
            die 'the build needs the Xcode Command Line Tools' 'run: xcode-select --install' 2
        brew=$(command -v brew || true)
        [ -n "$brew" ] || [ ! -x /opt/homebrew/bin/brew ] || brew=/opt/homebrew/bin/brew
        [ -n "$brew" ] || die 'the build needs Homebrew' \
            'run: /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"' 2
        memory=$(($(sysctl -n hw.memsize) / 1073741824))
        cpus=$(sysctl -n hw.ncpu)
    else
        [ "$method" = docker ] || command -v apt-get >/dev/null ||
            die 'building from source needs Debian or Ubuntu (apt)' 'see docs/build.md to build on this system' 2
        memory=$(awk '/^(MemTotal|SwapTotal):/ { kb += $2 } END { printf "%d", kb / 1048576 + 0.5 }' /proc/meminfo)
        cpus=$(nproc)
        # A container can have less of both than the two above show.
        limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) && [ "$limit" != max ] &&
            [ $((limit / 1073741824)) -lt "$memory" ] && memory=$((limit / 1073741824))
        read -r quota period 2>/dev/null </sys/fs/cgroup/cpu.max && [ "$quota" != max ] &&
            [ $((quota / period)) -lt "$cpus" ] && cpus=$((quota / period))
    fi
    # A first build needs this much free space; a later one reuses what is there.
    need=10
    [ "$backend" = cpu ] || [ "$backend" = metal ] || need=30
    free=$(df -Pk "$build_dir" | awk 'NR == 2 { print int($4 / 1048576) }')
    [ -d "$sources/build" ] || [ "$free" -ge "$need" ] ||
        die "the build needs about $need GB free in $build_dir, which has $free GB" \
            'free some space, or set MULTIMODAL_BUILD_DIR to a folder on a larger disk' 2
    [ "$memory" -ge 6 ] ||
        printf 'note: this computer has %s GB of memory; the build runs one step at a time and can take hours\n' "$memory" >&2
    if [ -z "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
        jobs=$((memory / 3))
        [ "$jobs" -le "$cpus" ] || jobs=$cpus
        [ "$jobs" -ge 1 ] || jobs=1
        export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
    fi
}

fetch_sources() {
    if ! command -v git >/dev/null; then
        need_apt git
        say installing 'git and ca-certificates with apt'
        $apt update -qq </dev/null && $apt install -y --no-install-recommends git ca-certificates </dev/null ||
            die 'could not install git' 'install git and rerun the installer' 3
    fi
    say fetching "$ref from $repository into $sources"
    [ -d "$sources/.git" ] || git init -q "$sources"
    git -C "$sources" fetch -q --depth 1 "$repository" "$ref" </dev/null &&
        git -C "$sources" checkout -q -f --detach FETCH_HEAD ||
        die "could not fetch $ref from $repository" 'check the connection and the branch, tag or commit' 3
    grep -q -- '--list' "$sources/tools/release_linux_deps.sh" 2>/dev/null ||
        die "$ref is older than install.sh --only" 'leave out the ref to build main' 3
}

check_engines() {
    engines=$(python3 "$sources/tools/package_release.py" check "$platform" "$backend" build/only-package \
        --only "$only" --check-only </dev/null) || exit 2
    say engines "$engines"
    # Chatterbox Turbo's CUDA engine is the one that needs more than the toolkit. The Docker build has it.
    case "$method $backend, $engines, " in
        'native cuda, '*', turbo, '*)
            [ -e /usr/include/x86_64-linux-gnu/cudnn.h ] || [ -e /usr/include/cudnn.h ] ||
                [ -e "$CUDA_PATH/include/cudnn.h" ] || die 'the turbo engine also needs cuDNN 9' \
                "install libcudnn9-cuda-12 and libcudnn9-dev-cuda-12 from NVIDIA's apt repository, or use Docker" 3 ;;
    esac
}

linux_tools() {
    missing=
    for package in $(bash "$sources/tools/release_linux_deps.sh" --list); do
        dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'ok installed' || missing="$missing $package"
    done
    cmake --version 2>/dev/null |
        awk 'NR == 1 { split($3, v, "."); found = v[1] > 3 || v[1] == 3 && v[2] >= 28 } END { exit !found }' ||
        case " $missing " in *' cmake '*) ;; *) missing="$missing cmake" ;; esac
    [ -n "$missing" ] || return 0
    need_apt the build tools
    say installing "with apt:$missing"
    if grep -qx 'VERSION_CODENAME=bookworm' /etc/os-release; then
        say '' 'CMake comes from bookworm-backports, which is added to the apt sources'
    fi
    bash "$sources/tools/release_linux_deps.sh" </dev/null ||
        die 'could not install the build tools' 'see the apt messages above' 3
}

mac_tools() {
    missing=
    for formula in $mac_formulae; do
        "$brew" list --versions "$formula" >/dev/null 2>&1 || missing="$missing $formula"
    done
    if [ -n "$missing" ]; then
        say installing "with Homebrew:$missing"
        # shellcheck disable=SC2086
        "$brew" install $missing </dev/null || die 'could not install the build tools' 'see the brew messages above' 3
    fi
    homebrew=$("$brew" --prefix)
    export PATH="$homebrew/bin:$("$brew" --prefix coreutils)/libexec/gnubin:$PATH"
    export ICU_ROOT="$("$brew" --prefix icu4c)" CMAKE_PREFIX_PATH="$("$brew" --prefix libomp)" MACOSX_DEPLOYMENT_TARGET=15.0
}

# VieNeu's text frontend is Rust. Homebrew's list above has it; elsewhere it goes into the build directory.
# VieNeu's text frontend is Rust. Without Cargo its build still succeeds, and the model then cannot load.
new_enough_cargo() {
    cargo --version 2>/dev/null | awk 'NR == 1 { split($2, v, "."); found = v[1] > 1 || v[2] >= 91 } END { exit !found }'
}

rust_tools() {
    case ", $engines, " in *', vieneu, '*) ;; *) return 0 ;; esac
    new_enough_cargo && return 0
    export CARGO_HOME="$build_dir/cargo" RUSTUP_HOME="$build_dir/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
    new_enough_cargo && return 0
    say installing "Rust into $build_dir"
    curl -fsSL --retry 3 https://sh.rustup.rs -o "$tmp/rustup.sh" &&
        sh "$tmp/rustup.sh" -y --profile minimal --default-toolchain 1.91.1 --no-modify-path </dev/null ||
        die 'could not install Rust' 'see https://rustup.rs' 3
}

docker_build() {
    image=$cuda_image
    [ "$backend" = cuda ] || image=$rocm_image
    # The container runs as root: give the files back, or a later run could not update them. A rootless Docker
    # already maps them to this user.
    owner="$(id -u):$(id -g)"
    if docker info -f '{{.SecurityOptions}}' 2>/dev/null </dev/null | grep -q rootless; then owner=0:0; fi
    say building "in Docker image ${image%@*} (several GB on the first run)"
    # Without the images' own entry point, which greets with a warning that the build sees no GPU.
    docker run --rm --init -v "$sources:/src" -w /src -e MULTIMODAL_BACKEND="$backend" \
        -e CMAKE_BUILD_PARALLEL_LEVEL -e CUDAARCHS -e HIPARCHS -e OWNER="$owner" --entrypoint bash "$image" \
        -c 'trap "chown -R $OWNER /src" EXIT; bash tools/release_gpu_container.sh "$@"' build "$@" </dev/null
}

build_release() {
    started=$(date +%s)
    ref=${tag:-main}
    repository=${MULTIMODAL_REPOSITORY:-https://github.com/$repo.git}
    method=native
    [ "$platform" = macos-arm64 ] || [ "$backend" = cpu ] || choose_gpu_build
    # CMake keeps absolute paths, so builds in Docker and outside it do not share a folder.
    sources=$build_dir/source
    [ "$method" = native ] || sources=$build_dir/source-docker
    check_machine
    say building "$only for $platform $backend from $ref; sources and build files go to $build_dir"
    fetch_sources
    # A name this computer cannot run stops here, before any build tool is installed.
    engines=
    if command -v python3 >/dev/null; then check_engines; fi
    if [ "$method" = native ]; then
        if [ "$platform" = macos-arm64 ]; then mac_tools; else linux_tools; fi
        # A computer without python3 has it now.
        [ -n "$engines" ] || check_engines
        rust_tools
    fi
    local_gpu_targets
    commit=$(git -C "$sources" rev-parse --short=8 HEAD)
    case "$ref" in
        v[0-9]*) tag=$ref ;;
        *) tag=$(printf '%s' "$ref" | tr -c 'a-zA-Z0-9._+' '-')-$commit ;;
    esac
    output=build/only-package
    rm -rf "${sources:?}/$output"
    set -- "$tag" "$platform" "$backend" "$output" --only "$only" --quick-archive
    if [ "$method" = docker ]; then
        docker_build "$@"
    else
        (cd "$sources" && exec bash tools/package_release.sh "$@" </dev/null)
    fi || die 'the build failed' 'the messages above name the logs; running the command again continues the build' 3
    archive=
    format=tar.gz
    for file in "$sources/$output"/multimodal-*.tar.gz; do
        [ -f "$file" ] || die 'the build wrote no archive' 'see the messages above' 3
        case "$file" in *-runtime.tar.gz) ;; *) archive=${file##*/} ;; esac
        mv "$file" "$tmp/"
    done
    rm -rf "${sources:?}/$output"
}

if [ -n "$only" ]; then
    build_release
else
    download_asset SHA256SUMS "$sums_id"
    download_archive "$archive" ${archives%%|*}
fi

extract_archive() {
    case "$1" in
        *.tar.gz) tar -xzf "$tmp/$1" -C "$installed" ;;
        *.tar.xz) tar -xJf "$tmp/$1" -C "$installed" ;;
    esac || die "could not extract $1" 'check the archive and available disk space' 3
}

bin="$prefix/bin"
releases="$prefix/lib/multimodal/releases"
mkdir -p "$bin" "$releases" || die "could not create directories under $prefix" 'check write permissions for the install prefix'
[ ! -d "$bin/multimodal" ] || die "$bin/multimodal is a directory" 'move the existing directory and rerun the installer'
installed=$(mktemp -d "$releases/$tag-$package.XXXXXX") ||
    die 'could not stage the installation' 'check the permissions and free space in the install prefix'
stage installing "$prefix"
extract_archive "$archive"
[ -x "$installed/bin/multimodal" ] && [ -d "$installed/libexec/multimodal" ] ||
    die "incomplete release archive $archive" 'choose an archive containing the CLI and its runners' 3

# The program must start before it replaces a working install. --help, because v0.1.0 and v0.1.1 have no --version.
if ! "$installed/bin/multimodal" --help >/dev/null </dev/null; then
    case "$platform" in
        linux-*)
            needs='Linux CPU packages need a 64-bit system with glibc 2.36 or newer (Debian 12, Raspberry Pi OS 12, Ubuntu 24.04); releases up to v0.1.4 need 2.38'
            [ "$backend" = cpu ] ||
                needs='CUDA and ROCm packages need glibc 2.38 or newer (Debian 13, Ubuntu 24.04); on an older system, pass --backend cpu' ;;
        macos-*) needs='macOS packages need macOS 15 or later' ;;
        *) needs='Android packages need Android 10 or newer' ;;
    esac
    die "multimodal $tag does not start on this system" "$needs" 2
fi

cuda_manifest="$installed/libexec/multimodal/runtime/cuda-libraries.txt"
cuda_runners_ready() {
    runners="$installed/libexec/multimodal"
    [ -s "$runners/runtime/cuda-runners.txt" ] || return 1
    while IFS= read -r runner; do
        case "$runner" in ''|*[!a-z0-9-]*) return 1 ;; esac
        help=$("$runners/$runner/multimodal-server" --help 2>&1) || [ "$?" -eq 2 ] || return 1
        case "$help" in *'usage: multimodal-server '*) ;; *) return 1 ;; esac
    done < "$runners/runtime/cuda-runners.txt"
}
if [ "$backend" = cuda ] && [ -f "$cuda_manifest" ]; then
    if ! "$installed/bin/multimodal" --check-cuda-runtime || ! cuda_runners_ready; then
        companion="${archive%."$format"}-runtime.$format"
        [ -n "$only" ] || download_archive "$companion" ${archives#*|}
        extract_archive "$companion"
        cuda_runners_ready || die 'bundled CUDA libraries did not load' 'check the CUDA package and driver' 3
    fi
fi

# A smaller package can take the place of an install with more engines: say which ones go.
replaced=
if [ -n "$only" ] && [ -L "$bin/multimodal" ]; then
    previous=$(readlink "$bin/multimodal")
    for server in "${previous%/bin/multimodal}"/libexec/multimodal/*/multimodal-server; do
        [ -e "$server" ] || continue
        name=${server%/multimodal-server}
        name=${name##*/}
        name=${name%-cpu}
        [ -e "$installed/libexec/multimodal/$name/multimodal-server" ] ||
            [ -e "$installed/libexec/multimodal/$name-cpu/multimodal-server" ] ||
            case " $replaced " in *" $name "*) ;; *) replaced="$replaced $name" ;; esac
    done
fi

# The CLI resolves its executable path to find the runners in the same release.
trap '' INT TERM
ln -s "$installed/bin/multimodal" "$installed/entry" && mv -f "$installed/entry" "$bin/multimodal" ||
    die "could not install $bin/multimodal" 'check write permissions in the bin directory'
release=$installed
installed=
trap 'exit 130' INT
trap 'exit 143' TERM

add_to_path() {
    line='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac'
    for profile in "$@"; do
        grep -Fqx "$line" "$profile" 2>/dev/null || printf '\n%s\n' "$line" >> "$profile" || return
    done
}

case ":$PATH:" in
    *":$bin:"*) ;;
    *)
        if [ "$prefix" = "$HOME/.local" ]; then
            shell=${SHELL:-/bin/sh}
            case "${shell##*/}" in
                bash)
                    login="$HOME/.profile"
                    if [ -f "$HOME/.bash_login" ]; then login="$HOME/.bash_login"; fi
                    if [ -f "$HOME/.bash_profile" ]; then login="$HOME/.bash_profile"; fi
                    add_to_path "$login" "$HOME/.bashrc" ;;
                zsh) add_to_path "${ZDOTDIR:-$HOME}/.zshrc" ;;
                fish) "$shell" -c 'fish_add_path -- "$argv[1]"' "$bin" ;;
                *) add_to_path "$HOME/.profile" ;;
            esac && printf 'hint: open a new terminal to load the updated PATH\n' >&2 ||
                printf 'hint: add %s to PATH in your shell profile\n' "$bin" >&2
        else
            printf 'hint: add %s to PATH in your shell profile\n' "$bin" >&2
        fi
        ;;
esac

printf 'installed    %s (%s, %s)\n' "$bin/multimodal" "$tag" "$backend"
if [ -f "$release/RUNTIME.txt" ]; then cat "$release/RUNTIME.txt" >&2; fi
if [ -n "$only" ]; then
    say built "in $((($(date +%s) - started + 59) / 60)) minutes; $(du -sh "$release" 2>/dev/null | cut -f1) installed"
    say '' "$build_dir holds $(du -sh "$build_dir" 2>/dev/null | cut -f1): a rerun reuses it, delete it to free the space"
    if [ -n "$replaced" ]; then
        say note "this replaces an install that also had:$replaced"
        say '' "get everything back with: curl -fsSL https://raw.githubusercontent.com/$repo/main/install.sh | sh"
    fi
fi
