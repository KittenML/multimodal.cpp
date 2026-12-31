#!/bin/sh
set -eu

# All of it is in main, called on the last line, so that a download cut short does nothing.
main() {

repo=KittenML/multimodal.cpp
prefix=${MULTIMODAL_PREFIX:-"$HOME/.local"}
tag=
backend=
variant=
only=
source_label=
usage='usage: sh install.sh [--backend cpu|cuda|rocm] [--kitten] [release-tag]
       sh install.sh --only NAME,NAME [--backend cpu|cuda|rocm] [branch, tag or commit]'

die() {
    printf 'error: %s\nhint: %s\n' "$1" "$2" >&2
    exit "${3:-1}"
}

stage() {
    if [ -t 2 ]; then printf '%-12s %s\n' "$1" "$2" >&2; fi
}

say() { printf '%-12s %s\n' "$1" "$2" >&2; }

# --only builds code for the GPUs in this computer, so it looks closer than the download does.
# MULTIMODAL_SYSTEM_ROOT stands in for / in the tests.
system_root=${MULTIMODAL_SYSTEM_ROOT:-}

# A GPU of this PCI vendor is in the computer, with or without a driver. AMD's Instinct cards are accelerators
# (class 0x12), not display devices.
pci_gpu() {
    for device in "$system_root"/sys/bus/pci/devices/*; do
        [ "$(cat "$device/vendor" 2>/dev/null)" = "$1" ] || continue
        case $1:$(cat "$device/class" 2>/dev/null) in *:0x03*|0x1002:0x12*) return 0 ;; esac
    done
    return 1
}

# The driver is loaded and nvidia-smi is there, but it fails or lists no GPU: the GPU may well work.
smi_fails() {
    pci_gpu 0x10de && [ -e "$system_root/proc/driver/nvidia/version" ] && command -v nvidia-smi >/dev/null &&
        ! nvidia-smi -L </dev/null 2>/dev/null | grep -q '^GPU [0-9]'
}

# What to do about an NVIDIA (cuda) or AMD (rocm) GPU that is in the computer without a working driver. Nothing when it
# has one, or when there is none.
driver_fix() {
    if [ "$1" = cuda ]; then
        { pci_gpu 0x10de && [ ! -e "$system_root/proc/driver/nvidia/version" ]; } || return 0
        ! nvidia-smi -L </dev/null 2>/dev/null | grep -q '^GPU [0-9]' || return 0
        in_container='install the NVIDIA driver on the host, then start the container with --gpus all'
        gpu_command='sudo apt-get update && sudo ubuntu-drivers install && sudo reboot'
    else
        pci_gpu 0x1002 || return 0
        if [ -e "$system_root/dev/kfd" ]; then
            [ -r "$system_root/dev/kfd" ] && [ -w "$system_root/dev/kfd" ] ||
                echo 'run: sudo usermod -aG render,video $USER, then log in again'
            return 0
        fi
        in_container='start the container with --device /dev/kfd --device /dev/dri'
        gpu_command='sudo apt-get install -y linux-modules-extra-$(uname -r) && sudo modprobe amdgpu'
    fi
    if [ -e "$system_root/.dockerenv" ] || [ -e "$system_root/run/.containerenv" ]; then
        echo "$in_container"
    elif grep -qs '^ID=ubuntu$' "$system_root/etc/os-release"; then
        echo "run: $gpu_command"
    elif [ "$1" = cuda ]; then
        echo 'install the NVIDIA driver for your distribution'
    else
        echo 'install the AMD driver (https://rocm.docs.amd.com)'
    fi
}

# The compute capability of each NVIDIA GPU the driver lists: 8.6 is written 86.
nvidia_caps() {
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null </dev/null | tr -d '. \r' |
        grep -E '^[0-9]+$' | sort -u
}

# The ROCm name of each AMD GPU the compute driver lists: gfx_target_version 110000 is gfx1100.
amd_targets() {
    # cat, not awk on the files: a container cannot read the other GPUs' nodes, and awk stops at the first of those.
    for version in $(cat "$system_root"/sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null |
            awk '$1 == "gfx_target_version" && $2 > 0 { print $2 }' | sort -u); do
        printf 'gfx%d%x%x\n' $((version / 10000)) $((version / 100 % 100)) $((version % 100))
    done
}

# The AMD GPUs of the release's ROCm packages.
rocm_covers() {
    case "$1" in gfx1030|gfx110[0-2]|gfx115[01]|gfx120[01]|gfx942|gfx950) return 0 ;; esac
    return 1
}

# Sets $backend for --only, and stops rather than build GPU code that cannot run here or drop a GPU without a word.
only_backend() {
    case "$backend" in
        cpu) return 0 ;;
        '')
            if [ -n "$(nvidia_caps)" ]; then
                backend=cuda
            elif pci_gpu 0x10de; then
                die 'this computer has an NVIDIA GPU whose driver does not answer' \
                    'make nvidia-smi list it (install or repair the driver), or add --backend cpu' 2
            elif [ -e "$system_root/dev/kfd" ] && [ -n "$(amd_targets)" ]; then
                backend=rocm
            else
                backend=cpu
                ! pci_gpu 0x1002 || say note 'the AMD GPU here has no compute driver (/dev/kfd): building for the CPU'
                return 0
            fi ;;
    esac
    if [ "$backend" = cuda ] && [ -z "${CUDAARCHS:-}" ]; then
        caps=$(nvidia_caps)
        [ -n "$caps" ] || die 'nvidia-smi finds no NVIDIA GPU' 'install the NVIDIA driver, or add --backend cpu' 2
        for cap in $caps; do [ "$cap" -lt 75 ] || return 0; done
        die "the CUDA build starts at compute capability 7.5 (Turing); this computer has $(echo $caps | sed 's/\([0-9]\) /\1, /g')" \
            'add --backend cpu' 2
    elif [ "$backend" = rocm ] && [ -z "${HIPARCHS:-}" ]; then
        targets=$(amd_targets)
        for target in $targets; do ! rocm_covers "$target" || return 0; done
        [ -n "$targets" ] ||
            die 'the AMD compute driver lists no GPU' 'install the amdgpu driver, or add --backend cpu' 2
        # An integrated GPU is the usual case: build for the CPU unless ROCm was asked for.
        [ -z "$requested" ] || die "the ROCm build does not cover the AMD GPU here ($(echo $targets))" 'add --backend cpu' 2
        say note "the ROCm build does not cover this AMD GPU ($(echo $targets)): building for the CPU"
        backend=cpu
    fi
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
            case "$2" in
                -*|,*|*,) die "write the names as one list with commas, not '$2'" '--only kokoro,whisper' ;;
            esac
            only=${only:+$only,}$2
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
        if [ -n "$only" ]; then
            only_backend
        elif [ -z "$backend" ]; then
            if devices=$(nvidia-smi -L 2>/dev/null) && printf '%s\n' "$devices" | grep -q '^GPU [0-9]'; then
                backend=cuda
            elif [ -c /dev/kfd ] && grep -Fsxq 0x1002 /sys/class/drm/card[0-9]*/device/vendor 2>/dev/null; then
                backend=rocm
            else
                backend=cpu
            fi
        fi
        # A GPU that cannot be used is said aloud, with the command, rather than left unused or to fail later.
        if [ -z "$only" ]; then
            case "$requested:$backend" in
                cpu:*) gpus= ;;
                :cpu) gpus='cuda rocm' ;;
                *) gpus=$backend ;;
            esac
            for gpu in $gpus; do
                [ "$gpu$variant" != rocm-kitten ] || continue  # it would run on the CPU all the same
                if [ "$gpu" = cuda ] && smi_fails; then
                    say note 'nvidia-smi fails or does not answer, so the NVIDIA GPU here may not work: run nvidia-smi to see why.'
                    continue
                fi
                fix=$(driver_fix "$gpu")
                [ -n "$fix" ] || continue
                case "$gpu" in cuda) vendor=NVIDIA ;; *) vendor=AMD ;; esac
                # The CUDA package does not install without the driver; the ROCm one does, and runs once it is there.
                [ "$requested" != cuda ] ||
                    die 'the NVIDIA GPU here has no working driver' "$fix, then run this installer again" 2
                say note "the $vendor GPU here has no working driver. To use it, $fix, then run this installer again."
            done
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
        [ -z "$only" ] || ! pci_gpu 0x10de ||
            say note 'the NVIDIA GPU here is not used: Linux ARM64 has CPU builds only'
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

if [ -n "$variant" ] && [ "$backend" = rocm ]; then
    [ -z "$requested" ] || die 'there is no Kitten package for AMD GPUs' 'leave out --kitten or --backend rocm' 2
    say note 'the Kitten package runs on the CPU here. For the AMD GPU, leave out --kitten.'
    backend=cpu
fi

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
    *[!a-zA-Z0-9._+/-]*) die 'invalid release tag' 'pass a published release tag' 3 ;;
    */*) [ -n "$only" ] || die 'invalid release tag' 'pass a published release tag' 3 ;;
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
        releases=$(github_get --silent --speed-limit 1 --speed-time 30 -H 'Accept: application/vnd.github+json' \
            "$api?per_page=100&page=$page") || {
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
        printf 'No release with a %s package was found%s; %s\n' "$package" "${tag:+ for $tag}" \
            "${variant:+leave out --kitten for the full package, or }build from source: docs/build.md" >&2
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
    mkdir -p "$build_dir" ||
        die "could not write to $build_dir" 'set MULTIMODAL_BUILD_DIR to a writable directory' 3
    # The build runs tools it keeps in this folder, so nobody else may have made it.
    [ -O "$build_dir" ] || die "$build_dir belongs to another user" 'set MULTIMODAL_BUILD_DIR to a folder of your own' 2
    tmp=$(mktemp -d "$build_dir/install.XXXXXX") ||
        die "could not write to $build_dir" 'set MULTIMODAL_BUILD_DIR to a writable directory' 3
fi
installed= unpacking=
# $tmp/stop ends an unpack that still waits for its download, and emptying the downloads ends one that has them all.
# Nothing is removed while it may be writing, and a second Ctrl-C does not cut that short. The wait names the job:
# bash can loop for ever on a bare wait after a signal, and macOS's bash rejects ${!-} under set -u.
trap 'trap "" HUP INT TERM; : >"$tmp/stop"
    for file in "$tmp"/*.tar.*; do [ ! -f "$file" ] || : >"$file"; done
    [ -z "$unpacking" ] || wait "$unpacking" 2>/dev/null || :
    rm -rf "$tmp"; if [ -n "$installed" ]; then rm -rf "$installed"; fi' 0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# One connection to GitHub can crawl or stop while the next runs at full speed. A try that stays under 100 kB/s for
# 30 s goes on over a new connection, from the bytes that are here. The last two give up only when nothing arrives,
# so that a slow line still finishes.
download_asset() {
    asset=$1 id=$2
    for slowest in 100000 100000 100000 1 1; do
        if [ -t 2 ]; then set -- --progress-bar; else set -- --silent; fi
        set -- "$@" --continue-at - --speed-limit "$slowest" --speed-time 30 -o "$tmp/$asset"
        if [ -n "$token" ]; then
            github_get "$@" -H 'Accept: application/octet-stream' "$api/assets/$id" && return 0
        else
            curl -q --fail --location "$@" "https://github.com/$repo/releases/download/$tag/$asset" && return 0
        fi
        # The server cannot go on from there: start again, in the same file, which the unpack has open.
        [ "$?" -ne 33 ] || : >"$tmp/$asset"
        say retrying "$asset"
        sleep 2
    done
    if [ -n "$token" ]; then die "could not download $asset" 'check the release tag and GH_TOKEN access' 3; fi
    die "could not download $asset" 'check the release tag or set GH_TOKEN for private access' 3
}

# Waits a moment for more of a download, or ends the unpack when there will be none.
pause() {
    [ ! -e "$tmp/stop" ] && kill -0 $$ 2>/dev/null || exit 1
    sleep 0.2 2>/dev/null || sleep 1
}

# Writes $tmp/$1 to stdout while it is downloaded, until $tmp/$1.done says it is whole, and then removes it.
follow() {
    arriving=$tmp/$1
    while [ ! -e "$arriving" ] && [ ! -e "$arriving.done" ]; do pause; done
    exec 4<"$arriving"
    # Each cat goes on from where the one before it stopped.
    while [ ! -e "$arriving.done" ]; do cat <&4; pause; done
    cat <&4
    rm -f "$arriving"
}

# xz takes 36 and 58 s for the two CUDA archives on one thread and can use every core, each holding a block of up to
# 192 MiB. It does not see a container's limit, so it gets 3/4 of the memory this process may use, and takes as many
# threads as fit. Where that cannot be read, its own default stays.
xz_options() {
    group=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)
    set -- /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes
    while [ -n "${group%/}" ]; do set -- "$@" "/sys/fs/cgroup$group/memory.max"; group=${group%/*}; done
    grep . /proc/meminfo "$@" 2>/dev/null | awk -F: '
        /meminfo:MemAvailable:/ { free = $NF / 1024 }
        /memory[.](max|limit_in_bytes):[0-9]/ { if (!limit || $NF / 1048576 < limit) limit = $NF / 1048576 }
        END {
            if (!free) exit
            if (limit && limit < free) free = limit
            free *= 3 / 4
            # One thread needs 65 MiB, so never less than that. Without the brackets, > would write a file.
            printf "-T0 --memlimit=%dMiB", (free > 128 ? free : 128)
        }'
}

# Unpacks $2, a file or - for stdin, into the staged install; $1 is the archive's name. The decompressor is our own
# pipe: GNU tar's -z on stdin passes it 10 KiB at a time, which took 5 and 7 s longer for the two CUDA archives.
untar() {
    case "$1" in
        *.tar.gz) set -- gzip "$2" ;;
        *.tar.xz)
            # macOS's tar reads xz by itself where there is no xz program.
            command -v xz >/dev/null || { tar -xJf "$2" -C "$installed"; return; }
            set -- xz "$2" ;;
    esac
    rm -f "$tmp/broken"
    # A pipe tells only tar's status, so a failed decompressor leaves a mark. What tar leaves unread is read here.
    # gzip ignores XZ_DEFAULTS. The person's own XZ_DEFAULTS and XZ_OPT still count.
    { XZ_DEFAULTS="$(xz_options) ${XZ_DEFAULTS-}" "$1" -dc "$2" || : >"$tmp/broken"; } |
        { unpacked=0; tar -xf - -C "$installed" || unpacked=$?; cat >/dev/null; exit "$unpacked"; } &&
        [ ! -e "$tmp/broken" ]
}

sha256() { if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi; }

# The same bytes go to tar and to the hash. $1 is the archive, the rest the files it arrives in. When tar stops
# early, the rest is still read, so that the hash is of the whole download. This runs in the background: like Ctrl-C,
# a hang-up or TERM does not reach it, and the installer ends it.
unpack_stream() {
    whole=$1; shift
    trap '' HUP TERM
    { failed=0; untar "$whole" - 2>"$tmp/unpack.log" || failed=1; cat >/dev/null; exit "$failed"; } <"$tmp/$whole.pipe" &
    for file do follow "${file%:*}"; done | tee "$tmp/$whole.pipe" | sha256 >"$tmp/$whole.sha256"
    wait "$!"
}

check_archive() {
    expected=$(awk -v file="$1" '{ sub(/\r$/, ""); if ($2 == file || $2 == "*" file) print $1 }' "$tmp/SHA256SUMS")
    [ "${#expected}" = 64 ] && [ "$(printf '%s' "$expected" | tr A-F a-f)" = "${2%% *}" ] ||
        die "checksum verification failed for $1" 'check SHA256SUMS on the release and retry' 3
}

# Downloads $1 (its asset id, or 0 and the ids of its parts) and unpacks it into $installed as it arrives. Nothing
# unpacked is run or installed unless the checksum matches.
download_archive() {
    wanted=$1; shift
    [ "$#" -gt 0 ] || die "the release is missing $wanted" 'check the release assets and tag' 3
    pieces=$wanted:$1
    if [ "$1" = 0 ]; then
        shift
        pieces= part_number=1
        for part_id do
            part=$(printf '%s.part%03d' "$wanted" "$part_number")
            [ "$part_id" != 0 ] || die "the release is missing $part" 'check the release assets and tag' 3
            pieces="$pieces $part:$part_id"
            part_number=$((part_number + 1))
        done
    fi
    command -v sha256sum >/dev/null || command -v shasum >/dev/null ||
        die 'no SHA256 utility found' 'install sha256sum or shasum' 3
    # On macOS the unpacker can stay blocked on the FIFO after the download and checksum finish.
    # The Mac package is small enough to keep until it has been checked and unpacked.
    if [ "$platform" = macos-arm64 ]; then
        stage downloading "$wanted"
        for piece in $pieces; do
            download_asset "${piece%:*}" "${piece#*:}"
            if [ "${piece%:*}" != "$wanted" ]; then
                cat "$tmp/${piece%:*}" >>"$tmp/$wanted" ||
                    die "could not append ${piece%:*} to $wanted" 'check available disk space' 3
                rm -f "$tmp/${piece%:*}"
            fi
        done
        stage verifying "$wanted"
        actual=$(sha256 <"$tmp/$wanted")
        check_archive "$wanted" "$actual"
        extract_archive "$wanted"
        return
    fi
    mkfifo "$tmp/$wanted.pipe" || die 'could not create a pipe' 'set TMPDIR to a folder on a local disk' 3
    stage downloading "$wanted"
    # The names have no spaces: release_page took only tags made of A-Za-z0-9._+-.
    # shellcheck disable=SC2086
    unpack_stream "$wanted" $pieces &
    unpacking=$!
    for piece in $pieces; do
        download_asset "${piece%:*}" "${piece#*:}"
        : >"$tmp/${piece%:*}.done"
    done
    stage verifying "$wanted"
    failed=0
    wait "$unpacking" || failed=1
    cat "$tmp/unpack.log" >&2
    check_archive "$wanted" "$(cat "$tmp/$wanted.sha256")"
    [ "$failed" = 0 ] || die "could not extract $wanted" 'check the archive and available disk space' 3
}

# --only: build a package with just these engines from source. It is then installed like a downloaded one.
# MULTIMODAL_REPOSITORY is where the sources come from, MULTIMODAL_BUILD_DIR where they and the build files stay.
cuda_image=nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43
rocm_image=rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
mac_formulae='bash cmake ninja boost nlohmann-json coreutils libomp openblas libpng icu4c pkgconf lame opus nasm rust'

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

# Says what apt is going to change, then installs these: nothing is removed, and what is installed already stays as
# it is unless a new package needs a newer version.
apt_add() {  # $1 = what they are, then the packages
    need_apt "$1"
    shift
    say installing "with '$apt update' and '$apt install': $*"
    $apt update -qq </dev/null || return
    upgrades=$(apt-get -s install --no-install-recommends --no-upgrade "$@" 2>/dev/null </dev/null |
        awk '$1 == "Inst" && $3 ~ /^\[/ { printf " %s", $2 }')
    [ -z "$upgrades" ] || say '' "the new packages need newer versions of these, which are upgraded:$upgrades"
    $apt install -y --no-install-recommends --no-upgrade --no-remove "$@" </dev/null
}

# The installed developer kit that can build for this GPU. Docker is preferred: it needs none of this.
toolkit_ready() {
    if [ "$backend" = cuda ]; then
        # An older nvcc on PATH (Ubuntu's nvidia-cuda-toolkit) must not hide a newer toolkit somewhere else.
        for nvcc in "$(command -v nvcc || true)" "${CUDA_PATH:+$CUDA_PATH/bin/nvcc}" "$system_root/usr/local/cuda/bin/nvcc"; do
            [ -x "$nvcc" ] && "$nvcc" --version | grep -Eq 'release 12\.([89]|[1-9][0-9])' || continue
            toolkit=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
            set -- "$toolkit"/lib64/libcublas.so.*
            [ -e "$1" ] || continue
            export CUDA_PATH="$toolkit" PATH="$toolkit/bin:$PATH"
            return 0
        done
        return 1
    else
        toolkit=${ROCM_PATH:-/opt/rocm}
        [ -x "$toolkit/bin/hipcc" ] && grep -q '^7\.2\.' "$toolkit/.info/version" 2>/dev/null || return 1
        for library in hipblas hipblaslt rocblas rocrand hipcub; do
            [ -d "$toolkit/include/$library" ] || return 1
        done
        export ROCM_PATH="$toolkit" PATH="$toolkit/bin:$PATH" LD_LIBRARY_PATH="$toolkit/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

choose_gpu_build() {
    if [ "$backend" = cuda ]; then
        wanted='the CUDA 12.8 toolkit or a later 12.x (https://developer.nvidia.com/cuda-12-8-1-download-archive)'
        nvidia-smi -L 2>/dev/null </dev/null | grep -q '^GPU [0-9]' ||
            die 'nvidia-smi finds no NVIDIA GPU' 'install the NVIDIA driver, or add --backend cpu' 2
    else
        wanted='ROCm 7.2 with hipblas-dev hipblaslt-dev rocblas-dev rocrand-dev hipcub-dev (https://rocm.docs.amd.com)'
    fi
    get_docker='install Docker with: curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker "$USER" (then log in again)'
    ! command -v docker >/dev/null ||
        get_docker='join the docker group to use the installed Docker: sudo usermod -aG docker "$USER" (then log in again)'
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
            case "$target" in
                75|80|86|89|90|100|120) list="$list${list:+;}$target" ;;
                *) [ "$target" -lt 75 ] || return 0 ;;
            esac
        done
        [ -z "$list" ] || export CUDAARCHS="$list"
    elif [ "$backend" = rocm ] && [ -z "${HIPARCHS:-}" ]; then
        list=
        for target in $(amd_targets); do
            ! rocm_covers "$target" || list="$list${list:+;}$target"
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
    check_disk
    [ "$memory" -ge 6 ] ||
        printf 'note: this computer has %s GB of memory; the build runs one step at a time and can take hours\n' "$memory" >&2
    if [ -z "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
        jobs=$((memory / 3))
        [ "$jobs" -le "$cpus" ] || jobs=$cpus
        [ "$jobs" -ge 1 ] || jobs=1
        export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
    fi
}

# The folder, or the nearest one above it that exists.
existing() {
    folder=$1
    while [ ! -d "$folder" ]; do folder=$(dirname "$folder"); done
    printf '%s\n' "$folder"
}

mount_of() { df -Pk "$1" | awk 'NR == 2 { print $NF }'; }

room_for() {  # $1 = folder, $2 = GB it has to take
    [ "$2" -gt 0 ] || return 0
    free=$(df -Pk "$1" | awk 'NR == 2 { print int($4 / 1048576) }')
    [ "$free" -ge "$2" ] ||
        die "the build needs about $2 GB free in $1, which has $free GB" \
            'free some space; MULTIMODAL_BUILD_DIR and MULTIMODAL_PREFIX move the build and the program' 2
}

# What goes where: the build (less what an earlier one left), Docker's image if it is new, and the program.
# Folders on the same filesystem add up.
check_disk() {
    build_gb=10 program_gb=1 image_gb=0 image_dir=
    [ "$backend" = cpu ] || [ "$backend" = metal ] || { build_gb=30; program_gb=5; }
    have=$(du -sk "$build_dir" 2>/dev/null | awk '{ print int($1 / 1048576) }')
    build_gb=$((build_gb - ${have:-0}))
    [ "$build_gb" -ge 2 ] || build_gb=2
    program_dir=$(existing "$prefix")
    if [ "$method" = docker ]; then
        image=$cuda_image
        [ "$backend" = cuda ] || image=$rocm_image
        image_dir=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null </dev/null) || image_dir=
        # Docker Desktop keeps its images inside a virtual machine: there is no folder here to measure.
        if [ -d "$image_dir" ] && ! docker image inspect "$image" >/dev/null 2>&1 </dev/null; then image_gb=25; fi
    fi
    if [ "$image_gb" -gt 0 ] && [ "$(mount_of "$image_dir")" = "$(mount_of "$build_dir")" ]; then
        build_gb=$((build_gb + image_gb)) image_gb=0
    fi
    if [ "$(mount_of "$program_dir")" = "$(mount_of "$build_dir")" ]; then
        build_gb=$((build_gb + program_gb)) program_gb=0
    fi
    room_for "$build_dir" "$build_gb"
    room_for "$image_dir" "$image_gb"
    room_for "$program_dir" "$program_gb"
}

fetch_sources() {
    command -v git >/dev/null || apt_add git git ca-certificates ||
        die 'could not install git' 'install git and rerun the installer' 3
    if [ -n "$(ls -A "$sources" 2>/dev/null)" ] && [ ! -e "$sources/.git/multimodal-installer" ]; then
        die "$sources has files this installer did not put there" 'set MULTIMODAL_BUILD_DIR to another folder' 2
    fi
    say fetching "$ref from $repository into $sources"
    [ -d "$sources/.git" ] || { git init -q "$sources" && : >"$sources/.git/multimodal-installer"; }
    git -C "$sources" fetch -q --depth 1 "$repository" "$ref" </dev/null ||
        die "could not fetch $ref from $repository" \
            'check the connection and the branch, tag or commit; several names for --only are separated by commas' 3
    git -C "$sources" checkout -q --detach FETCH_HEAD ||
        die "the sources in $sources have changes of their own" 'save them, then remove the folder and rerun' 3
    grep -q -- '--list' "$sources/tools/release_linux_deps.sh" 2>/dev/null ||
        die "$ref is older than install.sh --only" 'leave out the ref to build main' 3
}

check_engines() {
    engines=$(python3 "$sources/tools/package_release.py" check "$platform" "$backend" build/only-package \
        --only "$only" --check-only </dev/null) || exit 2
    say engines "$engines"
    # Chatterbox Turbo's CUDA engine is the one that needs more than the toolkit. The Docker build has it.
    case "$method $backend, $engines, " in
        'native cuda,'*' turbo, '*)
            [ -e /usr/include/x86_64-linux-gnu/cudnn.h ] || [ -e /usr/include/cudnn.h ] ||
                [ -e "$CUDA_PATH/include/cudnn.h" ] || die 'the turbo engine also needs cuDNN 9' \
                "install libcudnn9-cuda-12 and libcudnn9-dev-cuda-12 from NVIDIA's apt repository, or use Docker" 3 ;;
    esac
}

# Only the missing packages, from the apt sources this computer has. Nothing is removed, no source is added and
# no file is replaced; release_linux_deps.sh does those things, for throwaway build images.
linux_tools() {
    missing=
    for dependency in $(bash "$sources/tools/release_linux_deps.sh" --list); do
        dpkg-query -W -f='${Status}' "$dependency" 2>/dev/null | grep -q 'ok installed' || missing="$missing $dependency"
    done
    # shellcheck disable=SC2086
    [ -z "$missing" ] || apt_add 'the build tools' $missing ||
        die 'could not install the build tools' 'see the apt messages above' 3
    new_enough_cmake || kitware_cmake
}

new_enough_cmake() {
    cmake --version 2>/dev/null |
        awk 'NR == 1 { split($3, v, "."); found = v[1] > 3 || v[1] == 3 && v[2] >= 28 } END { exit !found }'
}

# The system's CMake is too old (Debian 12: 3.25): it stays, and the build uses Kitware's from its own folder.
kitware_cmake() {
    case $(uname -m) in
        aarch64|arm64) machine=aarch64 sum=b4cc788d63112b2749b40627e719eb5d3b8ed8f00c36d77189f4019cfe64bc9e ;;
        *) machine=x86_64 sum=5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf ;;
    esac
    name=cmake-3.31.6-linux-$machine
    export PATH="$build_dir/$name/bin:$PATH"
    ! new_enough_cmake || return 0
    say installing "CMake 3.31.6 into $build_dir; the system's own stays"
    curl -fsSL --retry 3 "https://github.com/Kitware/CMake/releases/download/v3.31.6/$name.tar.gz" -o "$tmp/$name.tar.gz" &&
        printf '%s  %s\n' "$sum" "$tmp/$name.tar.gz" | sha256sum -c - >/dev/null &&
        tar -xzf "$tmp/$name.tar.gz" -C "$build_dir" && hash -r && new_enough_cmake ||
        die 'could not install CMake' 'install CMake 3.28 or newer and rerun the installer' 3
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
    # This package is for this Mac, and Homebrew's libraries are built for its macOS: the release packages' 15.0 would
    # refuse them on a newer one.
    export ICU_ROOT="$("$brew" --prefix icu4c)" CMAKE_PREFIX_PATH="$("$brew" --prefix libomp)"
    export MACOSX_DEPLOYMENT_TARGET="$(sw_vers -productVersion | cut -d. -f1).0"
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
    say building "in Docker image ${image%@*} (several GB on the first run)"
    # Without the images' own entry point, which greets with a warning that the build sees no GPU.
    # The container runs as root, so it gives the files back to the owner /src has inside it: plain, rootless and
    # Desktop Docker each map users differently. It removes the last build's output ($4), which is still root's if
    # that container was killed. The build runs beside the first shell, so that Ctrl-C ends all of it at once:
    # passing the signal on is not enough, apt-get swallows it while it unpacks and the script would carry on.
    docker run --rm --init -v "$sources:/src" -w /src -e MULTIMODAL_BACKEND="$backend" \
        -e CMAKE_BUILD_PARALLEL_LEVEL -e CUDAARCHS -e HIPARCHS --entrypoint bash "$image" \
        -c 'o=$(stat -c %u:%g /src); trap "chown -R $o /src" EXIT
            trap "kill -TERM -1 2>/dev/null; sleep 2; kill -KILL -1 2>/dev/null; exit 130" INT TERM
            rm -rf "$4"; bash tools/release_gpu_container.sh "$@" & wait $!' build "$@" </dev/null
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
    source_commit=$(git -C "$sources" rev-parse --verify 'HEAD^{commit}') ||
        die 'could not identify the checked-out source commit' 'check the source checkout and rerun the installer' 3
    source_label=source-$(printf '%.12s' "$source_commit")
    case "$ref" in
        v[0-9]*) tag=$ref ;;
        *) tag=$(printf '%s' "$ref" | tr -c 'a-zA-Z0-9._+' '-')-$commit ;;
    esac
    output=build/only-package
    [ "$method" = docker ] || rm -rf "${sources:?}/$output"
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
fi

extract_archive() {
    untar "$1" "$tmp/$1" || die "could not extract $1" 'check the archive and available disk space' 3
}

bin="$prefix/bin"
releases="$prefix/lib/multimodal/releases"
mkdir -p "$bin" "$releases" || die "could not create directories under $prefix" 'check write permissions for the install prefix'
[ ! -d "$bin/multimodal" ] || die "$bin/multimodal is a directory" 'move the existing directory and rerun the installer'
stage_label=${source_label:-$tag}
# A hidden folder until every check has passed; only then does it get a release's name.
installed=$(mktemp -d "$releases/.$stage_label-$package.XXXXXX") ||
    die 'could not stage the installation' 'check the permissions and free space in the install prefix'
if [ -n "$only" ]; then extract_archive "$archive"; else download_archive "$archive" ${archives%%|*}; fi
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
        if [ -n "$only" ]; then extract_archive "$companion"; else download_archive "$companion" ${archives#*|}; fi
        cuda_runners_ready || die 'bundled CUDA libraries did not load' 'check the CUDA package and driver' 3
    fi
fi

# A smaller package can take the place of an install with more engines: say which ones go.
replaced=
previous=$(readlink "$bin/multimodal" 2>/dev/null) || previous=
if [ -z "$only$variant" ]; then
    case "$previous" in
        */releases/*-kitten.*/bin/multimodal)
            say note 'this replaces the small Kitten package with the full one. To keep the small one, add --kitten.' ;;
    esac
elif [ -n "$previous" ]; then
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
trap '' HUP INT TERM
stage installing "$prefix"
release=${installed##*/.}
# An ending in capitals cannot be taken for a word by the clean-up below.
release=$releases/${release%.*}.$(printf '%s' "${release##*.}" | LC_ALL=C tr a-z A-Z)
# The folder keeps entry until the link leads to it: the clean-up of another update leaves it alone until then.
ln -s "$release/bin/multimodal" "$installed/entry" && mv "$installed" "$release" ||
    die "could not install into $releases" 'check write permissions for the install prefix'
installed=$release
mv -f "$installed/entry" "$bin/multimodal" ||
    die "could not install $bin/multimodal" 'check write permissions in the bin directory'
installed=
trap 'exit 129' HUP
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
fi
if [ -n "$replaced" ]; then
    say note "this replaces an install that also had:$replaced"
    place=
    [ "$prefix" = "$HOME/.local" ] ||
        place="MULTIMODAL_PREFIX='$(printf '%s' "$prefix" | sed "s/'/'\\\\''/g")' "
    say '' "get everything back with: curl -fsSL https://raw.githubusercontent.com/$repo/main/install.sh | ${place}sh"
fi
# an older release has no `ui` command
if "$bin/multimodal" ui --help >/dev/null 2>&1; then say '' 'open the page with: multimodal ui'
else say '' 'open the page with: multimodal run'; fi

# Whether a program may still run from this folder: the CLI, or an engine it started.
may_run_from() {
    folder=$(cd -P "$1" && pwd -P) || return 0
    if [ "$platform" != macos-arm64 ]; then
        # maps names every file that a program has loaded. Its exe link can name the system's linker (Termux).
        [ ! -r /proc/self/maps ] || grep -Fqs -- "$folder/" /proc/[0-9]*/maps
        return
    fi
    # lsof prints the numbers of the programs, or why it could not look. It can wait for a disk that does not answer:
    # after 20 seconds this folder and all others count as in use, as its late answer could be read as one about them.
    [ -z "$stuck" ] || return 0
    : >"$tmp/lsof"
    { lsof -w -t +D "$folder" || :; echo end; } >>"$tmp/lsof" 2>&1 &
    tries=0
    until grep -qx end "$tmp/lsof"; do
        tries=$((tries + 1))
        [ "$tries" -le 100 ] || { stuck=1; return 0; }
        sleep 0.2
    done
    [ "$(cat "$tmp/lsof")" != end ]
}

# The installs before this one go, except one that still runs. Only what has a name that this installer gives is touched;
# an ending of small letters alone can be a word (.backup), so such a folder stays.
gone= stuck=
for old in "$releases"/*; do
    name=${old##*/}
    printf '%s\n' "$name" | LC_ALL=C grep -E \
        '^[a-zA-Z0-9][a-zA-Z0-9._+-]*-(linux|macos|android)-(x64|arm64)(-[a-z]+)*\.[a-zA-Z0-9]{6}$' |
        LC_ALL=C grep -qv '\.[a-z]*$' || continue
    [ -d "$old" ] && [ ! -L "$old" ] && [ ! -L "$old/entry" ] || continue
    [ "$old/bin/multimodal" != "$(readlink "$bin/multimodal")" ] || continue
    if may_run_from "$old"; then
        size=$(du -sh "$old" 2>/dev/null | awk '{ print $1 }')  # a Mac puts spaces before a small size
        say note "${name%.*} may still be running, so it stays: $size in $old. The next update tries again."
    elif rm -rf "$old" 2>/dev/null; then
        gone="$gone, ${name%.*}"
    else
        say note "could not remove an earlier install, $old"
    fi
done
[ -z "$gone" ] || say note "removed earlier installs: ${gone#, }"
}

{ main "$@"; }
