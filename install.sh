#!/bin/sh
set -eu

repo=KittenML/multimodal.cpp
prefix=${MULTIMODAL_PREFIX:-"$HOME/.local"}
tag=
backend=
variant=
usage='usage: sh install.sh [--backend cpu|cuda|rocm] [--kitten] [release-tag]'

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
        -h|--help) printf '%s\n' "$usage"; exit 0 ;;
        -*) die "unknown argument '$1'" "$usage" ;;
        *) [ -z "$tag" ] || die 'expected at most one release tag' "$usage"; tag=$1 ;;
    esac
    shift
done
tag=${tag:-${MULTIMODAL_VERSION:-}}
requested=$backend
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
            if [ "$number" -lt 2038 ] && [ "$backend" != cpu ]; then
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
    [!a-zA-Z0-9]*|*[!a-zA-Z0-9._+-]*) die 'invalid release tag' 'pass a published release tag' 3 ;;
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

archive="multimodal-$tag-$package.$format"
tmp=$(mktemp -d) || die 'could not create a download directory' 'check the permissions and free space in TMPDIR' 3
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

download_asset SHA256SUMS "$sums_id"
download_archive "$archive" ${archives%%|*}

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
        companion="multimodal-$tag-$package-runtime.$format"
        download_archive "$companion" ${archives#*|}
        extract_archive "$companion"
        cuda_runners_ready || die 'bundled CUDA libraries did not load' 'check the CUDA package and driver' 3
    fi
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
