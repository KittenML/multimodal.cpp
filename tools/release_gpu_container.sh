#!/usr/bin/env bash
# Run package_release.py inside a pinned build image (release CI): CUDA, ROCm, or Debian 12 for the Linux CPU
# packages. Arguments go to package_release.py.
set -euo pipefail

backend=${MULTIMODAL_BACKEND:?set MULTIMODAL_BACKEND to cpu, cuda or rocm}
bash tools/release_linux_deps.sh
if [[ "$backend" == cpu ]]; then
  # The gcc image's compiler turns on none of the hardening that Ubuntu's does, which built the releases up to v0.1.4:
  # PIE, BIND_NOW, stack protector and FORTIFY. A specs file beside libgcc adds them to every compile and link.
  harden='%{!fno-stack-protector:%{!fstack-protector*:-fstack-protector-strong}} %{!fno-stack-clash-protection:-fstack-clash-protection}'
  if [[ $(uname -m) == aarch64 ]]; then harden+=' %{!mbranch-protection=*:-mbranch-protection=standard}'; fi
  builtin=$(gcc -dumpspecs) # a specs file replaces the built-in specs, so it starts with all of them
  cat >"$(dirname "$(gcc -print-libgcc-file-name)")/specs" <<SPECS
$builtin

*self_spec:
+ %{!shared:%{!static:%{!static-pie:%{!r:%{!no-pie:-pie}}}}} %{!fpic:%{!fPIC:%{!fpie:%{!fPIE:%{!fno-pic:%{!fno-PIC:%{!fno-pie:%{!fno-PIE:-fPIE}}}}}}}} $harden %{O*:%{!O0:%{!D_FORTIFY_SOURCE*:%{!U_FORTIFY_SOURCE:-D_FORTIFY_SOURCE=3}}}}

*link:
+ %{pie:-z now}

SPECS
  echo 'int main(void) { return 0; }' | gcc -x c - -o /tmp/hardened
  readelf -d /tmp/hardened | grep -q 'NOW PIE' || { echo 'error: the gcc specs file did not turn on PIE and BIND_NOW' >&2; exit 1; }
fi
if [[ -n "${CCACHE_DIR:-}" ]]; then
  # Compile cache for every CMake project the runner recipes configure (CMake reads these launcher variables).
  apt-get install -y --no-install-recommends ccache
  apt-get clean
  for language in C CXX CUDA HIP; do export "CMAKE_${language}_COMPILER_LAUNCHER=ccache"; done
  # SDK sources are cloned into fresh temporary directories: hash paths relative to the checkout, hash the
  # x86-64-v3 compiler wrappers (rewritten each run) by content, and accept just-cloned headers in direct mode.
  export CCACHE_BASEDIR="$PWD" CCACHE_NOHASHDIR=true CCACHE_COMPILERCHECK=content
  export CCACHE_SLOPPINESS=include_file_mtime,include_file_ctime
fi
git config --global --add safe.directory "$PWD"
export CARGO_HOME="$PWD/.mmhome/cargo" RUSTUP_HOME="$PWD/.mmhome/rustup"
curl -fsSL --retry 3 https://sh.rustup.rs |
  sh -s -- -y --profile minimal --default-toolchain 1.91.1 --no-modify-path
export PATH="$CARGO_HOME/bin:$PATH"
if [[ "$backend" == rocm ]]; then
  export PATH="/opt/rocm/bin:$PATH"
  export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ "$backend" == cuda ]] && ! ldconfig -p | grep -q 'libcuda\.so\.1 '; then
  # The image has no NVIDIA driver. Libraries that use the driver API (ggml's VMM pool) need libcuda.so.1 when an
  # executable links them and when the archive check runs --help. The toolkit's stub stands in for the driver here;
  # it is not packaged (package_runtime.py treats libcuda as a system library) and user machines load the real one.
  mkdir -p /usr/local/lib/cuda-driver-stub
  ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/lib/cuda-driver-stub/libcuda.so.1
  printf '%s\n' /usr/local/lib/cuda-driver-stub > /etc/ld.so.conf.d/zz-cuda-driver-stub.conf
  ldconfig
fi
printf 'build host: %s CPUs, %s MiB memory\n' "$(nproc)" "$(free -m | awk '/^Mem:/ {print $2}')"
df -h "$PWD"
if [[ -n "${CCACHE_DIR:-}" ]]; then
  ccache --zero-stats >/dev/null
fi

# Peak memory of this container (anonymous memory, without page cache), sampled every 5 s, to size the build parallelism.
cgroup=/sys/fs/cgroup
peak_file=$(mktemp)
echo 0 >"$peak_file"
if [[ -r "$cgroup/memory.stat" ]]; then
  (
    peak=0
    while sleep 5; do
      anon=$(awk '$1 == "anon" {print $2}' "$cgroup/memory.stat")
      if (( anon > peak )); then peak=$anon; echo "$peak" >"$peak_file"; fi
    done
  ) &
  sampler=$!
fi

status=0
python3 tools/package_release.py "$@" || status=$?

if [[ -n "${sampler:-}" ]]; then kill "$sampler" 2>/dev/null || true; fi
peak_mib=$(( $(cat "$peak_file") / 1048576 ))
cgroup_peak=$(cat "$cgroup/memory.peak" 2>/dev/null || echo 0)
ooms=$(awk '$1 == "oom_kill" {print $2}' "$cgroup/memory.events" 2>/dev/null || echo unknown)
mkdir -p build
printf 'peak anonymous memory %s MiB, cgroup peak with page cache %s MiB, OOM kills %s, %s build jobs\n' \
  "$peak_mib" "$(( cgroup_peak / 1048576 ))" "${ooms:-0}" "${CMAKE_BUILD_PARALLEL_LEVEL:-}" | tee build/release-memory.txt
if [[ -n "${CCACHE_DIR:-}" ]]; then
  ccache --show-stats --verbose || true
fi
exit "$status"
