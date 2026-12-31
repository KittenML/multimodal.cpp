#!/usr/bin/env python3
"""install.sh links a release only if its program starts, --kitten takes the Kitten package, and --only builds one.

Runs offline: curl, uname, getconf, nvidia-smi and gh are stand-ins; for --only also the build tools and the sources.
"""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"
STUBS = {
    "gh": "exit 1",
    "uname": 'case "$1" in -m) echo "${ARCH:-aarch64}" ;; -o) echo GNU/Linux ;; *) echo "${SYSTEM:-Linux}" ;; esac',
    "getconf": 'echo "glibc ${GLIBC:-2.39}"',
    "nvidia-smi": '[ -z "${NO_DRIVER:-}" ] || exit 9; case "$*" in *compute_cap*) echo "${CAPS:-8.6}" ;; *) echo "GPU 0: stand-in" ;; esac',
    "curl": """
for arg; do
    if [ "${previous:-}" = -o ]; then out=$arg; fi
    previous=$arg
done
case "$arg" in
    *'/releases?'*) cat "$RELEASES/releases.json" ;;
    *) cp "$RELEASES/${arg##*/}" "$out" ;;
esac""",
}


# The stand-in build: one runner for each name, in an archive named as package_release.py names it.
BUILD = """#!/bin/bash
echo "$*" >> "$RELEASES/build.log"
echo "${MACOSX_DEPLOYMENT_TARGET:-}" > "$RELEASES/macos-target"
stage=$(mktemp -d)
mkdir -p "$stage/bin" "$stage/libexec/multimodal/$6" "$4"
printf '#!/bin/sh\\necho built\\n' > "$stage/bin/multimodal"
chmod +x "$stage/bin/multimodal"
: > "$stage/libexec/multimodal/$6/multimodal-server"
tar -czf "$4/multimodal-$1-$2-$3-$6.tar.gz" -C "$stage" .
rm -rf "$stage"
"""
BUILD_STUBS = {
    "git": """case " $* " in
    *' init '*) mkdir -p "$3/.git" ;;
    *' checkout '*) mkdir -p "$2/tools" && cp "$RELEASES"/tools/* "$2/tools/" ;;
    *' rev-parse --short=8 '*) echo 1234abcd ;;
    *' rev-parse '*) echo 1234abcd567890abcdef1234567890abcdef1234 ;;
    *' fetch '*) echo "$*" >> "$RELEASES/fetch.log" ;;
esac""",
    "apt-get": 'echo "$*" >> "$RELEASES/apt.log"',
    "sudo": 'exec "$@"',
    "dpkg-query": """case "$*" in *"${MISSING:-none}"*) exit 1 ;; esac
echo 'install ok installed'""",
    "cmake": "echo 'cmake version 3.30.0'",
    "df": "printf 'header\\nx 0 0 %s 0%% /\\n' $((${FREE_GB:-100} * 1048576))",
    "sw_vers": "echo 15.1",
    "xcode-select": '[ -z "${NO_XCODE:-}" ]',
    "sysctl": 'case "$2" in hw.memsize) echo 17179869184 ;; hw.ncpu) echo 8 ;; *) echo 1 ;; esac',
    "brew": """case "$1" in
    list) [ "$3" != rust ] ;;
    install) shift; echo "$*" >> "$RELEASES/brew.log" ;;
    --prefix) echo "$HOME/brew" ;;
esac""",
}


@unittest.skipIf(os.name == "nt", "install.sh is for Unix shells")
class InstallTest(unittest.TestCase):
    def install(self, root, tag, program, package="linux-arm64-cpu", *options, system=None, files={}, runtime=None,
                parts=False, tamper=None, form="gz", run=subprocess.run):
        """Publish a release of one program (and of runtime's files beside it) and run install.sh on it."""
        (root / "stubs").mkdir(exist_ok=True)
        for name, body in STUBS.items():
            stub = root / "stubs" / name
            stub.write_text(f"#!/bin/sh\n{body}\n")
            stub.chmod(0o755)
        releases = root / tag
        releases.mkdir()
        name = f"multimodal-{tag}-{package}"
        archives = {f"{name}.tar.{form}": {"bin/multimodal": f"#!/bin/sh\n{program}\n".encode(), **files}}
        if runtime:
            archives[f"{name}-runtime.tar.{form}"] = runtime
        sums, names = "", []
        for archive, members in archives.items():
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode=f"w:{form}") as tar:
                directory = tarfile.TarInfo("libexec/multimodal")
                directory.type, directory.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(directory)
                for path, data in members.items():
                    member = tarfile.TarInfo(path)
                    member.size, member.mode = len(data), 0o755
                    tar.addfile(member, io.BytesIO(data))
            data = buffer.getvalue()
            sums += f"{hashlib.sha256(data).hexdigest()}  {archive}\n"
            data = tamper(data) if tamper else data
            half = len(data) // 2
            pieces = {f"{archive}.part001": data[:half], f"{archive}.part002": data[half:]} if parts else {archive: data}
            for piece, content in pieces.items():
                (releases / piece).write_bytes(content)
                names.append(piece)
        (releases / "SHA256SUMS").write_text(sums)
        assets = [{"id": number, "name": name, "state": "uploaded"}
                  for number, name in enumerate((*names, "SHA256SUMS"), 1)]
        (releases / "releases.json").write_text(json.dumps(
            [{"tag_name": tag, "draft": False, "published_at": "2026-01-01T00:00:00Z", "assets": assets}]))
        env = {"HOME": str(root), "MULTIMODAL_PREFIX": str(root / "prefix"), "RELEASES": str(releases),
               "PATH": f"{root / 'stubs'}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(root),
               "MULTIMODAL_SYSTEM_ROOT": str(root / "system"), **(system or {})}
        return run(["sh", str(INSTALLER), *options], env=env, capture_output=True, text=True, timeout=60)

    def test_prebuilt_stage_ignores_inherited_source_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", system={"source_label": "inherited"})
            self.assertEqual(result.returncode, 0, result.stderr)
            target = os.readlink(root / "prefix/bin/multimodal")
            self.assertIn("/releases/v1-linux-arm64-cpu.", target)

    def test_a_stalled_download_goes_on_from_the_bytes_that_are_here(self):
        # Every file stops half-way (curl exit 28) on its first try.
        curl = """
for arg; do
    if [ "${previous:-}" = -o ]; then out=$arg; fi
    previous=$arg
done
case "$arg" in *'/releases?'*) cat "$RELEASES/releases.json"; exit ;; esac
from=$RELEASES/${arg##*/}
if [ ! -e "$out" ]; then head -c 20 "$from" >"$out"; exit 28; fi
case " $* " in *' --continue-at - --speed-limit '*) tail -c +21 "$from" >>"$out" ;; *) exit 1 ;; esac"""
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"curl": curl, "sleep": ":"}):
            result = self.install(Path(temporary), "v1", "echo v1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("retrying", result.stderr)

    def test_mac_unpacks_a_verified_file_without_a_fifo(self):
        mac = {"SYSTEM": "Darwin", "ARCH": "arm64"}
        for parts in (False, True):
            with self.subTest(parts=parts), tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"mkfifo": "exit 1"}):
                root = Path(temporary)
                result = self.install(root, "v1", "echo v1", "macos-arm64-metal", system=mac, parts=parts)
                self.assertEqual(result.returncode, 0, result.stderr)
                result = self.install(root, "v2", "echo v2", "macos-arm64-metal", system=mac, parts=parts,
                                      tamper=lambda data: data[:-1])
                self.assertIn("checksum verification failed", result.stderr)
                self.assertEqual(subprocess.check_output([root / "prefix/bin/multimodal"], text=True), "v1\n")

    def test_the_archive_is_unpacked_while_it_downloads(self):
        # The archive stops after its first 600,000 bytes (gzip holds back up to 256 KiB) until the program in them
        # is on disk.
        curl = """
for arg; do
    if [ "${previous:-}" = -o ]; then out=$arg; fi
    previous=$arg
done
case "$arg" in
    *'/releases?'*) cat "$RELEASES/releases.json" ;;
    *.tar.gz)
        head -c 600000 "$RELEASES/${arg##*/}" >"$out"
        for wait in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
            [ -z "$(find "$MULTIMODAL_PREFIX" -name multimodal -type f 2>/dev/null)" ] || break
            sleep 0.1
        done
        [ -z "$(find "$MULTIMODAL_PREFIX" -name multimodal -type f 2>/dev/null)" ] || : >"$RELEASES/overlapped"
        tail -c +600001 "$RELEASES/${arg##*/}" >>"$out" ;;
    *) cp "$RELEASES/${arg##*/}" "$out" ;;
esac"""
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"curl": curl}):
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", files={"filler": os.urandom(2 << 20)})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "v1/overlapped").exists(), "nothing was unpacked before the download ended")

    @unittest.skipUnless(shutil.which("xz"), "needs xz")
    def test_xz_uses_every_core_that_the_memory_holds(self):
        # xz drops threads until they fit --memlimit: 3/4 of what is free, or of a control group's limit. The person's
        # own XZ_DEFAULTS and XZ_OPT still count.
        stubs = {
            "xz": f'echo "${{XZ_DEFAULTS:-}}" >"$RELEASES/xz.options"; exec {shutil.which("xz")} "$@"',
            "sed": 'case "$*" in *" /proc/self/cgroup") echo /a/b ;; *) command -p sed "$@" ;; esac',
            "grep": '[ "${2:-}" != /proc/meminfo ] || { echo "$*" >"$RELEASES/read"; echo "$MEMORY"; exit; }\n'
                    'command -p grep "$@"',
        }
        free = "/proc/meminfo:MemTotal:       16000000 kB\n/proc/meminfo:MemAvailable:    9000000 kB"
        group, older = "\n/sys/fs/cgroup/a/memory.max:", "\n/sys/fs/cgroup/memory/memory.limit_in_bytes:"
        # On macOS, a mock Linux package would send xz through the FIFO that the Mac installer avoids.
        mac = sys.platform == "darwin"
        package = "macos-arm64-metal" if mac else "linux-arm64-cpu"
        system = {"SYSTEM": "Darwin", "ARCH": "arm64"} if mac else {}
        for memory, limit in (
                (free, 6591),
                (free + group + "402653184", 288),
                (free + group + "max", 6591),
                (free + group + "8589934592\n/sys/fs/cgroup/a/b/memory.max:2147483648", 1536),
                (free + older + "402653184", 288),
                (free + older + "9223372036854771712", 6591),
                (free + group + "134217728", 128),
                ("", None)):
            with self.subTest(memory=memory), tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, stubs):
                root = Path(temporary)
                result = self.install(root, "v1", "echo v1", package, form="xz",
                                      system={**system, "MEMORY": memory, "XZ_DEFAULTS": "--memlimit-compress=1GiB"})
                self.assertEqual(result.returncode, 0, result.stderr)
                ours = f"-T0 --memlimit={limit}MiB" if limit else ""  # Unknown memory: xz's own default stays.
                self.assertEqual((root / "v1/xz.options").read_text(), f"{ours} --memlimit-compress=1GiB\n")
                # A limit on the group above this one counts too.
                self.assertIn(" /sys/fs/cgroup/a/b/memory.max /sys/fs/cgroup/a/memory.max",
                              (root / "v1/read").read_text())

    def signalled(self, signals):
        """A run for install(): sends the signals to the installer's process group once it is unpacking."""
        def run(command, env, **_):
            def heed():  # The tests may run where signals are ignored, and sh cannot trap those.
                for each in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                    signal.signal(each, signal.SIG_DFL)
            process = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True, preexec_fn=heed)
            marker = Path(env["RELEASES"]) / "unpacking"
            deadline = time.monotonic() + 20
            while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists(), "nothing was unpacked")
            started = time.monotonic()
            for each in signals:
                os.killpg(process.pid, each)
                time.sleep(0.3)
            process.wait(timeout=30)
            process.took = time.monotonic() - started
            return process
        return run

    def test_a_signal_while_unpacking_leaves_nothing(self):
        # A second Ctrl-C must not cut the cleanup short. The signals reach the unpack too, which the installer ends
        # itself: bash (macOS's sh) can wait for ever for a background job that a signal killed.
        tar = 'case "$*" in *-x*) : >"$RELEASES/unpacking"; sleep 2; : >"$RELEASES/survived" ;; esac; command -p tar "$@"'
        for signals, status in (((signal.SIGINT, signal.SIGINT), 130), ((signal.SIGHUP,), 129),
                                ((signal.SIGTERM,), 143)):
            with self.subTest(signals=signals), tempfile.TemporaryDirectory() as temporary, \
                    patch.dict(STUBS, {"tar": tar}):
                root = Path(temporary)
                result = self.install(root, "v1", "echo v1", run=self.signalled(signals))
                self.assertEqual(result.returncode, status)
                self.assertTrue((root / "v1/survived").exists(), "the signal killed the unpack")
                self.assertEqual(list((root / "prefix").rglob("*v1-*")), [])
                self.assertEqual(list(root.glob("tmp.*")), [])

    def test_ctrl_c_does_not_wait_for_the_rest_of_the_unpack(self):
        # A decompressor that takes 6 s for this archive, all of it already downloaded.
        slow = ("import sys, time\n"
                "while chunk := sys.stdin.buffer.read(65536):\n"
                "    sys.stdout.buffer.write(chunk); sys.stdout.buffer.flush()\n"
                "    open(sys.argv[1], 'w'); time.sleep(0.05)")
        gzip_stub = f'"{sys.executable}" -c "{slow}" "$RELEASES/unpacking" | command -p gzip "$@"'
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"gzip": gzip_stub}):
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", files={"filler": os.urandom(8 << 20)},
                                  run=self.signalled((signal.SIGINT,)))
            self.assertEqual(result.returncode, 130)
            self.assertLess(result.took, 3)
            self.assertEqual(list((root / "prefix").rglob("*v1-*")), [])
            self.assertEqual(list(root.glob("tmp.*")), [])

    def test_a_bad_archive_is_never_run_or_installed(self):
        # A valid archive that is not the one of SHA256SUMS, and one cut short.
        for tamper in (lambda data: gzip.compress(gzip.decompress(data).replace(b"echo v2", b"echo v3")),
                       lambda data: data[:-100]):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.assertEqual(self.install(root, "v1", "echo v1").returncode, 0)
                working = os.readlink(root / "prefix/bin/multimodal")
                result = self.install(root, "v2", f': >"{root}/ran"; echo v2', tamper=tamper)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn("checksum verification failed", result.stderr)
                self.assertFalse((root / "ran").exists())
                self.assertEqual(os.readlink(root / "prefix/bin/multimodal"), working)
                self.assertEqual(len(list((root / "prefix/lib/multimodal/releases").iterdir())), 1)

    def test_a_good_download_that_does_not_unpack_is_not_called_corrupt(self):
        # tar fails, and then the decompressor fails after giving tar all of it.
        for stubs, said in (({"tar": 'echo "tar: No space left on device" >&2; exit 2'}, "No space left on device"),
                            ({"gzip": 'command -p gzip "$@"; echo "gzip: out of memory" >&2; exit 1'},
                             "out of memory")):
            with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, stubs):
                root = Path(temporary)
                result = self.install(root, "v1", "echo v1", files={"filler": os.urandom(1 << 20)})
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(said, result.stderr)
                self.assertIn("error: could not extract", result.stderr)
                self.assertNotIn("checksum", result.stderr)
                self.assertFalse((root / "prefix/bin/multimodal").exists())

    def test_a_server_that_cannot_resume_sends_the_file_again(self):
        # Half a file, then curl's exit 33 for a server without ranges, then the whole file.
        curl = """
for arg; do
    if [ "${previous:-}" = -o ]; then out=$arg; fi
    previous=$arg
done
case "$arg" in *'/releases?'*) cat "$RELEASES/releases.json"; exit ;; esac
from=$RELEASES/${arg##*/}
tries=$(cat "$from.tries" 2>/dev/null || echo 0)
echo $((tries + 1)) >"$from.tries"
case $tries in
    0) head -c 100000 "$from" >"$out"; exit 28 ;;
    1) exit 33 ;;
    *) [ ! -s "$out" ] || exit 1; cat "$from" >"$out" ;;
esac"""
        stubs = {"curl": curl, "sleep": '[ "$1" != 2 ] || set -- 0.5; exec /bin/sleep "$@"'}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, stubs):
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", files={"filler": os.urandom(1 << 20)})
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_download_that_fails_leaves_nothing(self):
        curl = """
for arg; do
    if [ "${previous:-}" = -o ]; then out=$arg; fi
    previous=$arg
done
case "$arg" in
    *'/releases?'*) cat "$RELEASES/releases.json" ;;
    *.tar.gz) head -c 100000 "$RELEASES/${arg##*/}" >"$out"; exit 28 ;;
    *) cp "$RELEASES/${arg##*/}" "$out" ;;
esac"""
        stubs = {"curl": curl, "sleep": '[ "$1" != 2 ] || exit 0; exec /bin/sleep "$@"'}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, stubs):
            root = Path(temporary)
            # run() also waits for anything left running in the background: it holds the output open.
            result = self.install(root, "v1", "echo v1", files={"filler": os.urandom(1 << 20)})
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("error: could not download", result.stderr)
            self.assertNotIn("tar:", result.stderr)
            self.assertEqual(list((root / "prefix").rglob("*multimodal*v1*")), [])
            self.assertEqual(list(root.glob("tmp.*")), [])

    def test_a_release_in_parts_installs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            filler = os.urandom(1 << 20)
            result = self.install(root, "v1", "echo v1", files={"filler": filler}, parts=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            release = Path(os.readlink(root / "prefix/bin/multimodal")).parents[1]
            self.assertEqual((release / "filler").read_bytes(), filler)
            self.assertFalse(release.name.startswith("."))

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_the_cuda_libraries_are_downloaded_and_unpacked_beside_the_program(self):
        runtime = "libexec/multimodal/runtime"
        files = {f"{runtime}/cuda-libraries.txt": b"", f"{runtime}/cuda-runners.txt": b"kokoro\n",
                 "libexec/multimodal/kokoro/multimodal-server":
                     b'#!/bin/sh\n[ -e "${0%/*}/../runtime/libfake" ] || exit 1\necho "usage: multimodal-server "\n'}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.install(root, "v1", '[ "$1" != --check-cuda-runtime ]', "linux-x64-cuda",
                                  system={"ARCH": "x86_64"}, files=files, runtime={f"{runtime}/libfake": b"x"})
            self.assertEqual(result.returncode, 0, result.stderr)
            release = Path(os.readlink(root / "prefix/bin/multimodal")).parents[1]
            self.assertTrue((release / runtime / "libfake").exists())

    def build(self, root, *options, system=None, stubs={}, build=BUILD, script=INSTALLER):
        """Run install.sh --only with stand-ins for the sources, the build tools and the build."""
        releases = root / "build-inputs"
        (releases / "tools").mkdir(parents=True, exist_ok=True)
        (releases / "tools/package_release.sh").write_text(build)
        (releases / "tools/release_linux_deps.sh").write_text(
            '[ "$1" = --list ] && printf "build-essential\\nzlib1g-dev\\n" && exit 0\necho ran >> "$RELEASES/deps.log"\n')
        # The name check, which refuses the name "nope".
        (releases / "tools/package_release.py").write_text(
            'import os, sys\nnames = sys.argv[sys.argv.index("--only") + 1]\n'
            'sys.exit("error: unknown runner or model nope") if "nope" in names else print(names.replace(",", ", "))\n')
        (root / "stubs").mkdir(exist_ok=True)
        for name, body in {**STUBS, **BUILD_STUBS, **stubs}.items():
            stub = root / "stubs" / name
            stub.write_text(f"#!/bin/sh\n{body}\n")
            stub.chmod(0o755)
        # What the script reads of the computer: its GPUs on the PCI bus and at the AMD driver.
        fake = root / "system"
        env = {"HOME": str(root), "MULTIMODAL_PREFIX": str(root / "prefix"), "RELEASES": str(releases),
               "PATH": f"{root / 'stubs'}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(root),
               "MULTIMODAL_SYSTEM_ROOT": str(fake), **(system or {})}
        return subprocess.run(["sh", str(script), *options], env=env, capture_output=True, text=True, timeout=60)

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_only_builds_the_named_engine_and_installs_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(self.install(root, "v1", "echo v1").returncode, 0)
            full = os.readlink(root / "prefix/bin/multimodal")
            (Path(full).parents[1] / "libexec/multimodal/whisper").mkdir()
            (Path(full).parents[1] / "libexec/multimodal/whisper/multimodal-server").touch()

            result = self.build(root, "--only", "kokoro")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("installed", result.stdout)
            self.assertIn("(main-1234abcd, cpu)", result.stdout)
            self.assertIn("this replaces an install that also had: whisper", result.stderr)
            self.assertIn("v1-linux-arm64-cpu.", full)
            installed = os.readlink(root / "prefix/bin/multimodal")
            self.assertIn("/releases/source-1234abcd5678-linux-arm64-cpu.", installed)
            self.assertEqual((root / "build-inputs/build.log").read_text(),
                             "main-1234abcd linux-arm64 cpu build/only-package --only kokoro --quick-archive\n")
            # Nothing of the build is left but the sources, and the downloads' own place is not used.
            self.assertEqual([path.name for path in (root / ".cache/multimodal-build").iterdir()], ["source"])
            self.assertFalse((root / ".cache/multimodal-build/source/build/only-package").exists())

            result = self.build(root, "--only", "kokoro", "feat/x")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("(feat-x-1234abcd, cpu)", result.stdout)
            self.assertIn(" feat/x\n", (root / "build-inputs/fetch.log").read_text())
            self.assertNotIn("this replaces", result.stderr)

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_source_stage_does_not_contain_the_requested_ref(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            revision = "a" * 40
            targets = []
            for ref in (revision, "feature/" + "long-branch-" * 8, "v1.2.3", revision):
                result = self.build(root, "--only", "kokoro", ref)
                self.assertEqual(result.returncode, 0, result.stderr)
                target = os.readlink(root / "prefix/bin/multimodal")
                targets.append(target)
                self.assertIn("/releases/source-1234abcd5678-linux-arm64-cpu.", target)
                self.assertTrue(Path(target).is_file())
            self.assertEqual(len(set(targets)), len(targets))
            self.assertIn(revision + "-1234abcd linux-arm64", (root / "build-inputs/build.log").read_text())
            self.assertIn("v1.2.3 linux-arm64", (root / "build-inputs/build.log").read_text())

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_only_installs_rust_for_vieneu_and_for_nothing_else(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / "rustup.log"
            # The rustup download is a stand-in that only says it ran. The system's Cargo is too old to be used.
            stubs = {"cargo": "echo 'cargo 1.75.0'",
                     "curl": '''while [ "$1" != -o ]; do shift; done; echo "echo rustup >>'$LOG'" >"$2"'''}
            result = self.build(root, "--only", "kokoro", system={"LOG": str(log)}, stubs=stubs)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(log.exists())
            result = self.build(root, "--only", "kokoro,vieneu", system={"LOG": str(log)}, stubs=stubs)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Rust into", result.stderr)
            self.assertEqual(log.read_text(), "rustup\n")

    def test_only_on_a_mac_installs_the_missing_formulae(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mac = {"SYSTEM": "Darwin", "ARCH": "arm64"}
            result = self.build(root, "--only", "kokoro", "v9", system=mac, stubs={"sw_vers": "echo 27.2"})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("(v9, metal)", result.stdout)
            # Built for this Mac's macOS, which its Homebrew libraries were built for.
            self.assertEqual((root / "build-inputs/macos-target").read_text(), "27.0\n")
            self.assertEqual((root / "build-inputs/brew.log").read_text(), "rust\n")

            result = self.build(root, "--only", "kokoro", system={**mac, "NO_XCODE": "1"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("run: xcode-select --install", result.stderr)

    def test_only_stops_before_anything_is_changed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.build(root, "--only", "kokoro", "--kitten")
            self.assertIn("error: use --kitten or --only, not both", result.stderr)
            result = self.build(root, "--only")
            self.assertIn("error: expected engine or model names after --only", result.stderr)
            result = self.build(root, "--only", "kokoro", system={"PREFIX": "/data/data/com.termux/files/usr"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("a phone cannot build", result.stderr)
            if Path("/proc/meminfo").exists():
                result = self.build(root, "--only", "kokoro", system={"FREE_GB": "3"})
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("needs about 11 GB free", result.stderr)
            result = self.build(root, "--only", "nope", system={"SYSTEM": "Darwin", "ARCH": "arm64"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("error: unknown runner or model nope", result.stderr)
            self.assertFalse((root / "build-inputs/brew.log").exists())
            self.assertFalse((root / "prefix").exists())
            self.assertFalse((root / "build-inputs/build.log").exists())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_for_a_gpu_needs_docker_or_a_toolkit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "stubs").mkdir()
            (root / "stubs/docker").write_text("#!/bin/sh\nexit 1\n")  # installed, not usable by this user
            (root / "stubs/docker").chmod(0o755)
            none = {"ARCH": "x86_64", "CUDA_PATH": str(root), "ROCM_PATH": str(root)}
            node = root / "system/sys/class/kfd/kfd/topology/nodes/1"
            node.mkdir(parents=True)
            (node / "properties").write_text("gfx_target_version 110000\n")  # an AMD GPU the ROCm build covers
            for options, wanted in (([], "the CUDA 12.8 toolkit"), (["--backend", "rocm"], "ROCm 7.2")):
                (root / "stubs/nvcc").write_text("#!/bin/sh\necho 'release 11.8'\n")
                (root / "stubs/nvcc").chmod(0o755)
                result = self.build(root, "--only", "kokoro", *options, system=none)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(f"needs Docker or {wanted}", result.stderr)
                # Docker is here already: joining its group is the step, not another install.
                self.assertIn("join the docker group", result.stderr)
                self.assertNotIn("get.docker.com", result.stderr)
                self.assertIn("--backend cpu", result.stderr)
            self.assertFalse((root / "build-inputs/build.log").exists())

            # A toolkit without cuDNN builds the other engines, not Chatterbox Turbo.
            if any(Path(f"/usr/include/{sub}cudnn.h").exists() for sub in ("", "x86_64-linux-gnu/")):
                return
            (root / "stubs/nvcc").write_text("#!/bin/sh\necho 'release 12.8'\n")
            (root / "lib64").mkdir()
            (root / "lib64/libcublas.so.12").touch()
            for names in ("turbo", "kokoro,turbo"):
                result = self.build(root, "--only", names, system=none)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn("the turbo engine also needs cuDNN 9", result.stderr)
            self.assertFalse((root / "build-inputs/build.log").exists())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_for_cuda_unpacks_the_built_libraries_when_the_computer_has_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "lib64").mkdir()
            (root / "lib64/libcublas.so.12").touch()
            # A build that writes a CUDA package and its -runtime archive; the program finds no CUDA libraries of its own.
            build = r"""#!/bin/bash
stage=$(mktemp -d) libraries=$(mktemp -d)
mkdir -p "$stage/bin" "$stage/libexec/multimodal/kokoro" "$stage/libexec/multimodal/runtime" "$4"
printf '#!/bin/sh\n[ "$1" != --check-cuda-runtime ]\n' > "$stage/bin/multimodal"
printf '#!/bin/sh\n[ -e "${0%%/*}/../runtime/libfake" ] || exit 1\necho "usage: multimodal-server "\n' \
    > "$stage/libexec/multimodal/kokoro/multimodal-server"
chmod +x "$stage/bin/multimodal" "$stage/libexec/multimodal/kokoro/multimodal-server"
touch "$stage/libexec/multimodal/runtime/cuda-libraries.txt"
echo kokoro > "$stage/libexec/multimodal/runtime/cuda-runners.txt"
mkdir -p "$libraries/libexec/multimodal/runtime" && touch "$libraries/libexec/multimodal/runtime/libfake"
tar -czf "$4/multimodal-$1-$2-$3-kokoro.tar.gz" -C "$stage" .
tar -czf "$4/multimodal-$1-$2-$3-kokoro-runtime.tar.gz" -C "$libraries" .
"""
            stubs = {"nvcc": "echo 'release 12.8'", "docker": "exit 1"}
            system = {"ARCH": "x86_64", "CUDA_PATH": str(root)}
            result = self.build(root, "--only", "kokoro", system=system, stubs=stubs, build=build)
            self.assertEqual(result.returncode, 0, result.stderr)
            installed = Path(os.readlink(root / "prefix/bin/multimodal")).parents[1]
            self.assertTrue((installed / "libexec/multimodal/runtime/libfake").exists(), result.stderr)

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_only_installs_just_the_missing_packages_and_leaves_the_rest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # A simulated apt: the new package needs a newer libc6 that is installed already.
            apt = {"apt-get": """echo "$*" >> "$RELEASES/apt.log"
[ "$1" != -s ] || echo 'Inst libc6 [2.36] (2.37 stable [arm64])'"""}
            result = self.build(root, "--only", "kokoro", system={"MISSING": "zlib1g-dev"}, stubs=apt)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("apt-get install", result.stderr)
            self.assertIn("which are upgraded: libc6", result.stderr)
            calls = (root / "build-inputs/apt.log").read_text().splitlines()
            self.assertIn("install -y --no-install-recommends --no-upgrade --no-remove zlib1g-dev", calls)
            self.assertFalse((root / "build-inputs/deps.log").exists())  # the build images' script never ran
            # The folder of the install is named for the package, not for the last apt package.
            self.assertIn("/releases/source-1234abcd5678-linux-arm64-cpu.", os.readlink(root / "prefix/bin/multimodal"))

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_only_takes_a_newer_cmake_into_its_folder_when_the_system_has_an_old_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "build-inputs").mkdir()
            program = b"#!/bin/sh\necho 'cmake version 3.31.6'\n"
            with tarfile.open(root / "build-inputs/cmake-3.31.6-linux-aarch64.tar.gz", "w:gz") as tar:
                member = tarfile.TarInfo("cmake-3.31.6-linux-aarch64/bin/cmake")
                member.size, member.mode = len(program), 0o755
                tar.addfile(member, io.BytesIO(program))
            old = {"cmake": "echo 'cmake version 3.25.1'"}
            result = self.build(root, "--only", "kokoro", stubs=old)
            self.assertEqual(result.returncode, 3, result.stderr)  # not the file of the pinned checksum
            self.assertIn("could not install CMake", result.stderr)
            result = self.build(root, "--only", "kokoro", stubs={**old, "sha256sum": "exit 0"})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("CMake 3.31.6 into", result.stderr)

    def test_only_takes_names_as_one_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for options in (["--only", "kokoro,", "whisper"], ["--only", "kokoro", "--only", "--kitten"]):
                result = self.build(root, *options)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("with commas", result.stderr)
            result = self.build(root, "--only", "kokoro", "feat/x;y")
            self.assertIn("invalid release tag", result.stderr)
            if Path("/proc/meminfo").exists():
                result = self.build(root, "--only", "kokoro", "--only", "whisper")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--only kokoro,whisper ", (root / "build-inputs/build.log").read_text())

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_only_leaves_a_folder_it_did_not_make(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            theirs = root / "work/source/notes.txt"
            theirs.parent.mkdir(parents=True)
            theirs.write_text("mine")
            result = self.build(root, "--only", "kokoro", system={"MULTIMODAL_BUILD_DIR": str(root / "work")})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("this installer did not put there", result.stderr)
            self.assertEqual(theirs.read_text(), "mine")
            self.assertFalse((root / "build-inputs/fetch.log").exists())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_stops_for_a_gpu_that_cannot_be_used(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            x86 = {"ARCH": "x86_64"}
            result = self.build(root, "--only", "kokoro", system={**x86, "CAPS": "7.0"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("compute capability 7.5 (Turing); this computer has 70", result.stderr)

            # An NVIDIA GPU on the bus and a driver that does not answer: not a silent CPU build.
            device = root / "system/sys/bus/pci/devices/0000:01:00.0"
            device.mkdir(parents=True)
            (device / "vendor").write_text("0x10de\n")
            (device / "class").write_text("0x030200\n")
            broken = {"nvidia-smi": "echo 'NVIDIA-SMI has failed'; exit 9"}
            result = self.build(root, "--only", "kokoro", system=x86, stubs=broken)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("driver does not answer", result.stderr)
            self.assertFalse((root / "build-inputs/build.log").exists())

            # An AMD accelerator (PCI class 0x12, an MI350X) with no compute driver: the CPU package, with a word about it.
            (device / "vendor").write_text("0x1002\n")
            (device / "class").write_text("0x120000\n")
            result = self.build(root, "--only", "kokoro", system=x86, stubs=broken)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("the AMD GPU here has no compute driver", result.stderr)

            # An integrated AMD GPU the ROCm build does not cover: the CPU package, with a word about it.
            # As in a container given one GPU of several, the node before it cannot be read.
            hidden = root / "system/sys/class/kfd/kfd/topology/nodes/0"
            hidden.mkdir(parents=True)
            (hidden / "properties").symlink_to(root / "nothing")  # cannot be opened, even by root
            node = root / "system/sys/class/kfd/kfd/topology/nodes/1"
            node.mkdir(parents=True)
            (node / "properties").write_text("gfx_target_version 100306\n")
            (root / "system/dev").mkdir()
            (root / "system/dev/kfd").touch()
            result = self.build(root, "--only", "kokoro", "--backend", "rocm", system=x86, stubs=broken)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("does not cover the AMD GPU here (gfx1036)", result.stderr)
            result = self.build(root, "--only", "kokoro", system=x86, stubs=broken)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("does not cover this AMD GPU (gfx1036): building for the CPU", result.stderr)
            self.assertIn("linux-x64 cpu ", (root / "build-inputs/build.log").read_text())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_for_cuda_needs_a_toolkit_of_12_8_or_later(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "lib64").mkdir()
            (root / "lib64/libcublas.so.12").touch()
            system = {"ARCH": "x86_64", "CUDA_PATH": str(root)}
            for version, code in (("12.4", 2), ("12.8", 0), ("12.9", 0)):
                stubs = {"nvcc": f"echo 'Cuda compilation tools, release {version}, V{version}.0'", "docker": "exit 1"}
                result = self.build(root, "--only", "kokoro", system=system, stubs=stubs)
                self.assertEqual(result.returncode, code, (version, result.stderr))

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_takes_a_newer_cuda_toolkit_past_an_old_nvcc_on_path(self):
        for name, system in (("cuda", {"CUDA_PATH": "cuda"}), ("system/usr/local/cuda", {})):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                toolkit = root / name
                (toolkit / "bin").mkdir(parents=True)
                (toolkit / "lib64").mkdir()
                (toolkit / "lib64/libcublas.so.12").touch()
                (toolkit / "bin/nvcc").write_text("#!/bin/sh\necho 'release 12.8'\n")
                (toolkit / "bin/nvcc").chmod(0o755)
                system = {"ARCH": "x86_64", **{key: str(root / value) for key, value in system.items()}}
                stubs = {"nvcc": "echo 'release 12.0'", "docker": "exit 1"}
                result = self.build(root, "--only", "kokoro", system=system, stubs=stubs)
                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_for_rocm_needs_the_toolkit_version_it_asks_for(self):
        for version, code in (("6.4.0-100", 2), ("7.2.4-93", 0)):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                node = root / "system/sys/class/kfd/kfd/topology/nodes/1"
                node.mkdir(parents=True)
                (node / "properties").write_text("gfx_target_version 110000\n")
                toolkit = root / "rocm"
                for folder in ("bin", ".info", *(f"include/{name}" for name in
                                                 ("hipblas", "hipblaslt", "rocblas", "rocrand", "hipcub"))):
                    (toolkit / folder).mkdir(parents=True)
                (toolkit / "bin/hipcc").write_text("#!/bin/sh\n")
                (toolkit / "bin/hipcc").chmod(0o755)
                (toolkit / ".info/version").write_text(version + "\n")
                result = self.build(root, "--only", "kokoro", "--backend", "rocm",
                                    system={"ARCH": "x86_64", "ROCM_PATH": str(toolkit)}, stubs={"docker": "exit 1"})
                self.assertEqual(result.returncode, code, (version, result.stderr))

    @unittest.skipIf(not hasattr(os, "geteuid") or os.geteuid() == 0, "root owns /usr")
    def test_only_refuses_another_users_build_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.build(root, "--only", "kokoro", system={"MULTIMODAL_BUILD_DIR": "/usr"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("/usr belongs to another user", result.stderr)
            self.assertFalse((root / "build-inputs/fetch.log").exists())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_only_counts_dockers_own_disk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "docker-images"
            images.mkdir()
            stubs = {"docker": f'case "$1 $2" in "info -f") echo {images} ;; "image inspect") exit 1 ;; esac',
                     "df": f"""for last; do :; done
case $last in
    {images}) printf 'header\\nd 0 0 %s 0%% /images\\n' $((5 * 1048576)) ;;
    *) printf 'header\\nx 0 0 %s 0%% /\\n' $((500 * 1048576)) ;;
esac"""}
            result = self.build(root, "--only", "kokoro", system={"ARCH": "x86_64"}, stubs=stubs)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(f"needs about 25 GB free in {images}, which has 5 GB", result.stderr)

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "the Linux branch reads the real memory size")
    def test_a_download_cut_short_runs_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = INSTALLER.read_text()
            lines = script.splitlines(keepends=True)
            self.assertEqual(lines[-1], '{ main "$@"; }\n')
            cut = root / "cut.sh"
            # Every ninth line, and every byte of the last one: a bare `main` there would install the release package.
            ends = [len("".join(lines[:count])) for count in range(5, len(lines), 9)]
            ends += range(len(script) - len(lines[-1]), len(script) - 1)
            for end in ends:
                cut.write_text(script[:end])
                self.build(root, "--only", "kokoro", script=cut)
                self.assertFalse((root / "build-inputs/fetch.log").exists(), end)
                self.assertFalse((root / "prefix").exists(), end)

    def test_only_names_the_same_images_and_formulae_as_the_build_page(self):
        script, page = INSTALLER.read_text(), (INSTALLER.parent / "docs/build.md").read_text()
        for name in ("cuda_image", "rocm_image"):
            image = script.split(f"\n{name}=")[1].split("\n")[0]
            self.assertIn(image, page)
        formulae = script.split("\nmac_formulae='")[1].split("'")[0]
        self.assertIn(f"brew install {formulae}\n", page)

    def test_program_must_start_before_it_replaces_the_installed_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            link = root / "prefix/bin/multimodal"
            releases = root / "prefix/lib/multimodal/releases"

            result = self.install(root, "v1", "echo v1")
            self.assertEqual(result.returncode, 0, result.stderr)
            working = os.readlink(link)

            result = self.install(root, "v2", "echo 'GLIBC_2.38 not found' >&2; exit 1")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("GLIBC_2.38 not found", result.stderr)
            self.assertIn("error: multimodal v2 does not start on this system", result.stderr)
            self.assertIn("glibc 2.36 or newer", result.stderr)
            self.assertNotIn("installed", result.stdout)
            self.assertEqual(os.readlink(link), working)
            self.assertEqual([path.name.split("-")[0] for path in releases.iterdir()], ["v1"])

    def test_kitten_option_takes_only_the_kitten_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", "linux-arm64-cpu-kitten", "--kitten")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("v1-linux-arm64-cpu-kitten.", os.readlink(root / "prefix/bin/multimodal"))

            result = self.install(root, "v2", "echo v2", "linux-arm64-cpu-kitten")
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("No release with a linux-arm64-cpu package", result.stderr)
            self.assertNotIn("--kitten", result.stderr)

            result = self.install(root, "v3", "echo v3", "linux-arm64-cpu", "--kitten")
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("No release with a linux-arm64-cpu-kitten package was found; leave out --kitten for the full "
                          "package, or build from source: docs/build.md\n", result.stderr)

    def test_a_kitten_package_and_a_full_one_replace_each_other_aloud(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = "libexec/multimodal/%s/multimodal-server"
            small = {engine % "kitten-asr": b"", engine % "kitten-tts": b""}
            full = {**small, engine % "kokoro": b"", engine % "video-cpu": b""}
            link = root / "prefix/bin/multimodal"

            result = self.install(root, "v1", "echo v1", files=full)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("replaces", result.stderr)
            before = Path(os.readlink(link)).parents[1]

            result = self.install(root, "v2", "echo v2", "linux-arm64-cpu-kitten", "--kitten", files=small)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("this replaces an install that also had: kokoro video\n", result.stderr)
            # The way back leads to the same place.
            self.assertIn(f"main/install.sh | MULTIMODAL_PREFIX='{root}/prefix' sh\n", result.stderr)
            # A Mac has no /proc to look for running programs, so there this Linux package's old folder stays.
            self.assertEqual(before.exists(), not Path("/proc/self/maps").exists())
            self.assertEqual(subprocess.check_output([link], text=True), "v2\n")

            result = self.install(root, "v3", "echo v3", "linux-arm64-cpu-kitten", "--kitten", files=small)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("replaces", result.stderr)

            result = self.install(root, "v4", "echo v4", files=full)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("this replaces the small Kitten package with the full one. To keep the small one, add --kitten.",
                          result.stderr)
            self.assertNotIn("also had", result.stderr)
            self.assertEqual(subprocess.check_output([link], text=True), "v4\n")

            # Nothing is replaced by a download that fails its check, so nothing says so.
            for number, (options, files) in enumerate(((("--kitten",), small), ((), full)), 5):
                result = self.install(root, f"v{number}", "echo no", "linux-arm64-cpu" + "-kitten" * bool(options), *options,
                                      files=files, tamper=lambda data: data[:-1] + bytes([data[-1] ^ 1]))
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertNotIn("replaces", result.stderr)
                if options:  # the full package is tried over a Kitten one
                    result = self.install(root, "v7", "echo v7", "linux-arm64-cpu-kitten", *options, files=files)
                    self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(subprocess.check_output([link], text=True), "v7\n")

    def test_an_update_removes_the_earlier_versions(self):
        engine = "libexec/multimodal/kokoro/multimodal-server"
        mac = sys.platform == "darwin"
        package = "macos-arm64-metal" if mac else "linux-arm64-cpu"
        with tempfile.TemporaryDirectory(prefix="a b ") as temporary:
            root = Path(temporary)
            releases = root / "prefix/lib/multimodal/releases"
            versions = lambda: sorted(path.name.split("-")[0] for path in releases.iterdir())
            kept = [root / ".cache/multimodal/models/a.gguf", root / ".cache/multimodal/voices/b.json",
                    releases.parent / "own.txt", releases / "own/note.txt", releases / "v0-linux-arm64-cpu/note.txt",
                    releases / "v0-linux-arm64-cpu.backup/note.txt"]
            for path in kept:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("mine")
            program = shutil.which("bash")
            if mac:  # Apple Silicon ends a copy of the system's own programs at once
                program = root / "wait"
                source = '#include <stdio.h>\nint main(void) { puts("ready"); fflush(stdout); return getchar() != EOF; }\n'
                subprocess.run(["cc", "-x", "c", "-", "-o", program], input=source, check=True, text=True)
            files = {engine: Path(program).read_bytes()}
            # Termux can start a program through the system's linker. Here it is the one that bash names in its file.
            linker = [] if mac else re.findall(rb"/[\w./+-]*/ld-[\w.-]+", files[engine])[:1]
            update = lambda tag, program: self.install(root, tag, program, package, files=files, system=dict(
                SYSTEM="Darwin", ARCH="arm64") if mac else None)
            # What earlier updates left goes too, a download that broke off included. A link is not the installer's, and
            # a folder that still has entry belongs to an update that is at work.
            for name in ("v0.1.5-linux-x64-cuda.a1B2c3", "source-0123456789ab-linux-arm64-cpu-kitten.a1B2c3",
                         "v0-linux-arm64-cpu.D4e5F6"):
                (releases / name / "libexec").mkdir(parents=True)
            (releases / "v0-linux-arm64-cpu.D4e5F6/entry").symlink_to("bin/multimodal")
            (releases / "v0-linux-arm64-cpu.a1B2c3").symlink_to(releases / "own")
            own = ["own"] + ["v0"] * 4
            for tag, gone in (("v1", "source-0123456789ab-linux-arm64-cpu-kitten, v0.1.5-linux-x64-cuda"),
                              ("v2", f"v1-{package}")):
                result = update(tag, f"echo {tag}")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stderr, rf"note +removed earlier installs: {gone}\n")
                self.assertNotIn("still be running", result.stderr)
            self.assertEqual(versions(), [*own, "v2"])

            # An engine of v2 is at work: v2 stays through the next update, and goes with the one after it.
            old = next(releases.glob("v2-*"))
            with subprocess.Popen([*linker, old / engine, "-c", "echo ready; read -r _"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE) as running:
                self.assertEqual(running.stdout.readline(), b"ready\n")
                for tag in ("v3", "v4"):
                    result = update(tag, f"echo {tag}")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertRegex(result.stderr, rf"note +v2-{package} may still be running, so it stays: \S+ in {old}\. "
                                                    r"The next update tries again\.\n")
                    self.assertEqual(versions(), [*own, "v2", tag])
                self.assertIsNone(running.poll())
                running.stdin.close()
            result = update("v5", "echo v5")
            self.assertRegex(result.stderr, rf"note +removed earlier installs: v2-{package}, v4-{package}\n")
            self.assertEqual(versions(), [*own, "v5"])

            # An update that fails takes nothing away.
            result = update("v6", "exit 1")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(versions(), [*own, "v5"])
            self.assertEqual([path.read_text() for path in kept], ["mine"] * len(kept))

    def test_a_mac_keeps_an_earlier_version_unless_lsof_finds_nothing(self):
        # The last one hangs. There sleep is a stand-in, so the installer's 20 seconds pass at once.
        hangs = f"exec {shutil.which('sleep')} 5"
        cases = {"exit 1": False, "echo 4711": True, "echo 'lsof: no permission' >&2; exit 1": True,
                 "exec /no/such/lsof": True, hangs: True}
        for lsof, stays in cases.items():
            with self.subTest(lsof=lsof), tempfile.TemporaryDirectory() as temporary, \
                    patch.dict(STUBS, {"lsof": lsof, **({"sleep": ":"} if lsof == hangs else {})}):
                root = Path(temporary)
                for tag in ("v1", "v2"):
                    result = self.install(root, tag, f"echo {tag}", "macos-arm64-metal",
                                          system={"SYSTEM": "Darwin", "ARCH": "arm64"})
                    self.assertEqual(result.returncode, 0, result.stderr)
                there = sorted(path.name[:2] for path in (root / "prefix/lib/multimodal/releases").iterdir())
                self.assertEqual(there, ["v1", "v2"] if stays else ["v2"])
                self.assertIn("v1-macos-arm64-metal may still be running" if stays else
                              "removed earlier installs: v1-macos-arm64-metal\n", result.stderr)

    def test_a_late_answer_of_lsof_is_not_read_as_one_about_the_next_version(self):
        # About v1, where nothing runs, it answers after the time-out. The question about v2, which runs, would hear it.
        real = shutil.which("sleep")
        lsof = f"""if mkdir "$RELEASES/first" 2>/dev/null; then
    for _ in $(seq 500); do [ ! -e "$RELEASES/second" ] || break; {real} 0.01; done
    exit 1
fi
: >"$RELEASES/second"; {real} 1; echo 4711"""
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"lsof": lsof, "sleep": ":"}):
            root = Path(temporary)
            for tag in ("v1", "v2", "v3"):
                result = self.install(root, tag, f"echo {tag}", "macos-arm64-metal",
                                      system={"SYSTEM": "Darwin", "ARCH": "arm64"})
                self.assertEqual(result.returncode, 0, result.stderr)
            there = sorted(path.name[:2] for path in (root / "prefix/lib/multimodal/releases").iterdir())
            self.assertEqual(there, ["v1", "v2", "v3"])
            self.assertFalse((root / "v3/second").exists())  # one time-out is enough: 20 seconds in all

    def test_a_new_version_is_marked_until_the_link_leads_to_it(self):
        # Without the mark, another update's clean-up could remove it in between.
        real = shutil.which("mv")
        mv = f"""[ "$1" != -f ] || shift
for to; do :; done
case "$to" in
    */releases/*) [ -L "$1/entry" ] || exit 1 ;;
    */bin/multimodal) [ "$(readlink "$1")" = "${{1%/entry}}/bin/multimodal" ] || exit 1 ;;
esac
exec {real} -f "$@" """
        with tempfile.TemporaryDirectory() as temporary, patch.dict(STUBS, {"mv": mv}):
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1")
            self.assertEqual(result.returncode, 0, result.stderr)
            release = next((root / "prefix/lib/multimodal/releases").iterdir())
            self.assertEqual(sorted(path.name for path in release.iterdir()), ["bin", "libexec"])
            self.assertRegex(release.name, r"^v1-linux-arm64-cpu\.[A-Z0-9]{6}$")

    def test_a_kitten_package_leaves_another_program_alone(self):
        with tempfile.TemporaryDirectory(prefix="it's a ") as temporary:
            root = Path(temporary)
            other = root / "usr/local"
            for path in (other / "bin/multimodal", other / "libexec/multimodal/kokoro/multimodal-server"):
                path.parent.mkdir(parents=True)
                path.touch()
            link = root / ".local/bin/multimodal"
            link.parent.mkdir(parents=True)
            link.symlink_to(other / "bin/multimodal")
            for number, prefix in enumerate((root / ".local", root / "prefix"), 1):
                if number == 2:
                    (prefix / "bin").mkdir(parents=True)
                    (prefix / "bin/multimodal").symlink_to(other / "bin/multimodal")
                result = self.install(root, f"v{number}", "echo ok", "linux-arm64-cpu-kitten", "--kitten",
                                      system={"MULTIMODAL_PREFIX": str(prefix)})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("this replaces an install that also had: kokoro\n", result.stderr)
                self.assertTrue((other / "libexec/multimodal/kokoro/multimodal-server").exists())
                back = re.search(r"get everything back with: curl .* \| (.*)", result.stderr).group(1)
                if number == 1:
                    self.assertEqual(back, "sh")
                else:
                    said = subprocess.check_output(["sh", "-c", back[:-2] + "env"], text=True)
                    self.assertIn(f"MULTIMODAL_PREFIX={prefix}\n", said)

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_kitten_for_an_amd_gpu_stops_before_a_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", "linux-x64-cpu-kitten", "--kitten", "--backend", "rocm",
                                  system={"ARCH": "x86_64"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("error: there is no Kitten package for AMD GPUs\nhint: leave out --kitten or --backend rocm\n",
                          result.stderr)
            self.assertFalse((root / "prefix").exists())

            # Nor is an AMD driver suggested to someone who asked for the Kitten package.
            device = root / "system/sys/bus/pci/devices/0000:01:00.0"
            device.mkdir(parents=True)
            (device / "vendor").write_text("0x1002\n")
            (device / "class").write_text("0x030000\n")
            for tag, options, said in (("v2", ("--kitten",), False), ("v3", (), True)):
                result = self.install(root, tag, "echo ok", "linux-x64-cpu" + "-kitten" * bool(options), *options,
                                      system={"ARCH": "x86_64", "NO_DRIVER": "1"})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual("the AMD GPU here has no working driver" in result.stderr, said, result.stderr)

    def test_old_glibc_is_reported_before_anything_is_downloaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.install(root, "v1", "echo v1", system={"GLIBC": "2.35"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("this system has glibc 2.35; the Linux packages need 2.36 or newer", result.stderr)
            self.assertNotIn("installed", result.stdout)
            self.assertFalse((root / "prefix").exists())

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_gpu_on_glibc_2_36_gets_the_cpu_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = {"ARCH": "x86_64", "GLIBC": "2.36"}
            result = self.install(root, "v1", "echo v1", "linux-x64-cpu", system=old)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("the cuda package needs glibc 2.38 and this system has 2.36", result.stderr)
            self.assertIn("(v1, cpu)", result.stdout)

            result = self.install(root, "v2", "echo v2", "linux-x64-cuda", "--backend", "cuda", system=old)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("error: the cuda package needs glibc 2.38", result.stderr)
            self.assertNotIn("installed", result.stdout)

    @unittest.skipUnless("avx2" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""),
                         "the x86-64 branch reads the real CPU flags")
    def test_gpu_without_a_working_driver_is_named_with_the_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            device = root / "system/sys/bus/pci/devices/0000:01:00.0"
            device.mkdir(parents=True)
            (device / "vendor").write_text("0x10de\n")
            (device / "class").write_text("0x030000\n")
            (root / "system/etc").mkdir()
            (root / "system/etc/os-release").write_text("ID=ubuntu\n")
            broken = {"ARCH": "x86_64", "NO_DRIVER": "1"}
            result = self.install(root, "v1", "echo v1", "linux-x64-cpu", system=broken)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("the NVIDIA GPU here has no working driver. To use it, run: sudo apt-get update && "
                          "sudo ubuntu-drivers install && sudo reboot", result.stderr)

            result = self.install(root, "v2", "echo v2", "linux-x64-cuda", "--backend", "cuda", system=broken)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("error: the NVIDIA GPU here has no working driver", result.stderr)
            self.assertIn("ubuntu-drivers install", result.stderr)
            self.assertNotIn("installed", result.stdout)

            # The driver is loaded and only nvidia-smi fails: nothing is refused and no reboot is advised.
            loaded = root / "system/proc/driver/nvidia/version"
            loaded.parent.mkdir(parents=True)
            loaded.write_text("NVRM\n")
            for tag, package, options in (("v5", "linux-x64-cpu", ()), ("v6", "linux-x64-cuda", ("--backend", "cuda"))):
                result = self.install(root, tag, "echo ok", package, *options, system=broken)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("nvidia-smi fails or does not answer", result.stderr)
                self.assertNotIn("reboot", result.stderr)
                self.assertNotIn("error:", result.stderr)
            loaded.unlink()

            # A working driver, and --backend cpu: nothing to say.
            for tag, system, options in (("v3", {"ARCH": "x86_64"}, ()), ("v4", broken, ("--backend", "cpu"))):
                package = "linux-x64-cpu" if options else "linux-x64-cuda"
                result = self.install(root, tag, "echo ok", package, *options, system=system)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("working driver", result.stderr)


if __name__ == "__main__":
    unittest.main()
