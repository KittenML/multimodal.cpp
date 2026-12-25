#!/usr/bin/env python3
"""install.sh links a release only if its program starts, --kitten takes the Kitten package, and --only builds one.

Runs offline: curl, uname, getconf, nvidia-smi and gh are stand-ins; for --only also the build tools and the sources.
"""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"
STUBS = {
    "gh": "exit 1",
    "uname": 'case "$1" in -m) echo "${ARCH:-aarch64}" ;; -o) echo GNU/Linux ;; *) echo "${SYSTEM:-Linux}" ;; esac',
    "getconf": 'echo "glibc ${GLIBC:-2.39}"',
    "nvidia-smi": 'echo "GPU 0: stand-in"',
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
    *' rev-parse '*) echo 1234abcd ;;
    *' fetch '*) echo "$*" >> "$RELEASES/fetch.log" ;;
esac""",
    "apt-get": "exit 0",
    "dpkg-query": "echo 'install ok installed'",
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
    def install(self, root, tag, program, package="linux-arm64-cpu", *options, system=None):
        (root / "stubs").mkdir(exist_ok=True)
        for name, body in STUBS.items():
            stub = root / "stubs" / name
            stub.write_text(f"#!/bin/sh\n{body}\n")
            stub.chmod(0o755)
        releases = root / tag
        releases.mkdir()
        archive = releases / f"multimodal-{tag}-{package}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            directory = tarfile.TarInfo("libexec/multimodal")
            directory.type, directory.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(directory)
            script = tarfile.TarInfo("bin/multimodal")
            data = f"#!/bin/sh\n{program}\n".encode()
            script.size, script.mode = len(data), 0o755
            tar.addfile(script, io.BytesIO(data))
        (releases / "SHA256SUMS").write_text(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")
        assets = [{"id": number, "name": name, "state": "uploaded"}
                  for number, name in enumerate((archive.name, "SHA256SUMS"), 1)]
        (releases / "releases.json").write_text(json.dumps(
            [{"tag_name": tag, "draft": False, "published_at": "2026-01-01T00:00:00Z", "assets": assets}]))
        env = {"HOME": str(root), "MULTIMODAL_PREFIX": str(root / "prefix"), "RELEASES": str(releases),
               "PATH": f"{root / 'stubs'}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(root), **(system or {})}
        return subprocess.run(["sh", str(INSTALLER), *options], env=env, capture_output=True, text=True, timeout=60)

    def build(self, root, *options, system=None, stubs={}, build=BUILD):
        """Run install.sh --only with stand-ins for the sources, the build tools and the build."""
        releases = root / "build-inputs"
        (releases / "tools").mkdir(parents=True, exist_ok=True)
        (releases / "tools/package_release.sh").write_text(build)
        (releases / "tools/release_linux_deps.sh").write_text('[ "$1" = --list ] && exit 0\n')
        # The name check, which refuses the name "nope".
        (releases / "tools/package_release.py").write_text(
            'import sys\nnames = sys.argv[sys.argv.index("--only") + 1]\n'
            'sys.exit("error: unknown runner or model nope") if "nope" in names else print(names.replace(",", ", "))\n')
        (root / "stubs").mkdir(exist_ok=True)
        for name, body in {**STUBS, **BUILD_STUBS, **stubs}.items():
            stub = root / "stubs" / name
            stub.write_text(f"#!/bin/sh\n{body}\n")
            stub.chmod(0o755)
        env = {"HOME": str(root), "MULTIMODAL_PREFIX": str(root / "prefix"), "RELEASES": str(releases),
               "PATH": f"{root / 'stubs'}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(root), **(system or {})}
        return subprocess.run(["sh", str(INSTALLER), *options], env=env, capture_output=True, text=True, timeout=60)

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
            self.assertIn("/releases/main-1234abcd-linux-arm64-cpu.", installed)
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
            result = self.build(root, "--only", "kokoro", "v9", system=mac)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("(v9, metal)", result.stdout)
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
                self.assertIn("needs about 10 GB free", result.stderr)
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
            for options, wanted in (([], "the CUDA 12.8 toolkit"), (["--backend", "rocm"], "ROCm 7.2")):
                (root / "stubs/nvcc").write_text("#!/bin/sh\necho 'release 11.8'\n")
                (root / "stubs/nvcc").chmod(0o755)
                result = self.build(root, "--only", "kokoro", *options, system=none)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(f"needs Docker or {wanted}", result.stderr)
                self.assertIn("get.docker.com", result.stderr)
                self.assertIn("--backend cpu", result.stderr)
            self.assertFalse((root / "build-inputs/build.log").exists())

            # A toolkit without cuDNN builds the other engines, not Chatterbox Turbo.
            if any(Path(f"/usr/include/{sub}cudnn.h").exists() for sub in ("", "x86_64-linux-gnu/")):
                return
            (root / "stubs/nvcc").write_text("#!/bin/sh\necho 'release 12.8'\n")
            (root / "stubs/nvidia-smi").write_text("#!/bin/sh\necho 8.6\n")
            (root / "stubs/nvidia-smi").chmod(0o755)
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
            stubs = {"nvcc": "echo 'release 12.8'", "nvidia-smi": 'echo "GPU 0: stand-in"', "docker": "exit 1"}
            system = {"ARCH": "x86_64", "CUDA_PATH": str(root)}
            result = self.build(root, "--only", "kokoro", system=system, stubs=stubs, build=build)
            self.assertEqual(result.returncode, 0, result.stderr)
            installed = Path(os.readlink(root / "prefix/bin/multimodal")).parents[1]
            self.assertTrue((installed / "libexec/multimodal/runtime/libfake").exists(), result.stderr)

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


if __name__ == "__main__":
    unittest.main()
