#!/usr/bin/env python3
"""install.sh links a release only if its program starts, and --kitten takes the Kitten package.

Runs offline: curl, uname, getconf, nvidia-smi and gh are stand-ins.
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
    "uname": 'case "$1" in -m) echo "${ARCH:-aarch64}" ;; -o) echo GNU/Linux ;; *) echo Linux ;; esac',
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
