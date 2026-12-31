"""A vieneu runner built for packaging stops at configure time and names what is missing; other builds still configure."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REPO = Path(__file__).resolve().parents[1]
STUB = """cmake_minimum_required(VERSION 3.20)
project(vieneu_stub NONE)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
if(WINDOWS_BRANCH)
  set(MSVC TRUE)
endif()
set(CMAKE_CURRENT_SOURCE_DIR "{source}")
add_library(mm_model_vieneu INTERFACE)
include("{source}/cpu/backend.cmake")
"""


def path_without_cargo():
    # Remove every PATH folder that holds cargo, so find_program cannot see it; the compilers stay on PATH.
    folders = [folder for folder in os.environ.get("PATH", "").split(os.pathsep)
               if folder and not (Path(folder) / "cargo").exists()]
    return os.pathsep.join(folders)


def configure(extra):
    with TemporaryDirectory(prefix="vieneu-cmake-") as workspace:
        root = Path(workspace)
        (root / "src").mkdir()
        (root / "src" / "CMakeLists.txt").write_text(STUB.format(source=(REPO / "models" / "vieneu").as_posix()))
        env = dict(os.environ, PATH=path_without_cargo(), HOME=str(root / "home"))
        (root / "home").mkdir()
        return subprocess.run([shutil.which("cmake"), "-S", str(root / "src"), "-B", str(root / "build"), *extra],
                              env=env, text=True, capture_output=True, timeout=300, check=False)


@unittest.skipUnless(sys.platform.startswith("linux") and os.uname().machine == "x86_64" and shutil.which("cmake"),
                     "needs Linux x86-64 and cmake")
class VieneuRustBuild(unittest.TestCase):
    def test_packaging_without_cargo_stops_and_names_rust(self):
        for runner in ("vieneu", "vieneu-cpu"):
            result = configure([f"-DMM_INSTALL_RUNNER={runner}", "-DMM_CARGO=MM_CARGO-NOTFOUND"])
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("Rust with Cargo on your path", result.stderr)

    def test_windows_without_git_bash_names_it_and_not_rust(self):
        # Cargo and libsoxr are given, so only the Windows tools can be missing; this host has no Git for Windows.
        result = configure(["-DWINDOWS_BRANCH=ON", "-DMM_INSTALL_RUNNER=vieneu", "-DMM_CARGO=cargo",
                            "-DMM_SOXR_LIB=soxr", "-DMM_SOXR_INC=include"])
        self.assertNotEqual(result.returncode, 0, result.stdout)
        message = " ".join(result.stderr.split())
        self.assertIn("needs the bash of Git for Windows", message)
        self.assertNotIn("Cargo", message)
        self.assertNotIn("libsoxr", message)

    def test_other_builds_without_cargo_still_configure(self):
        result = configure([])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("vcn-x86 disabled", result.stdout)


if __name__ == "__main__":
    unittest.main()
