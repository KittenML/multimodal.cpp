"""Check that the documented preflight stops at the first failure."""

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
PINNED = "0bb8f352d5d3731b387a85451a8db0bd928e3687f643c087bc301dc07fcb94da"


class PreflightCommandTest(unittest.TestCase):
    def run_preflight(self, valid, compile_status=0):
        command = README.read_text().split("```sh\n", 1)[1].split("\n```", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            model = work / "model.gguf"
            model.write_bytes(b"small fixture")
            if valid:
                command = command.replace(PINNED, hashlib.sha256(model.read_bytes()).hexdigest())
            for name, script in {
                "g++": f'#!/bin/sh\necho compile >> "$CALLS"\nexit {compile_status}\n',
                "python3": '#!/bin/sh\necho test >> "$CALLS"\n',
            }.items():
                tool = work / name
                tool.write_text(script)
                tool.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", MODEL=str(model),
                       GGML_INCLUDE=str(work), GGML_LIB=str(work), CALLS=str(work / "calls"))
            result = subprocess.run(["sh", "-c", command], env=env, cwd=work,
                                    capture_output=True, text=True, timeout=10)
            calls = (work / "calls").read_text().splitlines() if (work / "calls").exists() else []
            return result, calls

    def test_checksum_mismatch_stops_preflight(self):
        result, calls = self.run_preflight(False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FAILED", result.stdout)
        self.assertEqual(calls, [])

    def test_valid_checksum_runs_preflight(self):
        result, calls = self.run_preflight(True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(calls, ["compile", "test"])

    def test_compile_failure_stops_preflight(self):
        result, calls = self.run_preflight(True, compile_status=7)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(calls, ["compile"])


if __name__ == "__main__":
    unittest.main()
