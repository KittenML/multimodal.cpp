"""Integration checks using the pinned local GigaAM snapshot.

Run with GIGAAM_ASSETS=/path/to/snapshot python3 -m unittest tests.test_gigaam_conversion.
"""

from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CONVERTER = Path(__file__).resolve().parents[1] / "models/gigaam/tools/convert.py"
GOLDEN = "b48a59d44ed5ce5eaf4a22568f29b91f5fe1864547d5b981035fec02619e5989"


class GigaamConversion(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GIGAAM_ASSETS"), "set GIGAAM_ASSETS to the pinned snapshot")
    def test_pinned_conversion_and_rejected_replacement(self):
        assets = Path(os.environ["GIGAAM_ASSETS"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            output = work / "model.gguf"
            command = [sys.executable, str(CONVERTER)]
            subprocess.run([*command, str(assets), str(output)], check=True)
            with output.open("rb") as stream:
                self.assertEqual(file_digest(stream, "sha256").hexdigest(), GOLDEN)
            malformed = work / "malformed"
            malformed.mkdir()
            for filename in ("config.json", "tokenizer.model"):
                (malformed / filename).write_bytes((assets / filename).read_bytes())
            (malformed / "pytorch_model.bin").write_bytes(b"GGUF")
            result = subprocess.run(
                [*command, str(malformed), str(output)], capture_output=True, text=True, timeout=10
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("pytorch_model.bin: SHA-256 mismatch", result.stderr)
            with output.open("rb") as stream:
                self.assertEqual(file_digest(stream, "sha256").hexdigest(), GOLDEN)
            self.assertEqual(list(work.glob(".gigaam-*")), [])
