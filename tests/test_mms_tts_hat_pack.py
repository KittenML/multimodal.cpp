"""Regression checks for the local MMS converter and its shared GGUF writer."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import convert_mms_tts_hat_gguf as mms
from safetensors_to_gguf import write_gguf


class MmsTtsHatPackTest(unittest.TestCase):
    def test_conversion_instructions_are_in_model_builds(self):
        root = TOOLS.parent
        page = root / "docs/models/mms-tts-hat.md"
        if page.exists():
            self.assertNotIn("tools/convert_mms_tts_hat_gguf.py", page.read_text(encoding="utf-8"))
        builds = (root / "docs/build.md").read_text(encoding="utf-8")
        self.assertIn("python3 tools/convert_mms_tts_hat_gguf.py mms-tts-hat mms-tts-hat-f32.gguf",
                      builds.split("## Model builds", 1)[1])

    @unittest.skipUnless(os.name == "posix", "requires POSIX umask and filename permissions")
    def test_cli_permissions_long_name_and_concurrent_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "weights.safetensors"
            payload = struct.pack("<f", 1.5)
            header = json.dumps({"weights": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            source.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            tokenizer = root / "tokenizer.json"
            tokenizer.write_text('{"writer_test": true}', encoding="utf-8")
            output = root / ("a" * 245 + ".gguf")
            command = [sys.executable, TOOLS / "safetensors_to_gguf.py",
                       output, source, "--tokenizer", tokenizer]
            expected = None
            for mask, mode in ((0o022, 0o644), (0o027, 0o640), (0o077, 0o600)):
                with self.subTest(umask=oct(mask)):
                    subprocess.run(command, umask=mask, check=True, capture_output=True, timeout=15)
                    self.assertEqual(output.stat().st_mode & 0o777, mode)
                    data = output.read_bytes()
                    self.assertIn(b"tokenizer.huggingface.json", data)
                    self.assertIn(b'{"writer_test": true}', data)
                    if expected is None:
                        expected = data
                    self.assertEqual(data, expected)

            with subprocess.Popen(command, umask=0o022, stdout=subprocess.DEVNULL) as first:
                subprocess.run(command, umask=0o022, check=True, capture_output=True, timeout=15)
                self.assertEqual(first.wait(timeout=15), 0)
            self.assertEqual(output.read_bytes(), expected)
            self.assertEqual(output.stat().st_mode & 0o777, 0o644)
            self.assertEqual(set(root.iterdir()), {source, tokenizer, output})

    def test_hash_mismatch_does_not_replace_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"modified checkpoint")
            output = root / "mms-tts-hat-f32.gguf"
            output.write_bytes(b"previous output")
            with self.assertRaisesRegex(ValueError, "model.safetensors: SHA-256 mismatch"):
                mms.convert(root, output)
            self.assertEqual(output.read_bytes(), b"previous output")

    def test_truncated_tensor_preserves_output_and_neighbor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "weights.safetensors"
            source.write_bytes(b"short")
            output = root / "weights.gguf"
            output.write_bytes(b"previous output")
            neighbor = output.with_suffix(".part")
            neighbor.write_bytes(b"another writer")
            spec = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
            with self.assertRaisesRegex(SystemExit, "truncated shard"):
                write_gguf(output, [("weights", spec, source, 0)], [])
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertEqual(neighbor.read_bytes(), b"another writer")
            self.assertEqual(set(root.iterdir()), {source, output, neighbor})

    def test_rejects_unexpected_checkpoint_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.safetensors"
            payload = struct.pack("<f", 1.5)
            name = "duration_predictor.convs_pointwise.0.weight"
            header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            source.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            output = root / "mms-tts-hat-f32.gguf"
            with patch.object(mms, "INPUTS", {source.name: mms.sha256(source)}):
                with self.assertRaisesRegex(ValueError, "unexpected MMS tensor count or payload size"):
                    mms.convert(root, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
