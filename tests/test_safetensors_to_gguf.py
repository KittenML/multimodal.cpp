"""CLI tests for the standalone Safetensors-to-GGUF converter."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "safetensors_to_gguf.py"


class TensorNameMapTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.safetensors"
        self.output = self.root / "output.gguf"
        self.mapping = self.root / "names.json"
        self.long_name = "long_tensor_" + "a" * 52
        header = json.dumps({
            self.long_name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "other": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        }).encode("utf-8")
        self.payload = struct.pack("<ff", 1.5, -2.0)
        self.source.write_bytes(struct.pack("<Q", len(header)) + header + self.payload)

    def convert(self, *args):
        return subprocess.run([sys.executable, TOOL, self.output, self.source, *args],
                              capture_output=True, text=True, timeout=5)

    def test_explicit_map_preserves_selected_tensor_bytes(self):
        self.mapping.write_text(json.dumps({self.long_name: "adapter"}), encoding="utf-8")
        result = self.convert("--prefix", self.long_name, "--tensor-name-map", self.mapping)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.output.read_bytes()
        self.assertEqual(struct.unpack_from("<4sIQQ", output), (b"GGUF", 3, 1, 1))
        self.assertIn(struct.pack("<Q", 7) + b"adapter", output)
        self.assertNotIn(self.long_name.encode(), output)
        self.assertEqual(output[-32:-28], self.payload[:4])

    def test_legacy_call_preserves_source_name(self):
        result = self.convert("--prefix", "other")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.output.read_bytes()
        self.assertIn(struct.pack("<Q", 5) + b"other", output)
        self.assertEqual(output[-32:-28], self.payload[4:])

    def test_mapping_preserves_unmapped_name_and_tokenizer(self):
        self.mapping.write_text(json.dumps({self.long_name: "adapter"}), encoding="utf-8")
        tokenizer = self.root / "tokenizer.json"
        tokenizer.write_text('{"model": {}}', encoding="utf-8")
        result = self.convert("--tokenizer", tokenizer, "--tensor-name-map", self.mapping)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.output.read_bytes()
        for value in (b"adapter", b"other", b"tokenizer.huggingface.json", tokenizer.read_bytes()):
            self.assertIn(struct.pack("<Q", len(value)) + value, output)

    def test_repeated_map_key_is_rejected(self):
        self.mapping.write_text('{"other":"one","other":"two"}', encoding="utf-8")
        result = self.convert("--tensor-name-map", self.mapping)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("duplicate JSON key: other", result.stderr)
        self.assertFalse(self.output.exists())

    def test_repeated_source_name_across_shards_is_rejected(self):
        second_shard = self.root / "second.safetensors"
        second_shard.write_bytes(self.source.read_bytes())
        index = self.root / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {
            self.long_name: self.source.name, "other": second_shard.name,
        }}), encoding="utf-8")
        self.source = index
        result = self.convert()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("selected source tensor names must be unique", result.stderr)
        self.assertFalse(self.output.exists())

    def test_truncated_tensor_leaves_existing_output_intact(self):
        self.source.write_bytes(self.source.read_bytes()[:-1])
        self.output.write_bytes(b"previous output")
        result = self.convert("--prefix", "other")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("truncated shard", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertFalse(self.output.with_suffix(".part").exists())

    def test_invalid_maps_leave_existing_output_intact(self):
        self.output.write_bytes(b"previous output")
        for mapping, message in [
            ({self.long_name: "other"}, "must be unique"),
            ({"absent": "adapter"}, "unselected tensor"),
            ({self.long_name: "é" * 32}, "1 to 63 UTF-8 bytes"),
            ({self.long_name: "a\0b"}, "no NUL"),
            ({self.long_name: 17}, "JSON object"),
        ]:
            with self.subTest(mapping=mapping):
                self.mapping.write_text(json.dumps(mapping), encoding="utf-8")
                result = self.convert("--tensor-name-map", self.mapping)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertEqual(self.output.read_bytes(), b"previous output")
                self.assertFalse(self.output.with_suffix(".part").exists())


if __name__ == "__main__":
    unittest.main()
