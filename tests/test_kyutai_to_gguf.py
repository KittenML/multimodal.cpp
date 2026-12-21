import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/safetensors_to_gguf.py"


class SafetensorsToGgufTest(unittest.TestCase):
    def test_names_bytes_and_metadata_are_kept(self):
        with TemporaryDirectory() as temporary:
            src, out = Path(temporary) / "a.safetensors", Path(temporary) / "a.gguf"
            header = json.dumps({"__metadata__": {"voice": "x"},
                                 "a": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]},
                                 "b": {"dtype": "I64", "shape": [], "data_offsets": [6, 14]}}).encode()
            src.write_bytes(struct.pack("<Q", len(header)) + header + b"abcdef" + b"12345678")
            subprocess.run([sys.executable, str(TOOL), str(src), str(out)], check=True, capture_output=True)
            blob = out.read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-128:], b"abcdef".ljust(64, b"\0") + b"12345678".ljust(64, b"\0"))
            self.assertIn(b"voice", blob)


if __name__ == "__main__":
    unittest.main()
