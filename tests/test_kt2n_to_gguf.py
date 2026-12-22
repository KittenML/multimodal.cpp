import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/kt2n_to_gguf.py"


def kt2n(path):
    raw = [b"\x01" * 16, b"\x02" * 5]
    data = raw[0].ljust(4096, b"\0") + raw[1].ljust(4096, b"\0")
    digest = [hashlib.sha256(x).hexdigest() for x in raw]
    meta = json.dumps({"tensors": [
        {"name": "a", "data": {"dtype": "f32", "shape": [2, 2], "off": 0, "len": 16, "sha256": digest[0]}},
        {"name": "b", "data": {"dtype": "i8", "shape": [5], "off": 4096, "len": 5, "sha256": digest[1]}}]}).encode()
    head = struct.pack("<8sIIQQQQQQ", b"KT2NENG1", 1, 0, 64, len(meta), 4096, len(data), 4096 + len(data), 0)
    path.write_bytes((head + meta).ljust(4096, b"\0") + data)
    return data


class Kt2nToGgufTest(unittest.TestCase):
    def test_data_area_is_kept_byte_for_byte(self):
        with TemporaryDirectory() as temporary:
            bundle, out = Path(temporary) / "bundle", Path(temporary) / "out"
            bundle.mkdir()
            data = kt2n(bundle / "m.kt2n")
            (bundle / "config.json").write_text(json.dumps({"model": {"file": "m.kt2n", "size": 0, "sha256": ""}}))
            subprocess.run([sys.executable, str(TOOL), str(bundle), str(out)], check=True, capture_output=True)
            blob = (out / "m.gguf").read_bytes()
            entry = json.loads((out / "config.json").read_text())["model"]
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-len(data):], data)
            self.assertEqual((len(blob) - len(data)) % 4096, 0)
            self.assertEqual(entry, {"file": "m.gguf", "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})


if __name__ == "__main__":
    unittest.main()
