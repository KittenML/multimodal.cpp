import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/vieneu_to_gguf.py"


class VieneuToGgufTest(unittest.TestCase):
    def test_every_format_keeps_its_tensor_bytes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "in"
            out = Path(temporary) / "out"
            for folder in ("cpu", "cuda", "rocm"):
                (root / folder).mkdir(parents=True)
            entry = struct.pack("<64sII4QQQ", b"a", 1, 1, 1, 0, 0, 0, 192, 4)  # one int32 at offset 192
            (root / "cpu/voices.vcpk").write_bytes((b"VCPKv001" + struct.pack("<Q", 1) + entry).ljust(192, b"\0") + b"VCPK")
            header = json.dumps({"format": "x", "tensors": {"b": {"dtype": "bf16", "shape": [2], "offset": 0, "nbytes": 4}}})
            packed = (b"VNPK" + struct.pack("<IQ", 1, len(header)) + header.encode()).ljust(256, b"\0") + b"VNPK"
            (root / "cuda/vieneu-cuda.bin").write_bytes(packed)
            (root / "cuda/perth.bin").write_bytes(b"VNPT" + struct.pack("<IIiiii", 1, 1, 1, 1, 1, 1) + b"WWWWBBBB")
            header = json.dumps({"__metadata__": {"k": "v"}, "c": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
            (root / "rocm/vieneu-hip.safetensors").write_bytes(struct.pack("<Q", len(header)) + header.encode() + b"HIPS")
            (root / "cpu/manifest.json").write_text(json.dumps({"files": {"voices.vcpk": "old", "model.json": "same"}}))
            subprocess.run([sys.executable, str(TOOL), str(root), str(out)], check=True, capture_output=True)
            for name, tail in (("cpu/voices", b"VCPK"), ("cuda/vieneu-cuda", b"VNPK"), ("rocm/vieneu-hip", b"HIPS")):
                blob = (out / f"{name}.gguf").read_bytes()
                self.assertEqual(blob[:4], b"GGUF")
                self.assertEqual(blob[-64:], tail.ljust(64, b"\0"))
            self.assertEqual((out / "cuda/perth.gguf").read_bytes()[-128:], b"WWWW".ljust(64, b"\0") + b"BBBB".ljust(64, b"\0"))
            files = json.loads((out / "cpu/manifest.json").read_text())["files"]
            digest = hashlib.sha256((out / "cpu/voices.gguf").read_bytes()).hexdigest()
            self.assertEqual(files, {"voices.gguf": digest, "model.json": "same"})


if __name__ == "__main__":
    unittest.main()
