import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/kitten08_to_gguf.py"


class Kitten08ToGgufTest(unittest.TestCase):
    def test_tensor_bytes_and_voices_are_kept(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = root / "pack"
            (pack / "voices").mkdir(parents=True)
            (pack / "kitten.json").write_text(json.dumps({"voices": [{"name": "Bruno"}]}))
            (pack / "vocab.json").write_text('{"$": 0}')
            (pack / "voices/0.f32").write_bytes(b"\x07" * 2048)
            (root / "arch.json").write_text('{"nodes": []}')
            # W1X1: header, one 80-byte index entry, then u8 dtype, u8 ordering, u16 ndim, i32 shape, int8 data
            tensor = struct.pack("<BBHii", 0, 0, 2, 3, 1) + b"\x01\x02\x03"
            index = b"w".ljust(64, b"\0") + struct.pack("<QII", 92, len(tensor), 0)
            (root / "w.bin").write_bytes(b"W1X1" + struct.pack("<II", 1, 1) + index + tensor)
            out = root / "m.gguf"
            subprocess.run([sys.executable, str(TOOL), str(root / "arch.json"), str(root / "w.bin"), str(pack), str(out),
                            "--model", "kitten-tts-mini-0.8", "--precision", "int8"], check=True, capture_output=True)
            blob = out.read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-2080:], b"\x01\x02\x03".ljust(32, b"\0") + b"\x07" * 2048)
            self.assertIn(b'"runtime": "kitten_native"', blob)
            self.assertIn(b'"model": "kitten-tts-mini-0.8"', blob)


if __name__ == "__main__":
    unittest.main()
