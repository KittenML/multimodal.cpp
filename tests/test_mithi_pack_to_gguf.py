from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

TOOL = Path(__file__).resolve().parents[1] / "tools/mithi_pack_to_gguf.py"


class MithiPackToGgufTest(unittest.TestCase):
    def test_weights_go_into_the_gguf_and_the_rest_into_the_zip(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = root / "pack"
            (pack / "frontend").mkdir(parents=True)
            (pack / "frontend/vocab.json").write_text("{}")
            # MSW1: one bf16 tensor of shape [2]
            (pack / "mithi_small.msw").write_bytes(
                b"MSW1" + struct.pack("<IH", 1, 1) + b"a" + struct.pack("<BBi", 1, 1, 2) + b"\x01\x02\x03\x04")
            # W1X1: header, one 80-byte index entry, then u8 dtype, u8 ordering, u16 ndim, i32 shape, f32 data
            tensor = struct.pack("<BBHi", 1, 0, 1, 1) + b"\x05\x06\x07\x08"
            index = b"b".ljust(64, b"\0") + struct.pack("<QII", 92, len(tensor), 0)
            (pack / "mithi_decoder_fp32.bin").write_bytes(b"W1X1" + struct.pack("<II", 1, 1) + index + tensor)
            subprocess.run([sys.executable, str(TOOL), str(pack), str(root / "out")], check=True, capture_output=True)
            blob = (root / "out/mithi-v1-flash-cpu.gguf").read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-128:], b"\x01\x02\x03\x04".ljust(64, b"\0") + b"\x05\x06\x07\x08".ljust(64, b"\0"))
            self.assertIn(b"small/a", blob)
            self.assertIn(b"decoder/b", blob)
            with ZipFile(root / "out/mithi-v1-flash-cpu-data.zip") as data:
                self.assertEqual(data.namelist(), ["frontend/vocab.json"])


if __name__ == "__main__":
    unittest.main()
