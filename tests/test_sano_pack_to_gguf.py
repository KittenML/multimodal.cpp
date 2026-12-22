from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/sano_pack_to_gguf.py"


class SanoPackToGgufTest(unittest.TestCase):
    def test_tensor_bytes_and_tables_are_kept(self):
        with TemporaryDirectory() as temporary:
            src, out = Path(temporary), Path(temporary) / "sano.gguf"
            (src / "weights.fp16.bin").write_bytes(b"abcdefghij")
            (src / "index.tsv").write_text("a\t1\t2\t0\t4\nb\t2\t3,1\t4\t6\n")
            (src / "phonemes.tsv").write_text("61\t3\n")
            (src / "config.tsv").write_text("sample_rate\t22050\n")
            subprocess.run([sys.executable, str(TOOL), str(src), str(out)], check=True, capture_output=True)
            blob = out.read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-64:], b"abcd".ljust(32, b"\0") + b"efghij".ljust(32, b"\0"))
            self.assertIn(b"sample_rate\t22050", blob)


if __name__ == "__main__":
    unittest.main()
