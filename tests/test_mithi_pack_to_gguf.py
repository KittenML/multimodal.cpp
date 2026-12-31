"""tools/mithi_pack_to_gguf.py: the weights keep their bytes, the archive its files, and the CUDA fold is exact."""

import io
from pathlib import Path
import struct
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mithi_pack_to_gguf as tool

try:
    import numpy as np
except ImportError:
    np = None


class MithiPackToGgufTest(unittest.TestCase):
    def test_weights_go_into_the_gguf(self):
        with TemporaryDirectory() as temporary:
            pack = Path(temporary)
            # MSW1: one bf16 tensor of shape [2]
            (pack / "mithi_small.msw").write_bytes(
                b"MSW1" + struct.pack("<IH", 1, 1) + b"a" + struct.pack("<BBi", 1, 1, 2) + b"\x01\x02\x03\x04")
            # W1X1: header, one 80-byte index entry, then u8 dtype, u8 ordering, u16 ndim, i32 shape, f32 data
            tensor = struct.pack("<BBHi", 1, 0, 1, 1) + b"\x05\x06\x07\x08"
            index = b"b".ljust(64, b"\0") + struct.pack("<QII", 92, len(tensor), 0)
            (pack / "mithi_decoder_fp32.bin").write_bytes(b"W1X1" + struct.pack("<II", 1, 1) + index + tensor)
            tool.write_gguf(pack / "out.gguf", tool.tensors(pack))
            blob = (pack / "out.gguf").read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-128:], b"\x01\x02\x03\x04".ljust(64, b"\0") + b"\x05\x06\x07\x08".ljust(64, b"\0"))
            self.assertIn(b"small/a", blob)
            self.assertIn(b"decoder/b", blob)

    def test_the_archive_is_a_plain_ustar_with_fixed_bytes(self):
        files = {"manifest.json": b"{}", "fe_assets/vocab.json": b"[1]", "empty": b""}
        blob = tool.archive(files)
        self.assertEqual(blob, tool.archive(dict(reversed(files.items()))))
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            self.assertEqual({m.name: tar.extractfile(m).read() for m in tar}, files)
            self.assertTrue(all(m.isreg() and m.mtime == 0 and not m.pax_headers for m in tar.getmembers()))

    @unittest.skipIf(np is None, "needs NumPy")
    def test_one_factor_a_channel_turns_the_cpu_fold_into_the_cuda_fold(self):
        bits = np.random.default_rng(3).normal(size=(5, 4, 3)).astype(np.float32).view(np.uint32)
        v = (bits & 0xffff0000).view(np.float32)
        cpu, cuda = ((v * scale[:, None, None]).astype(np.float32)
                     for scale in np.random.default_rng(4).uniform(.5, 2, (1, 5)) * (1 + np.array([[0], [3e-8]])))
        self.assertFalse(np.array_equal(cpu, cuda))
        self.assertEqual(tool.fold_factors(cuda, cpu, v).shape, (5,))  # it stops where the result is not exact
        with self.assertRaises(SystemExit):
            tool.fold_factors(cuda, cpu * 1.01, v)


if __name__ == "__main__":
    unittest.main()
