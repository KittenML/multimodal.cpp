"""Whisper's token embedding must agree with the precision in its header."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import gguf_retype as gguf
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    gguf = None


def string(s):
    return struct.pack("<Q", len(s)) + s


@unittest.skipUnless(gguf, "needs numpy")
class Retype(unittest.TestCase):
    def test_token_embedding(self):
        with tempfile.TemporaryDirectory() as d, patch("os.cpu_count", return_value=1):
            source, output = Path(d) / "source.gguf", Path(d) / "out.gguf"
            for arch, expected in ((b"other", gguf.F16), (b"whisper", gguf.Q8_0)):
                header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
                header += string(b"general.architecture") + struct.pack("<I", 8) + string(arch)
                header += string(arch + b".ftype") + struct.pack("<Ii", 5, 1)
                header += string(b"decoder.token_embedding.weight") + struct.pack("<IQQIQ", 2, 256, 16, gguf.F16, 0)
                source.write_bytes(header + bytes(-len(header) % 32) + struct.pack("<e", 0.5) * 4096)
                for include in (None, "other_weight"):
                    gguf.retype(source, output, "q8_0", include=include)
                    result = gguf.Gguf(output)
                    self.assertEqual(result.tensors[0][2], expected, (arch, include))
                    if arch == b"whisper":
                        offset = result.int_keys["whisper.ftype"]
                        self.assertEqual(struct.unpack_from("<i", result.buf, offset)[0], 7)
                        self.assertEqual(output.stat().st_size - result.base, 4096 // 32 * 34)
                    del result  # release the memory map before overwriting the fixture on Windows


if __name__ == "__main__":
    unittest.main()
