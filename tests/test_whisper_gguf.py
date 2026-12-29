"""Exercise the Whisper converter without a checkpoint."""
import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

if not all(importlib.util.find_spec(name) for name in ("gguf", "numpy")):
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("requires gguf and numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/whisper/ggml/tools"))
import whisper_gguf as tool  # noqa: E402


def fixture(wide):
    header = struct.pack("<I11i", tool.MAGIC, *range(10), 0 if wide else 1)
    mel = struct.pack("<2i2f", 1, 2, 1.0, -1.0)
    vocab = struct.pack("<iI", 1, 3) + b"cat"
    weights = struct.pack("<5i", 2, 1, 0 if wide else 1, 2, 2) + b"w"
    weights += struct.pack("<4f" if wide else "<4e", 1.5, -2, 0, 4)
    block = struct.pack("<5i", 2, 1, 8, 32, 1) + b"q" + bytes(range(34))
    return header + mel + vocab + weights + block


class WhisperPack(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, pack = Path(tmp) / "legacy.bin", Path(tmp) / "model.gguf"
            source.write_bytes(fixture(False))
            tool.convert(source, pack)
            for wide in (False, True):
                expected = fixture(wide)
                source.write_bytes(expected)
                mode = "verify-f32" if wide else "verify"
                self.assertEqual(tool.legacy_stream(pack, wide), expected)
                self.assertEqual(tool.file_sha256(source), hashlib.sha256(expected).hexdigest())
                self.assertEqual(tool.main([mode, pack, source]), 0)
                source.write_bytes(expected[:-1])
                self.assertEqual(tool.main([mode, pack, source]), 1)


if __name__ == "__main__":
    unittest.main()
