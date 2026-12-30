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


def fixture(wide, dims=range(10), quantized=True):
    header = struct.pack("<I11i", tool.MAGIC, *dims, 0 if wide else 1)
    mel = struct.pack("<2i2f", 1, 2, 1.0, -1.0)
    vocab = struct.pack("<iI", 1, 3) + b"cat"
    weights = struct.pack("<5i", 2, 1, 0 if wide else 1, 2, 2) + b"w"
    weights += struct.pack("<4f" if wide else "<4e", 1.5, -2, 0, 4)
    block = struct.pack("<5i", 2, 1, 8, 32, 1) + b"q" + bytes(range(34))
    return header + mel + vocab + weights + (block if quantized else b"")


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

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_local_checkpoint(self):
        import gguf
        import json
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dims = dict(zip(tool.HPARAMS, (51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128)))
            name = b"encoder.conv1.bias"
            bias = struct.pack("<5i", 2, len(name), 0, 1, 2) + name + struct.pack("<2f", 0, 0)
            (root / "legacy.bin").write_bytes(fixture(False, dims.values(), quantized=False) + bias)
            (root / "meta.json").write_text('{"checkpoint_sha256": "original"}')
            (root / "vocab.bin").write_bytes(b"vocab")
            template, source, out = root / "base.gguf", root / "custom.pt", root / "out.gguf"
            tool.convert(root / "legacy.bin", template, root)
            state = {name.decode(): torch.tensor([2.0, -1.5])}
            for bad in ({}, {"w": torch.ones(4)}, {"w": torch.ones(2, 2, dtype=torch.int32)},
                        {"w": torch.full((2, 2), 1e6)}, {"w": torch.full((2, 2), float("nan"))}):
                torch.save({"dims": dims, "model_state_dict": {**state, **bad}}, source)
                with self.assertRaises(ValueError):
                    tool.convert_pt(source, template, out)
                self.assertFalse(out.exists())
            torch.save({"dims": dims, "model_state_dict": {**state, "w": torch.ones(2, 2)}}, source)
            self.assertEqual(tool.main(["convert-pt", source, template, out]), 0)
            reader = gguf.GGUFReader(out)
            data = {t.name: t.data for t in reader.tensors}
            self.assertEqual(data["w"].tobytes(), struct.pack("<4e", 1, 1, 1, 1))
            self.assertEqual(data[name.decode()].shape, (2, 1))
            self.assertEqual(data[name.decode()].tobytes(), struct.pack("<2f", 2, -1.5))
            self.assertEqual(data["whisper.native.vocab_bin"].tobytes(), b"vocab")
            meta = json.loads(bytes(reader.fields["whisper.native.meta_json"].parts[-1]))
            self.assertEqual(meta["checkpoint_sha256"], tool.file_sha256(source))
            del data, reader  # Release the mapped file before Windows removes the temporary directory.
            with self.assertRaises(FileExistsError):
                tool.convert_pt(source, template, out)


if __name__ == "__main__":
    unittest.main()
