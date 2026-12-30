"""Which Wan tensors each precision retypes, the 3D kernel layout, and the tokenizer file."""
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

if not importlib.util.find_spec("numpy"):
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("requires numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert_wan_gguf import extents_of, fields, stored_as, tokenizer  # noqa: E402


class Wan(unittest.TestCase):
    def test_stored_types(self):
        self.assertEqual(stored_as("blocks.0.self_attn.q.weight", [1536, 1536], "BF16"), "BF16")
        for name, shape in (("patch_embedding.weight", [1536, 16, 1, 2, 2]), ("blocks.0.modulation", [1, 6, 1536]),
                            ("blocks.0.self_attn.q.bias", [1536]), ("decoder.middle.0.residual.0.gamma", [384, 1, 1, 1])):
            self.assertEqual(stored_as(name, shape, "BF16"), "F32", name)

    def test_3d_kernel_is_four_dimensions(self):
        self.assertEqual(extents_of([384, 16, 3, 3, 3]), [3, 3, 3, 16 * 384])
        self.assertEqual(extents_of([1152, 384, 1, 1]), [1, 1, 384, 1152])

    def test_tokenizer(self):
        def piece(text, score, kind):
            body = b"\x0a" + bytes([len(text)]) + text + b"\x15" + struct.pack("<f", score) + b"\x18" + bytes([kind])
            return b"\x0a" + bytes([len(body)]) + body

        model = piece(b"<pad>", 0.0, 3) + piece("\u2581a".encode(), -2.5, 1)
        self.assertEqual([number for number, _ in fields(model)], [1, 1])
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "google/umt5-xxl"
            source.mkdir(parents=True)
            (source / "spiece.model").write_bytes(model)
            tokenizer(Path(folder), Path(folder))
            written = (Path(folder) / "umt5-xxl-tokenizer.gguf").read_bytes()
        self.assertEqual(written[:4], b"GGUF")
        self.assertIn("\u2581a".encode(), written)
        self.assertIn(struct.pack("<ff", 0.0, -2.5), written)


if __name__ == "__main__":
    unittest.main()
