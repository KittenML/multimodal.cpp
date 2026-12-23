"""The Nemotron converter's tensor types and encodings; skipped without numpy."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert_nemotron_asr_gguf import GGML_TYPES, encode, stored_type  # noqa: E402
from safetensors_to_gguf import validate_dtypes  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


class Types(unittest.TestCase):
    def test_stored_types(self):
        q = "encoder.layers.0.self_attn.q_proj.weight"
        point = "encoder.layers.0.conv.pointwise_conv1.weight"
        self.assertEqual([stored_type(q, [1024, 1024], p) for p in ("f32", "f16", "bf16", "q8_0")],
                         ["F32", "F16", "BF16", "Q8_0"])
        self.assertEqual(stored_type(point, [2048, 1024, 1], "bf16"), "BF16")
        self.assertEqual(stored_type(point, [2048, 1024, 1], "q8_0"), "F16")
        self.assertEqual(stored_type("encoder.layers.0.conv.depthwise_conv.weight", [1024, 1, 9], "q8_0"), "F16")
        self.assertEqual(stored_type("decoder.lstm.weight_ih_l0", [2560, 640], "q8_0"), "Q8_0")
        self.assertEqual(stored_type("encoder.layers.0.norm_conv.weight", [1024], "q8_0"), "F32")

    @unittest.skipIf(np is None, "needs numpy")
    def test_encodings(self):
        # BF16 rounds to nearest even: both values lie halfway between two BF16 numbers.
        values = np.array([1 + 2**-8, 1 + 3 * 2**-8], "<f4")
        self.assertEqual(struct.unpack("<2H", encode(values, "BF16", 2)), (0x3F80, 0x3F82))
        # Q8_0: the largest magnitude becomes 127, halves round away from zero as ggml's roundf.
        row = np.zeros(32, "<f4")
        row[:3] = 127, 2.5, -2.5
        block = encode(row, "Q8_0", 32)
        self.assertEqual(struct.unpack("<e3b", block[:5]), (1.0, 127, 3, -3))
        self.assertEqual(len(block), 34)
        validate_dtypes([("w", {"dtype": "Q8_0", "shape": [1, 32], "data_offsets": [0, 34]})], GGML_TYPES)


if __name__ == "__main__":
    unittest.main()
