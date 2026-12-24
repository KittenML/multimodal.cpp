"""Which AST tensors each precision retypes."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert_ast_gguf import GGML_TYPES, PRECISIONS, stored_type  # noqa: E402
from safetensors_to_gguf import validate_dtypes  # noqa: E402


class Types(unittest.TestCase):
    def test_stored_types(self):
        types = lambda name, shape: [stored_type(name, shape, p) for p in PRECISIONS]
        self.assertEqual(types("blk.0.attn_q.weight", [768, 768]), ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_K"])
        self.assertEqual(types("patch.weight", [768, 256]), ["F32", "F16", "BF16", "F16", "F16", "F16"])
        for name, shape in (("blk.0.attn_norm.weight", [768]), ("pos_embed", [1214, 768])):
            self.assertEqual(types(name, shape), ["F32"] * 6)

    def test_block_sizes(self):
        for dtype, size in (("Q8_0", 272), ("Q4_0", 144), ("Q4_K", 144)):
            validate_dtypes([("w", {"dtype": dtype, "shape": [1, 256], "data_offsets": [0, size]})], GGML_TYPES)


if __name__ == "__main__":
    unittest.main()
