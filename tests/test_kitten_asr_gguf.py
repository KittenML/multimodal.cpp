"""Source-preserving KittenASR conversion fixtures, runnable offline with NumPy."""
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_kitten_asr_gguf as converter


BOOK2 = [-0.13350331783294678, -0.04002048075199127, 0.04002048075199127, 0.13350331783294678]
BOOK4 = [-0.24152909219264984, -0.18287703394889832, -0.14301645755767822, -0.11103621125221252,
         -0.0832919329404831, -0.05804986134171486, -0.03429895639419556, -0.01134862657636404,
         0.01134862657636404, 0.03429895639419556, 0.05804986134171486, 0.0832919329404831,
         0.11103621125221252, 0.14301645755767822, 0.18287703394889832, 0.24152909219264984]


def write_safetensors(path, tensors):
    header, chunks = {}, []
    offset = 0
    for name, (dtype, array) in tensors.items():
        raw = array.tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"".join(chunks))


def pack_codes(codes, bits):
    """Earlier publisher code in the most significant bits of each byte."""
    count = 8 // bits
    return np.bitwise_or.reduce(codes.reshape(codes.shape[0], -1, count)
                                << np.arange(8 - bits, -1, -bits, dtype=np.uint8), axis=2)


class PackedWeights(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def write_packed(self, precision, entries, tensors):
        folder = self.root / precision
        folder.mkdir()
        (folder / "quant_meta.json").write_text(json.dumps({"tensors": entries}))
        write_safetensors(folder / "quantized.safetensors", tensors)
        return converter.SafeTensors(str(self.root), precision)

    def test_affine_codes_and_zero_preserved(self):
        for bits, kind in ((4, converter.KASR_Q4), (8, converter.KASR_Q8)):
            with self.subTest(bits=bits):
                rows, cols, group = 2, 64, 64
                indices = (np.arange(rows * cols).reshape(rows, cols) % (1 << bits)).astype(np.uint8)
                scales = np.array([[0.113], [0.317]], dtype="<f2")
                zeros = np.array([[13.0], [3.0]], dtype="<f2")
                st = self.write_packed(f"int{bits}", {"w": {"shape": [rows, cols], "cols": cols,
                                                          "group": group, "bits": bits}}, {
                    "w.q": ("U8", pack_codes(indices, bits)), "w.scale": ("F16", scales),
                    "w.zero": ("F16", zeros),
                })
                self.assertEqual(st.ggml_packed_type("w"), kind)
                chunks = st.ggml_packed("w", kind)
                stride = 20 if bits == 4 else 36
                decoded = np.empty_like(indices)
                for r in range(rows):
                    for block in range(cols // 32):
                        offset = (r * (cols // 32) + block) * stride
                        self.assertEqual(chunks[offset:offset+2], scales[r].tobytes())
                        self.assertEqual(chunks[offset+2:offset+4], zeros[r].tobytes())
                        q = np.frombuffer(chunks[offset+4:offset+stride], dtype=np.uint8)
                        decoded[r, block*32:(block+1)*32] = (
                            np.concatenate([q & 15, q >> 4]) if bits == 4 else q ^ 128
                        )
                np.testing.assert_array_equal(decoded, indices)
                dense = np.concatenate(list(st.f32_chunks("w")), axis=0)
                expected = (indices.astype(np.float32) - zeros) * scales
                np.testing.assert_array_equal(dense, expected)

    def test_mixed_codebooks_and_padded_conv(self):
        entries, tensors = {}, {}
        for name, bits, cols, book in (("iq2", 2, 128, BOOK2), ("iq4", 4, 128, BOOK4),
                                        ("conv", 4, 126, BOOK4)):
            shape = [1, cols] if name != "conv" else [1, 14, 3, 3]
            q = (np.arange(128, dtype=np.uint8) % (1 << bits)).reshape(1, -1)
            entries[name] = {"shape": shape, "cols": cols, "group": 128, "bits": bits, "codebook": book}
            tensors[f"{name}.q"] = ("U8", pack_codes(q, bits))
            tensors[f"{name}.scale"] = ("F16", np.array([[0.63]], dtype="<f2"))
        st = self.write_packed("int2", entries, tensors)
        for name, kind in (("iq2", converter.KASR_IQ2), ("iq4", converter.KASR_IQ4), ("conv", None)):
            self.assertEqual(st.ggml_packed_type(name), kind)
            bits = entries[name]["bits"]
            book = np.asarray(entries[name]["codebook"], dtype=np.float32)
            indices = np.arange(128) % (1 << bits)
            # Independent normalized Sylvester-Hadamard reference.
            matrix = np.array([[(-1)**((i & j).bit_count() % 2) for j in range(128)] for i in range(128)])
            expected = (matrix @ (book[indices] * np.float32(tensors[f"{name}.scale"][1][0, 0]))) / math.sqrt(128)
            actual = np.concatenate(list(st.f32_chunks(name)), axis=0).reshape(-1)
            np.testing.assert_allclose(actual, expected[:entries[name]["cols"]], rtol=1e-5, atol=3e-7)
            if kind is not None:
                self.assertEqual(st.ggml_packed(name, kind), tensors[f"{name}.scale"][1].tobytes()
                                 + tensors[f"{name}.q"][1].tobytes())

    def test_invalid_codebook_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported publisher codebook"):
            self.write_packed("int2", {"w": {"shape": [1, 128], "cols": 128, "group": 128,
                                             "bits": 2, "codebook": [0, 1, 2, 3]}}, {
                "w.q": ("U8", np.zeros((1, 32), dtype=np.uint8)),
                "w.scale": ("F16", np.ones((1, 1), dtype="<f2")),
            })


class WriterTests(unittest.TestCase):
    def test_header_and_bounded_tensor_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.safetensors"
            weights = np.array([[0x3f80, 0x4000], [0xbf80, 0x3e80]], dtype="<u2")
            write_safetensors(source, {"matrix": ("BF16", weights)})
            st = converter.SafeTensors(str(root))
            w = converter._Writer()
            w.add("general.name", converter.STR, "fixture")
            w.add("tokenizer.ggml.tokens", converter.ARR, ["abc", "def"], converter.STR)
            w.source_tensor(st, "token_embd.weight", "matrix")
            target = root / "weights.gguf"
            w.write(str(target))
            converter.validate_gguf(target, w)
            header = converter.describe(target)
            self.assertEqual(header["tensors"], [("token_embd.weight", converter.BF16, [2, 2], 0)])
            with target.open("rb") as stream:
                stream.seek(header["data_start"])
                self.assertEqual(stream.read(weights.nbytes), weights.tobytes())
            self.assertEqual(w.type_counts(), {"bf16": 1})
            self.assertFalse(w.dense_fallbacks)

    def test_snapshot_digest_rejects_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {}
            for name in ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json",
                         "tokenizer_config.json", "chat_template.jinja"):
                path = root / name
                path.write_bytes(f"test {name}".encode())
                h = converter._hash_file(path)
                files[name] = h if name.endswith("safetensors") else {**h, "sha256": None}
            repo = "KittenML/kitten-asr-tiny"
            inventory = {"models": [{"repo": repo, "revision": "a"*40, "source_files": files,
                                      "variants": {"bf16": {"source_file": "model.safetensors"}}}]}
            _, verified = converter.verify_snapshot(root, inventory, repo, "bf16")
            self.assertEqual(set(verified), set(files))
            path = root / "config.json"
            path.write_bytes(b"X" * path.stat().st_size)
            with self.assertRaisesRegex(ValueError, "does not match revision"):
                converter.verify_snapshot(root, inventory, repo, "bf16")


if __name__ == "__main__":
    unittest.main()
