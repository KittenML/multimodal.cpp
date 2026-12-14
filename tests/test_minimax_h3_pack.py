import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

CONVERTER = Path(__file__).resolve().parents[1] / "tools/minimax-h3-gguf.py"
COMPONENTS = {
    "text_encoder": "model.safetensors.index.json",
    "transformer_diffusers": "diffusion_pytorch_model.safetensors.index.json",
    "vae_diffusers": None,
}
CONFIGS = (
    "tokenizer/tokenizer.json",
    "text_encoder/config.json",
    "transformer_diffusers/config.json",
    "vae_diffusers/config.json",
    "model_index.json",
)
VAE = "vae_diffusers/diffusion_pytorch_model.safetensors"
GOLDEN = {
    "text_encoder": "955a386eb5821374ca73544c5e077b3c3d297f89ec5e3c63fd02b8c646c85a2f",
    "transformer_diffusers": "bffb548609e3b92e2aded8b3c6aaf58112c89983ad9d3113742593dab5b6d0c2",
    "vae_diffusers": "916d7bb186c1665ea6f8184a7bcc0c729a38a142bd1a1f0422871ef4fb143432",
}


def make_checkpoint(source):
    for name in CONFIGS:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")

    # The native byte-level BPE tokenizer can encode every input byte.
    vocab = {}
    replacement = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
            vocab[chr(byte)] = byte
        else:
            vocab[chr(replacement)] = byte
            replacement += 1
    tokenizer = {
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "vocab": vocab, "merges": []},
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": r"(?s).+"}},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ]},
        "added_tokens": [],
    }
    (source / CONFIGS[0]).write_text(json.dumps(tokenizer), encoding="utf-8")
    for component, index in COMPONENTS.items():
        directory = source / component
        name = "model-00001-of-00001.safetensors" if index else "diffusion_pytorch_model.safetensors"
        header = {
            "folded": {"dtype": "BF16", "shape": [2, 1, 1, 1, 2], "data_offsets": [0, 8]},
            "plain": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        }
        encoded = json.dumps(header).encode()
        (directory / name).write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(range(12)))
        if index:
            (directory / index).write_text(json.dumps({"weight_map": {key: name for key in header}}),
                                           encoding="utf-8")


class MiniMaxH3PackTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "source"
        self.pack = Path(folder.name) / "pack"
        make_checkpoint(self.source)

    def convert(self):
        return subprocess.run([sys.executable, CONVERTER, self.source, self.pack],
                              capture_output=True, text=True, timeout=15)

    def test_publisher_layout_matches_golden_bytes(self):
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(len(report), 3)
        self.assertEqual({row["component"]: row["sha256"] for row in report}, GOLDEN)
        for component, expected in GOLDEN.items():
            output = (self.pack / component / "model.gguf").read_bytes()
            self.assertEqual(hashlib.sha256(output).hexdigest(), expected)
            self.assertNotIn(b"minimax_h3.source_revision", output)
        for name in CONFIGS:
            self.assertEqual((self.pack / name).read_bytes(), (self.source / name).read_bytes())

    def test_rejects_index_mismatch_before_creating_pack(self):
        index = self.source / "transformer_diffusers" / COMPONENTS["transformer_diffusers"]
        data = json.loads(index.read_text(encoding="utf-8"))
        data["weight_map"]["missing"] = data["weight_map"].pop("plain")
        index.write_text(json.dumps(data), encoding="utf-8")
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("shard/index mismatch (missing ['missing'], extra ['plain'])", result.stderr)
        self.assertFalse(self.pack.exists())

    def test_truncated_vae_leaves_no_pack(self):
        vae = self.source / VAE
        vae.write_bytes(vae.read_bytes()[:-1])
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid payload span for plain", result.stderr)
        self.assertFalse(self.pack.exists())

    def test_changed_checkpoint_cannot_mix_with_existing_pack(self):
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        before = {path: path.read_bytes() for path in self.pack.rglob("*") if path.is_file()}
        (self.source / "model_index.json").write_text('{"changed": true}', encoding="utf-8")
        vae = self.source / VAE
        vae.write_bytes(vae.read_bytes()[:-1] + b"\x80")
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pack destination already exists; choose a new path", result.stderr)
        self.assertEqual({path: path.read_bytes() for path in self.pack.rglob("*") if path.is_file()}, before)

        self.pack = self.pack.with_name("fresh-pack")
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual((self.pack / "vae_diffusers/model.gguf").read_bytes(),
                            before[self.pack.with_name("pack") / "vae_diffusers/model.gguf"])

    def test_rejects_duplicate_tensor_names(self):
        vae = self.source / VAE
        raw = vae.read_bytes()
        length, = struct.unpack_from("<Q", raw)
        header = raw[8:8 + length].replace(b'"plain"', b'"folded"')
        vae.write_bytes(struct.pack("<Q", len(header)) + header + raw[8 + length:])
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate Safetensors field 'folded'", result.stderr)
        self.assertFalse(self.pack.exists())

    def test_rejects_non_object_tokenizer_before_creating_pack(self):
        tokenizer = self.source / "tokenizer/tokenizer.json"
        for label, value in (("null", "null"), ("array", "[]")):
            with self.subTest(value=value):
                self.pack = self.source.parent / label
                tokenizer.write_text(value, encoding="utf-8")
                result = self.convert()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("tokenizer/tokenizer.json: expected a JSON object", result.stderr)
                self.assertFalse(self.pack.exists())

    def test_rejects_tokenizer_without_usable_bpe_model(self):
        for tokenizer, message in (
            ({}, "expected a BPE model"),
            ({"model": {}}, "expected a BPE model"),
            ({"model": {"type": "BPE", "vocab": {}, "merges": []}}, "expected a nonempty model.vocab"),
        ):
            with self.subTest(tokenizer=tokenizer):
                (self.source / CONFIGS[0]).write_text(json.dumps(tokenizer), encoding="utf-8")
                result = self.convert()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"tokenizer/tokenizer.json: {message}", result.stderr)
                self.assertFalse(self.pack.exists())

    def test_rejects_missing_pre_tokenizer_before_creating_pack(self):
        path = self.source / CONFIGS[0]
        tokenizer = json.loads(path.read_text(encoding="utf-8"))
        del tokenizer["pre_tokenizer"]
        path.write_text(json.dumps(tokenizer), encoding="utf-8")

        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tokenizer/tokenizer.json: expected a pre_tokenizer Sequence", result.stderr)
        self.assertFalse(self.pack.exists())

    def test_requires_sidecars(self):
        (self.source / CONFIGS[0]).unlink()
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tokenizer/tokenizer.json", result.stderr)
        self.assertFalse(self.pack.exists())
