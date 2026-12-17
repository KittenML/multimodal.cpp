from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

CONVERTER = Path(__file__).resolve().parents[1] / "tools/minimax-h3-gguf.py"
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
COMPONENTS = {
    "text_encoder": "model.safetensors.index.json",
    "transformer_diffusers": "diffusion_pytorch_model.safetensors.index.json",
    "vae_diffusers": None,
}


class MiniMaxH3PackTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "source"
        self.pack = Path(folder.name) / "pack"
        (self.source / "tokenizer").mkdir(parents=True)
        self.tokenizer = self.source / "tokenizer/tokenizer.json"
        vocab = {}
        replacement = 256
        for byte in range(256):
            if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
                vocab[chr(byte)] = byte
            else:
                vocab[chr(replacement)] = byte
                replacement += 1
        self.config = {
            "model": {"type": "BPE", "dropout": None, "unk_token": None,
                      "continuing_subword_prefix": "", "end_of_word_suffix": "",
                      "vocab": {**vocab, "in": 256}, "merges": ["i n"]},
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "behavior": "Isolated", "invert": False,
                 "pattern": {"Regex": SPLIT_PATTERN}},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ]},
            "added_tokens": [],
        }
        self.tokenizer.write_text(json.dumps(self.config), encoding="utf-8")
        (self.source / "model_index.json").write_text("{}")
        for component, index in COMPONENTS.items():
            directory = self.source / component
            directory.mkdir()
            (directory / "config.json").write_text("{}")
            shard = "diffusion_pytorch_model.safetensors"
            header = json.dumps({
                "folded": {"dtype": "BF16", "shape": [2, 1, 1, 1, 2], "data_offsets": [0, 8]},
                "plain": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
            }).encode()
            (directory / shard).write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(12)))
            if index:
                (directory / index).write_text(json.dumps({"weight_map": {"folded": shard, "plain": shard}}))

    def convert(self):
        return subprocess.run([sys.executable, CONVERTER, self.source, self.pack],
                              capture_output=True, text=True, timeout=15)

    def test_incomplete_tokenizers_leave_no_pack(self):
        no_model = deepcopy(self.config)
        del no_model["model"]
        incomplete_vocab = deepcopy(self.config)
        del incomplete_vocab["model"]["vocab"]["A"]
        bad_merge = deepcopy(self.config)
        bad_merge["model"]["merges"] = ["i z"]
        missing_steps = deepcopy(self.config)
        missing_steps["pre_tokenizer"]["pretokenizers"] = [{}, {}]
        bad_regex = deepcopy(self.config)
        bad_regex["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "["
        cases = (
            ("invalid ICU pattern", json.dumps(bad_regex), "expected the pinned MiniMax-H3-Image Split pattern"),
            ("null", "null", "invalid tokenizer"),
            ("array", "[]", "invalid tokenizer"),
            ("syntax", "{", "invalid tokenizer"),
            ("missing model", json.dumps(no_model), "'model'"),
            ("missing byte", json.dumps(incomplete_vocab), "missing the symbol for byte 65"),
            ("invalid merge", json.dumps(bad_merge), "invalid model.merges entry 0"),
            ("missing steps", json.dumps(missing_steps), "invalid tokenizer"),
        )
        for name, value, message in cases:
            with self.subTest(case=name):
                self.pack = self.source.parent / name
                self.tokenizer.write_text(value, encoding="utf-8")
                result = self.convert()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("tokenizer/tokenizer.json", result.stderr)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.pack.exists())

    def test_json_rejected_by_native_loader_leaves_no_pack(self):
        for name, value in (("nonfinite", "NaN"), ("overflow", "1e400"), ("integer overflow", "9" * 400),
                            ("unpaired surrogate", r'"\ud800"')):
            with self.subTest(case=name):
                self.pack = self.source.parent / name
                raw = json.dumps(self.config)[:-1] + ', "extra": ' + value + '}'
                self.tokenizer.write_text(raw, encoding="utf-8")
                result = self.convert()
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("tokenizer/tokenizer.json", result.stderr)
                self.assertFalse(self.pack.exists())

    def test_non_utf8_tokenizers_leave_no_pack(self):
        for encoding in ("utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"):
            with self.subTest(encoding=encoding):
                self.pack = self.source.parent / encoding
                self.tokenizer.write_bytes(json.dumps(self.config).encode(encoding))
                result = self.convert()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("tokenizer/tokenizer.json", result.stderr)
                self.assertIn("UTF-8", result.stderr)
                self.assertFalse(self.pack.exists())

    def test_missing_tokenizer_leaves_no_pack(self):
        self.tokenizer.unlink()
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tokenizer/tokenizer.json", result.stderr)
        self.assertFalse(self.pack.exists())

    def test_utf8_bom_is_preserved(self):
        raw = self.tokenizer.read_bytes().decode("utf-8").encode("utf-8-sig")
        self.tokenizer.write_bytes(raw)
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.pack / "tokenizer/tokenizer.json").read_bytes(), raw)

    def test_valid_tokenizer_preserves_pack_bytes(self):
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.pack / "tokenizer/tokenizer.json").read_bytes(), self.tokenizer.read_bytes())
        expected = {
            "text_encoder": "781c4688b5e97ff7adeb51dcde7be6ed5d1ce748667bfb1fe68fa0f9b64d44ea",
            "transformer_diffusers": "99e8fdbbcea21179167d375dccf18b373f1376cf0333e28700196b29fe7e0ff7",
            "vae_diffusers": "7d21832e7c14eb9990c4b9e3625f757de7eb277b820ab448704cb035b9f0a9e9",
        }
        for component, digest in expected.items():
            output = (self.pack / component / "model.gguf").read_bytes()
            self.assertEqual(hashlib.sha256(output).hexdigest(), digest)
