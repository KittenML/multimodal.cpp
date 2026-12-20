"""Metadata tests. No ONNX graph is loaded or inference run."""
import importlib.util
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "pack_kitten_production", Path(__file__).parents[1] / "tools" / "pack_kitten_production.py"
)
PACKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKER)


def npy(data, descr="<f4"):
    header = repr({"descr": descr, "fortran_order": False, "shape": (2, 256)}).encode("ascii")
    header += b" " * ((16 - (10 + len(header) + 1) % 16) % 16) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data


class PackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = "kitten-tts-2-nano"
        self.revision = PACKER.PRODUCTION_REVISIONS[self.model]
        self.snapshot = self.root / f"models--KittenML--{self.model}" / "snapshots" / self.revision
        self.snapshot.mkdir(parents=True)
        original_g2p = self.snapshot / "g2p"
        original_g2p.mkdir()
        (original_g2p / "data").write_bytes(b"baseline")
        self.g2p = self.root / "g2p"
        self.g2p.mkdir()
        (self.g2p / "data").write_bytes(b"english")
        self.phonemes = self.root / "phonemizer"
        self.phonemes.mkdir()
        (self.phonemes / "data").write_bytes(b"language")
        self.output = self.root / "out"
        self.voice_bytes = struct.pack("<512f", *range(512))
        self.config = {"type": "KITTEN2_TINY", "phonemizer": "v1", "languages": {}, "voices": {}}
        # Eight languages, 37 voices, matching the Nano catalog count.
        for index, language in enumerate(["en", "de", "es", "fr", "it", "pt", "hi", "ru"]):
            keys = ["eleanor", "kiki", "bruno", "lena"] + (["ravi"] if index < 5 else [])
            graph = language + ".onnx"
            archive = language + ".npz"
            self.config["languages"][language] = {"model_file": graph, "voices": archive}
            self.config["voices"][language] = [{"key": key, "name": key.capitalize()} for key in keys]
            (self.snapshot / graph).write_bytes(b"synthetic graph " + language.encode())
            with zipfile.ZipFile(self.snapshot / archive, "w") as z:
                for key in keys:
                    z.writestr(key + ".npy", npy(self.voice_bytes))
        (self.snapshot / "vocab.json").write_text('{"a": 12}', encoding="utf-8")
        self.write_config()

    def write_config(self):
        (self.snapshot / "config.json").write_text(json.dumps(self.config), encoding="utf-8")

    def prepare(self, languages=None, max_audio_seconds=None):
        return PACKER.prepare(self.model, self.snapshot, self.output, self.g2p, self.phonemes, 2, 1, languages,
                              max_audio_seconds)

    def test_exact_locale_graph_and_voice_bytes(self):
        result = self.prepare()
        self.assertEqual(len(result["languages"]), 8)
        self.assertEqual(sum(len(lang["voice_sha256"]) for lang in result["languages"].values()), 37)
        config = json.loads((self.output / "models.json").read_text())
        descriptors = {model["name"]: model for model in config["models"]}
        german = descriptors[self.model + "--de"]
        self.assertEqual(german["options"]["model"], str(self.snapshot / "de.onnx"))
        self.assertEqual(german["options"]["phonemizer_data"], str(self.phonemes))
        self.assertEqual(german["default_voice"], "eleanor_de")
        self.assertNotIn("max_audio_seconds", german["options"])
        self.assertFalse(list(self.output.rglob("*.onnx")))
        voice_pack = json.loads((self.output / "de" / "kitten.json").read_text())
        self.assertEqual(voice_pack["language"], "de")
        self.assertEqual(voice_pack["voices"][0]["name"], "eleanor_de")
        self.assertEqual((self.output / "de" / "voices" / "0.f32").read_bytes(), self.voice_bytes)
        self.assertEqual(result["source_sha256"]["de.onnx"], PACKER.sha256(self.snapshot / "de.onnx"))
        self.assertEqual(result["source_sha256"]["g2p/data"], PACKER.sha256(self.snapshot / "g2p" / "data"))
        self.assertEqual(len(config["engines"]), len(descriptors))
        self.assertEqual(len({row["engine"] for row in descriptors.values()}), len(descriptors))
        self.assertEqual(config["engines"][german["engine"]]["device_kind"], "cpu")

    def test_single_locale(self):
        result = self.prepare(["en"])
        self.assertEqual(list(result["languages"]), ["en"])
        self.assertFalse((self.output / "de").exists())

    def test_explicit_audio_limit(self):
        self.prepare(["en"], 11603)
        config = json.loads((self.output / "models.json").read_text())
        self.assertEqual(config["models"][0]["options"]["max_audio_seconds"], 11603)

    def test_reject_audio_limits_without_partial_output(self):
        for value in (249, 250.5, PACKER.MAX_AUDIO_SECONDS + 1):
            with self.assertRaisesRegex(ValueError, "max_audio_seconds"):
                self.prepare(["en"], value)
            self.assertFalse(self.output.exists())

    def test_reject_wrong_revision(self):
        self.snapshot = self.snapshot.rename(self.snapshot.parent / ("0" * 40))
        with self.assertRaisesRegex(ValueError, "expected .*snapshots"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_reject_different_catalog(self):
        self.config["voices"]["fr"].pop()
        self.write_config()
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_reject_dtype_without_partial_output(self):
        with zipfile.ZipFile(self.snapshot / "de.npz", "w") as z:
            z.writestr("eleanor.npy", npy(self.voice_bytes, ">f4"))
        with self.assertRaisesRegex(ValueError, "expected little-endian"):
            self.prepare(["en", "de"])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
