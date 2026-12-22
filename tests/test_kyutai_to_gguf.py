import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/kyutai_to_gguf.py"


class SafetensorsToGgufTest(unittest.TestCase):
    def test_names_bytes_and_metadata_are_kept(self):
        with TemporaryDirectory() as temporary:
            src, out = Path(temporary) / "a.safetensors", Path(temporary) / "a.gguf"
            header = json.dumps({"__metadata__": {"voice": "x"},
                                 "a": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]},
                                 "b": {"dtype": "I64", "shape": [], "data_offsets": [6, 14]}}).encode()
            src.write_bytes(struct.pack("<Q", len(header)) + header + b"abcdef" + b"12345678")
            subprocess.run([sys.executable, str(TOOL), str(src), str(out)], check=True, capture_output=True)
            blob = out.read_bytes()
            self.assertEqual(blob[:4], b"GGUF")
            self.assertEqual(blob[-128:], b"abcdef".ljust(64, b"\0") + b"12345678".ljust(64, b"\0"))
            self.assertIn(b"voice", blob)

    def test_pack_files_get_layout_2_names(self):
        def tiny(path):
            header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"abcd")

        with TemporaryDirectory() as temporary:
            src, out = Path(temporary) / "src", Path(temporary) / "out"
            for name in ("model/dsm.safetensors", "model/mimi.safetensors", "aux.safetensors", "voices/v.safetensors"):
                tiny(src / name)
            (src / "model").mkdir(exist_ok=True)
            (src / "model/config.json").write_text("{}")
            (src / "model/tok.model").write_text("t")
            pack = {"files": {"lm": "model/dsm.safetensors", "mimi": "model/mimi.safetensors", "aux": "aux.safetensors",
                              "tokenizer": "model/tok.model"},
                    "file_sha256": {}, "voices": [{"id": "x", "alias": "0a67", "file": "voices/v.safetensors", "sha256": ""}]}
            (src / "kyutai_pack.json").write_text(json.dumps(pack))
            out.mkdir()
            subprocess.run([sys.executable, str(TOOL), str(src), str(out)], check=True, capture_output=True)
            got = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
            self.assertEqual(got, ["config.json", "kyutai-tts-1.6b-aux.gguf", "kyutai-tts-1.6b-bf16.gguf",
                                   "kyutai-tts-1.6b-mimi.gguf", "kyutai-tts-1.6b-tokenizer.model", "kyutai_pack.json",
                                   "release-files.json", "voices/kyutai-tts-1.6b-voice-0a67.gguf"])
            files = json.loads((out / "kyutai_pack.json").read_text())["files"]
            self.assertEqual(files["lm"], "kyutai-tts-1.6b-bf16.gguf")
            self.assertTrue(all(".safetensors" not in name for name in got))


if __name__ == "__main__":
    unittest.main()
