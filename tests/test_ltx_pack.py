import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import get_model


class LtxPackTest(unittest.TestCase):
    def test_default_ready_pack_includes_both_quantized_weights(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "ltx" / "cpu"
            destination.parent.mkdir()
            downloaded = []

            def fetch(files):
                self.assertTrue(get_model.ready_pack_available(files))
                for name, path in files.items():
                    downloaded.append(name)
                    path.write_bytes(b"fixture")
                return True

            with patch.object(get_model, "fetch_ready_pack", fetch), \
                    patch.object(get_model.shutil, "which", return_value=None) as converter:
                get_model.ltx("cpu", destination)
                converter.assert_not_called()

            self.assertEqual(sum(name.startswith("ltx/q8_0/") for name in downloaded), 2)
            self.assertEqual(sum(name.startswith("ltx/bf16/") for name in downloaded), 3)
            config = json.loads((destination / "server.json").read_text(encoding="utf-8"))
            for path in config["models"][0]["assets"].values():
                self.assertEqual(Path(path).read_bytes(), b"fixture")
            self.assertTrue((destination / "assets/ltx25-tokenizer.json").is_file())
            # A CPU makes a short clip unless the request asks for more.
            defaults = config["models"][0]["defaults"]
            self.assertEqual((defaults["num_frames"], defaults["steps"]), (9, 6))
            self.assertIn("negative_prompt", defaults)
