"""get_model.py kyutai --backend cpu: the catalog's GGUF files are the pack (no zip)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import get_model  # noqa: E402


class KyutaiReadyPack(unittest.TestCase):
    def test_catalog_files_become_the_pack(self):
        catalog = json.loads((ROOT / "models/catalog/kyutai.json").read_text(encoding="utf-8"))
        names = catalog["precisions"]["bf16"]["files"]
        seen = {}

        def fetch(files):
            seen.update({name: target for name, target in files.items()})
            for target in files.values():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x")
            return True

        with tempfile.TemporaryDirectory() as folder, patch.object(get_model, "fetch_ready_pack", fetch), \
                patch.object(get_model, "write_config"):
            destination = Path(folder) / "models/kyutai/cpu"
            destination.parent.mkdir(parents=True)
            get_model.download_native_x64_cpu("kyutai", destination)
            self.assertEqual(sorted(seen), sorted(names))
            self.assertTrue((destination / "kyutai_pack.json").is_file())
            self.assertTrue((destination / "model/dsm_tts_1e68beda@240.gguf").is_file())
            self.assertTrue(all(not str(t).endswith(".zip") for t in seen.values()))


if __name__ == "__main__":
    unittest.main()
