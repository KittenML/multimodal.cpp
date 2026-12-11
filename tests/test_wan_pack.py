import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import get_model


def build_ready_pack(backend, precision="bf16"):
    with TemporaryDirectory() as folder:
        destination = Path(folder) / "wan" / backend
        destination.parent.mkdir()

        def fetch(repository, revision, remote, target, checksum):
            target.write_bytes(b"fixture")

        with patch.object(get_model, "fetch_gguf", fetch):
            get_model.wan_precision(backend, destination, precision, ready=True)
        return json.loads((destination / "server.json").read_text(encoding="utf-8"))["models"][0]


class WanPackTest(unittest.TestCase):
    def test_rocm_offloads_the_text_encoder(self):
        options = build_ready_pack("rocm")["options"]
        self.assertIs(options["text_encoder_offload"], True)
        self.assertEqual(options["max_vram_gb"], 21)  # the shared template's budget is unchanged

    def test_cuda_keeps_the_budgeted_placement(self):
        self.assertNotIn("text_encoder_offload", build_ready_pack("cuda")["options"])


if __name__ == "__main__":
    unittest.main()
