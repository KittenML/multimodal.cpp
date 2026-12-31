import contextlib
import errno
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import get_model


def stage_sources(_state, _model, staging):
    for part, filename in get_model.FLUX_FILES.items():
        source = staging / filename
        if part == "text":
            source.mkdir(parents=True)
            (source / "model.safetensors.index.json").touch()
            (source / "tokenizer.json").touch()
        else:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"GGUF" if part == "diffusion" else b"fixture")
    (staging / "sources.json").write_text("{}")


class FluxPackTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "the CUDA ready pack adds a packed config on Linux")
    def test_ready_cuda_quantized_packs_also_write_packed_config(self):
        for precision in (None, "q8_0", "q4_k"):
            with self.subTest(precision=precision), TemporaryDirectory() as folder:
                destination = Path(folder) / "flux/cuda"
                destination.parent.mkdir()

                def download(files):
                    self.assertEqual(len(files), 4)
                    for path in files.values():
                        path.write_bytes(b"GGUF")
                    return True

                with patch.object(get_model, "fetch_ready_pack", download):
                    get_model.flux("cuda", destination, precision)

                default = json.loads((destination / "server.json").read_text())
                packed = json.loads((destination / "server-packed.json").read_text())
                options = packed["models"][0]["options"]
                self.assertEqual(options.pop("weight_storage"), "packed")
                self.assertEqual(packed, default)

    def test_ready_rocm_pack_waits_for_queued_requests(self):
        for backend, expected in (("rocm", 600000), ("cuda", None)):
            with self.subTest(backend=backend), TemporaryDirectory() as folder:
                destination = Path(folder) / "flux" / backend
                destination.parent.mkdir()

                def download(files):
                    for path in files.values():
                        path.write_bytes(b"GGUF")
                    return True

                with patch.object(get_model, "fetch_ready_pack", download):
                    get_model.flux(backend, destination, None)

                entry = json.loads((destination / "server.json").read_text())["models"][0]
                self.assertEqual(entry.get("queue_timeout_ms"), expected)

    def test_rocm_pack_options_match_the_catalog(self):
        root = Path(__file__).resolve().parents[1]
        catalog = json.loads((root / "models/catalog/flux-3-image-klein.json").read_text())["precisions"]
        for precision in ("bf16", "f16", "f32", "q8_0", "q4_k"):
            with self.subTest(precision=precision), TemporaryDirectory() as folder:
                destination = Path(folder) / "flux/rocm"
                destination.parent.mkdir()

                def download(files):
                    for path in files.values():
                        path.write_bytes(b"GGUF")
                    return True

                with patch.object(get_model, "fetch_ready_pack", download), \
                        patch.object(get_model, "ready_pack_available", return_value=True):
                    get_model.flux("rocm", destination, precision)

                options = json.loads((destination / "server.json").read_text())["models"][0]["options"]
                expected = catalog[precision]["server_config"]["$backend"]["rocm"]["options"]
                self.assertEqual({key: options.get(key) for key in expected}, expected)

    def test_prepared_bf16_pack_uses_no_converter(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "flux/cpu-bf16"
            argv = ["get_model.py", "flux", "--precision", "bf16", "--data-dir", folder]

            def download(files):
                self.assertEqual(len(files), 4)
                for path in files.values():
                    path.write_bytes(b"GGUF")
                return True

            with patch.object(sys, "argv", argv), patch.object(get_model, "ready_pack_available", return_value=True), \
                    patch.object(get_model, "fetch_ready_pack", download), patch.object(get_model, "fetch_snapshot") as sources, \
                    patch.object(get_model, "run") as converter, contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(get_model.main(), 0)
                sources.assert_not_called()
                converter.assert_not_called()

            entry = json.loads((destination / "server.json").read_text())["models"][0]
            self.assertEqual(entry["queue_timeout_ms"], 600000)
            self.assertEqual(entry["identity"]["model_revision"], get_model.FLUX_PUBLISHER[1])
            for path in entry["assets"].values():
                self.assertEqual(Path(path).read_bytes(), b"GGUF")

    def test_conversion_failure_can_retry_same_destination(self):
        with TemporaryDirectory() as folder:
            # get_model.py writes resolved paths, and the macOS temporary folder is behind a symlink.
            destination = Path(folder).resolve() / "flux/cpu"
            argv = ["get_model.py", "flux", "--convert", "--data-dir", folder]
            fail = True

            def convert(_python, _tool, output, *_args):
                self.assertFalse(destination.exists())
                if fail and output.name == "flux2-vae.gguf":
                    raise OSError(errno.ENOSPC, "fixture disk full")
                output.write_bytes(b"GGUF")

            with patch.object(sys, "argv", argv), patch.object(get_model, "fetch_snapshot", stage_sources), \
                    patch.object(get_model, "run", convert), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(get_model.main(), 1)
                self.assertFalse(destination.exists())
                fail = False
                self.assertEqual(get_model.main(), 0)

            entry = json.loads((destination / "server.json").read_text())["models"][0]
            self.assertEqual(entry["queue_timeout_ms"], 600000)
            for asset in ("diffusion", "text", "vae"):
                path = Path(entry["assets"][asset])
                self.assertTrue(path.is_relative_to(destination))
                self.assertEqual(path.read_bytes(), b"GGUF")
