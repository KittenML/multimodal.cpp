"""Verify GPU architecture checks and memory warnings with fake CUDA and HIP probes."""

import json
import os
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import time


def command(path, script):
    path.write_text("#!/bin/sh\n" + script, encoding="ascii")
    path.chmod(0o700)


@contextmanager
def reject_downloads():
    # These tests need an immediate final download error after architecture/memory
    # admission. A refused connection now triggers the normal network retry policy.
    class Reject(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_GET

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Reject) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def main(binary, catalog, hip, backend="cpu"):
    binary = Path(binary).resolve()
    catalog = Path(catalog).resolve()
    hip = Path(hip).resolve()
    with tempfile.TemporaryDirectory(prefix="multimodal-gpu-") as temp, reject_downloads() as endpoint:
        root = Path(temp)
        command(root / "nvidia-smi", """case "$1" in
    --query-gpu=compute_cap) printf '7.5\\n8.9\\n' ;;
    --query-gpu=memory.free,memory.total) printf '15258, 16380\\n24576, 24576\\n' ;;
    *) exit 1 ;;
esac
""")
        command(
            root / "rocminfo",
            "printf 'Name: AMD CPU\\nName: gfx1030\\nName: gfx1102:sramecc+:xnack-\\n"
            "Name: gfx1200\\nName: gfx1201\\n'\n",
        )
        env = dict(
            os.environ,
            MULTIMODAL_CATALOG_DIR=str(catalog),
            MULTIMODAL_HOME=str(root / "cache"),
            HF_ENDPOINT=endpoint,
            HF_TOKEN_PATH=str(root / "no-token"),
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
            PATH=str(root) + os.pathsep + os.environ.get("PATH", ""),
            LD_LIBRARY_PATH=str(hip.parent),
        )
        env.pop("HF_TOKEN", None)

        def check(args, code, message, hint=None, warning=None):
            started = time.monotonic()
            result = subprocess.run([binary, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                    timeout=10)
            elapsed = time.monotonic() - started
            assert result.returncode == code, (args, result)
            assert f"error: {message}" in result.stderr, (args, result)
            if hint:
                assert f"hint: {hint}\n" in result.stderr, (args, result)
            warnings = [line for line in result.stderr.splitlines() if line.startswith("warning:")]
            assert warnings == ([f"warning: {warning}"] if warning else []), (args, result)
            print(f"PASS (exit {code}, {elapsed:.3f} s) multimodal {' '.join(args)}")

        for unsupported, label in (("cuda", "CUDA"), ("rocm", "ROCm"), ("metal", "Metal")):
            if backend != unsupported:
                device = unsupported if unsupported == "metal" else unsupported + ":0"
                check(["run", "kokoro", "Hello", "--device", device], 2,
                      f"{label} is not available in this package")
        assert not (root / "cache" / "models").exists(), "device validation created a download cache"

        if backend == "cuda":
            check(
                ["run", "vieneu", "hello", "--device", "cuda:0"],
                2,
                "vieneu:bf16 requires CUDA compute capability 8.0+; cuda:0 has 7.5",
                "try vieneu:int8 --device cpu",
            )
            # A shared pack may have distinct architecture floors in the Linux and Windows packages.
            scoped_catalog = root / "platform-catalog"
            scoped_catalog.mkdir()
            model_path = catalog / "vieneu-v3-turbo.json"
            model = json.loads(model_path.read_text())
            bf16 = model["precisions"]["bf16"]
            bf16["backend_platforms"]["cuda"] = ["linux-x86_64", "windows"]
            bf16["cuda_min_compute_capability_by_platform"] = {"linux-x86_64": [8, 9], "windows": [7, 5]}
            (scoped_catalog / model_path.name).write_text(json.dumps(model))
            env["MULTIMODAL_CATALOG_DIR"] = str(scoped_catalog)
            check(["run", "vieneu", "hello", "--device", "cuda:0"], 2,
                  "vieneu:bf16 requires CUDA compute capability 8.9+; cuda:0 has 7.5",
                  "try vieneu:int8 --device cpu")
            check(["run", "vieneu", "--device", "cuda:1"], 1, "vieneu-v3-turbo needs text to speak")
            # A platform default tested up to some GPU gives way to the general default on a newer one.
            model_path = catalog / "kitten-tts-2-gguf.json"
            model = json.loads(model_path.read_text())
            ternary = model["precisions"]["ternary"]
            for newest, expected in (([8, 9], "KittenTTS-2-GGUF/ternary/"), ([8, 6], "kitten-tts-2-q8_0.gguf")):
                ternary["cuda_default_max_compute_capability_by_platform"] = {"linux-x86_64": newest}
                (scoped_catalog / model_path.name).write_text(json.dumps(model))
                result = subprocess.run([binary, "pull", "kitten-tts-2-gguf", "--device", "cuda:1"],
                                        env=dict(env, MULTIMODAL_HOME=str(root / "ceiling-cache")),
                                        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
                assert expected in result.stderr, (newest, result)
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
        elif backend == "rocm":
            check(
                ["pull", "vieneu:bf16", "--device", "rocm:0"],
                2,
                "vieneu:bf16 requires ROCm GPU architecture gfx1100 or gfx1101 or gfx1102 or gfx1103 or "
                "gfx1150 or gfx1151 or gfx1200 or gfx1201; rocm:0 has gfx1030",
                "try vieneu:int8 --device cpu",
            )
            # A model for NVIDIA cards only names the card it needs, also where the device falls back to the CPU.
            # No published model is NVIDIA only on every platform, so the copy lists CUDA alone.
            nvidia = root / "nvidia-catalog"
            nvidia.mkdir()
            video = json.loads((catalog / "ltx-2.5-distilled.json").read_text())
            for precision in video["precisions"].values():
                precision["backends"] = precision["default_on"] = ["cuda"]
                precision.pop("cpu_platforms", None)
                precision.pop("backend_platforms", None)
            (nvidia / "ltx-2.5-distilled.json").write_text(json.dumps(video))
            env["MULTIMODAL_CATALOG_DIR"] = str(nvidia)
            for args in (["pull", "ltx-2.5-distilled"], ["run", "ltx-2.5-distilled", "a kite", "--device", "rocm:1"]):
                check(args, 2, "ltx-2.5-distilled needs an NVIDIA GPU", "see: multimodal show ltx-2.5-distilled")
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
        if backend in ("cuda", "rocm"):
            device = backend + ":1"
            check(["run", "vieneu", "--device", device], 1, "vieneu-v3-turbo needs text to speak")
            assert not (root / "cache" / "models").exists(), "architecture gate created a download cache"
            check(
                ["run", "ltx-2.5:q8_0", "a kite", "--device", device],
                3,
                "could not download '",
                warning="ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB free (try ltx-2.5:q4_k or --offload auto)",
            )
            # LTX streams its weights by default, so `pull` does not judge the card by the estimate.
            check(["pull", "ltx-2.5:q8_0", "--device", device], 3, "could not download '")
            # Without that setting `pull` counts the whole card: 24 GB on cuda:1, and 48 GB on the HIP stand-in.
            resident = root / "resident-catalog"
            resident.mkdir()
            video = json.loads((catalog / "ltx-2.5-dev.json").read_text())
            for precision in video["precisions"].values():
                options = precision["server_config"]["options"]
                options["dit_offload"] = options["mapped_weights"] = False
            (resident / "ltx-2.5-dev.json").write_text(json.dumps(video))
            env["MULTIMODAL_CATALOG_DIR"] = str(resident)
            check(
                ["pull", "ltx-2.5:q8_0", "--device", device],
                3,
                "could not download '",
                warning="ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB (try ltx-2.5:q4_k or --offload auto)"
                if backend == "cuda" else None,
            )
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
        if backend == "cuda":
            # MiniMax-H3 streams by default on CUDA: its 24 GB estimate says nothing about a 16 GB card. It is converted,
            # so `pull` prints the command and downloads nothing.
            result = subprocess.run([binary, "pull", "minimax-h3-image", "--device", "cuda:0"], env=env,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            assert result.returncode == 0 and "warning:" not in result.stderr, result
        if backend == "rocm":
            for device in ("rocm:2", "rocm:3"):
                check(["pull", "vieneu:bf16", "--device", device], 3, "could not download '")
        if backend == "cuda":
            check(
                ["run", "flux:bf16", "a kite", "--device", "cuda:0"],
                3,
                "could not download '",
            )
            check(
                ["run", "wan2.2-ti2v-5b", "A red kite sways over a grassy field", "--device", "cuda:0",
                 "--size", "512x320", "--set", "frames=9", "--set", "fps=24", "--set", "flow_shift=3",
                 "--steps", "20", "--seed", "42", "-o", str(root / "kite.mp4")],
                3,
                "could not download '",
                warning="wan2.2-ti2v-5b:mixed needs about 24 GB and this GPU has 16 GB free (try wan2.2-ti2v-5b:q4_k or --offload auto)",
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
