"""Windows: `pull` joins the pieces of a large file with large reads, not 4 KB at a time."""

import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread


def main(executable):
    root = Path(__file__).resolve().parents[2]
    release = json.loads((root / "tools/gguf-release.json").read_text(encoding="utf-8"))
    asset = "VieNeu-TTS-v3-Turbo-GGUF/perth.gguf"
    size, first = release["sizes"][asset], 1 << 20

    class Nothing(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Nothing) as server, TemporaryDirectory() as tmp:
        Thread(target=server.serve_forever, daemon=True).start()
        catalog = Path(tmp) / "catalog"
        catalog.mkdir()
        manifest = json.loads(
            (root / "tests/cli_frontend/catalog/qwen3-tts-custom.json").read_text(encoding="utf-8"))
        manifest.update(id="fixture-one", aliases=[])
        manifest["precisions"]["q8_0"]["files"] = [asset]
        (catalog / "fixture-one.json").write_text(json.dumps(manifest), encoding="utf-8")
        # All pieces are here, with the wrong bytes: `pull` joins them, refuses the file and asks for it again.
        part = Path(tmp) / "models" / release["repository"] / release["revision"] / f"{asset}.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(bytes(first))
        part.with_name(f"{part.name}.{first}").write_bytes(bytes(size - first))
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env.update(MULTIMODAL_HOME=tmp, MULTIMODAL_CATALOG_DIR=str(catalog),
                   HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}")
        pull = subprocess.Popen([executable, "pull", "fixture-one"], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        _, error = pull.communicate(timeout=60)
        assert pull.returncode == 3 and "HTTP 404" in error, (pull.returncode, error)
        assert not list(part.parent.glob("*.part*")), "the pieces were not joined"
        counts = (ctypes.c_uint64 * 6)()  # IO_COUNTERS: reads, writes, others, then the bytes of each
        assert ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(pull._handle)), counts)
        reads, read = counts[0], counts[3]
        server.shutdown()
    assert read > size and reads < (size - first) // 8192, f"{reads} reads for {read} bytes"
    print(f"{reads} reads for {read} bytes")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
