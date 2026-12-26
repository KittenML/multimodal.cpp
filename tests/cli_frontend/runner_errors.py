"""Exercise fatal runner diagnostics and per-runner CUDA environment using loopback fixtures."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


PACK_ERROR = "kokoro pack revision  != requested f3ff3571791"
GPU_ERROR = "vieneu-cuda needs compute capability 8.0+ (bf16 tensor cores); device is 7.5"
DRIVER_ERROR = "the NVIDIA driver supports CUDA 12.4; this needs CUDA 12.8, which NVIDIA driver R570 or newer has"
COPY_ERROR = "ggml_cuda_cpy: unsupported type combination (q4_K to f32)"
VOICE_ERROR = "unsupported OmniVoice instruct items: 'a warm' (unsupported)"
REFERENCE_ERROR = "reference must be a PCM WAV longer than 5 seconds and at most 60 seconds"
REFERENCE_HINT = "use a reference between 5 and 60 seconds"


def fake_runner():
    mode = os.environ["MM_TEST_RUNNER_MODE"]
    if mode == "vram":  # the load runs out of device memory; the reason stands only in the log
        print("cudaMalloc failed: out of memory", file=sys.stderr, flush=True)
        print(json.dumps({"event": "start_failed", "error": "pipeline load failed"}), file=sys.stderr, flush=True)
        return 1
    if mode in ("pack", "gpu", "driver"):
        description = f"model kokoro: mm_model_load(kokoro) failed (10 internal_error): {PACK_ERROR}"
        print(json.dumps({"event": "start_failed", "error": {"pack": description, "gpu": GPU_ERROR, "driver": DRIVER_ERROR}[mode]}),
              file=sys.stderr, flush=True)
        return 1
    if mode == "library":
        print("multimodal-server: error while loading shared libraries: libsoxr.so.0: cannot open shared object file",
              file=sys.stderr, flush=True)
        return 127
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    class Runner(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models/fake-clone":
                self.reply(200, {"sample_rate": 24000})
            else:
                self.reply(200, {"status": "ok"})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if mode == "crash":
                print("/ggml/cpy.cu:653: " + COPY_ERROR, file=sys.stderr, flush=True)
                print("libggml-base.so.1(ggml_abort+0x15b) [0x1000]", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGABRT)
            elif mode == "signal":
                os.kill(os.getpid(), signal.SIGTERM)
            elif mode == "memory":  # the reason stands only in the log, and the runner goes on
                print("cudaMalloc failed: out of memory", file=sys.stderr, flush=True)
                self.reply(500, {"error": {"message": "decode failed"}})
            elif mode == "voice":
                self.reply(400, {"error": {"message": VOICE_ERROR}})
            elif mode == "reference":
                self.reply(422, {"error": {"message": REFERENCE_ERROR, "hint": REFERENCE_HINT}})
            elif os.environ.get("GGML_CUDA_MMQ_PREC") == "q8":
                self.reply(200, {"text": "q8 was set"})
            else:
                self.reply(503, {"error": {"message": "GGML_CUDA_MMQ_PREC=q8 is required"}})

    port = int(sys.argv[sys.argv.index("--port") + 1])
    HTTPServer(("127.0.0.1", port), Runner).serve_forever()


def test(executable, backend="cpu"):
    from routes import manifest, wav_bytes

    with tempfile.TemporaryDirectory(prefix="multimodal-runner-errors-") as workspace:
        root = Path(workspace)
        catalog = root / "catalog"
        catalog.mkdir()
        for model in ("kokoro", "omnivoice"):
            manifest(catalog, model, "speech", "/v1/audio/speech", ["tts"],
                     {"text": {"main": True, "types": ["txt"]}},
                     {"instructions": {"type": "string", "flag": "--instructions"}}, ["wav"])
        manifest(catalog, "clone", "speech", "/v1/audio/speech", ["clone"],
                 {"text": {"main": True, "types": ["txt"]}, "ref_audio": {"types": ["wav"], "tasks": ["clone"]}},
                 {}, ["wav", "pcm"], stream=True)
        # A model whose runner reads --offload (its precision names an offload option, as the catalog's GPU entries do).
        manifest(catalog, "offloadable", "speech", "/v1/audio/speech", ["tts"],
                 {"text": {"main": True, "types": ["txt"]}}, {}, ["wav"])
        offloadable = catalog / "offloadable.json"
        content = json.loads(offloadable.read_text())
        content["precisions"]["f32"]["server_config"] = {"options": {"offload": "auto"}}
        offloadable.write_text(json.dumps(content))
        manifest(catalog, "qwen3-asr", "transcription", "/v1/audio/transcriptions", ["transcribe"],
                 {"audio": {"main": True, "types": ["wav"]}}, {}, ["json"])
        asr = catalog / "qwen3-asr.json"
        content = json.loads(asr.read_text())
        content["runner"] = "gguf-asr"
        content["precisions"]["f32"].update(backends=["cuda"], default_on=["cuda"])
        asr.write_text(json.dumps(content))
        (root / "input.wav").write_bytes(wav_bytes())
        runner = root / "multimodal-server"
        runner.write_bytes(b"#!/usr/bin/env python3\n" + Path(__file__).read_bytes())
        runner.chmod(0o700)
        env = dict(os.environ, MULTIMODAL_HOME=str(root / "cache"), MULTIMODAL_RUNNER_DIR=str(root),
                   MULTIMODAL_CATALOG_DIR=str(catalog))

        def cli(mode, *args):
            return subprocess.run([executable, "run", "-q", *args], cwd=root, text=True, capture_output=True,
                                  env=dict(env, MM_TEST_RUNNER_MODE=mode), timeout=15, check=False)

        for mode, code, error, hint in [
            ("pack", 4, "kokoro could not load: " + PACK_ERROR, "catalog revision with multimodal pull kokoro"),
            ("library", 4, "kokoro could not load: multimodal-server: error while loading shared libraries: libsoxr.so.0",
             "missing runtime library libsoxr.so.0"),
            ("gpu", 4, "kokoro could not load: " + GPU_ERROR, "GPU architecture supported by this model"),
            ("driver", 4, "kokoro could not load: " + DRIVER_ERROR, "Run on: Processor in Settings, or add --device cpu"),
            ("crash", 5, "kokoro generation failed: /ggml/cpy.cu:653: " + COPY_ERROR, "crashed while converting weight tensors"),
            ("signal", 5, "kokoro generation failed: runner exited before completing inference (signal 15)",
             "the runner crashed (signal 15)"),
            ("memory", 5, "decode failed: out of memory", "choose a smaller precision, size or length"),
        ]:
            result = cli(mode, "kokoro", "hello", "--device", "cpu")
            lines = result.stderr.splitlines()
            assert result.returncode == code and not result.stdout, result
            assert lines[0].startswith("error: " + error), result.stderr
            assert lines[1].startswith("hint: ") and hint in lines[1], result.stderr
            assert "check the request" not in result.stderr and "[0x1000]" not in result.stderr, result.stderr
            assert lines[-1].startswith("runner log: "), result.stderr

        # --offload auto is named only for a model whose runner reads it, and only when the command did not set it.
        memory = cli("memory", "offloadable", "hello", "--device", "cpu")
        assert memory.returncode == 5 and memory.stderr.splitlines()[0].startswith("error: decode failed: out of memory"), memory
        assert memory.stderr.splitlines()[1] == "hint: free memory, or choose a smaller precision, size or length, or add --offload auto", memory.stderr
        given = cli("memory", "offloadable", "hello", "--device", "cpu", "--offload", "auto")
        assert given.returncode == 5 and "--offload" not in given.stderr.splitlines()[1], given.stderr
        plain = cli("memory", "kokoro", "hello", "--device", "cpu")
        assert "--offload" not in plain.stderr.splitlines()[1], plain.stderr
        load = cli("vram", "offloadable", "hello", "--device", "cpu")
        assert load.returncode == 4 and load.stderr.splitlines()[:2] == [
            "error: offloadable could not load: pipeline load failed: out of memory",
            "hint: free device memory, for example by unloading idle models, choose a smaller precision, or add --offload auto",
        ], load.stderr
        load_plain = cli("vram", "kokoro", "hello", "--device", "cpu")
        assert load_plain.returncode == 4 and "--offload" not in load_plain.stderr.splitlines()[1], load_plain.stderr
        design = cli("voice", "omnivoice", "hello", "--instructions", "A warm voice.", "--device", "cpu")
        assert design.returncode == 1 and not design.stdout, design
        assert design.stderr.splitlines()[:2] == [
            "error: " + VOICE_ERROR,
            "hint: use comma-separated voice attributes such as female, young adult, moderate pitch, british accent",
        ], design.stderr
        clone = cli("reference", "clone", "hello", "--in", "ref_audio=input.wav", "--stream", "-o", "clone.pcm",
                    "--device", "cpu")
        assert clone.returncode == 1 and not clone.stdout and not (root / "clone.pcm").exists(), clone
        assert clone.stderr.splitlines()[:2] == ["error: " + REFERENCE_ERROR, "hint: " + REFERENCE_HINT], clone.stderr
        if backend == "cuda":
            asr_result = cli("mmq", "qwen3-asr", "input.wav", "--device", "cuda:0", "--json")
            assert asr_result.returncode == 0 and not asr_result.stderr, asr_result
            assert json.loads(asr_result.stdout)["text"] == "q8 was set", asr_result.stdout
        print("Runner failure diagnostics, and HTTP 400/422 input errors passed")


if __name__ == "__main__":
    if "--port" in sys.argv:
        sys.exit(fake_runner())
    test(str(Path(sys.argv[1]).resolve()), *sys.argv[2:])
