"""Exercise fatal runner diagnostics and per-runner CUDA environment using loopback fixtures."""

import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


PACK_ERROR = "kokoro pack revision  != requested f3ff3571791"
GPU_ERROR = "vieneu-cuda needs compute capability 8.0+ (bf16 tensor cores); device is 7.5"
DRIVER_ERROR = "the NVIDIA driver supports CUDA 12.4; this needs CUDA 12.8, which NVIDIA driver R570 or newer has"
COPY_ERROR = "ggml_cuda_cpy: unsupported type combination (q4_K to f32)"
VOICE_ERROR = "unsupported OmniVoice instruct items: 'a warm' (unsupported)"
REFERENCE_ERROR = "reference must be a PCM WAV longer than 5 seconds and at most 60 seconds"
REFERENCE_HINT = "use a reference between 5 and 60 seconds"


def fake_runner():
    mode = os.environ["MM_TEST_RUNNER_MODE"]
    if mode == "scratch":
        print("[error] cannot write the converted weights to the temporary folder "
              "(ED_MAPPED_SCRATCH_DIR, default /var/tmp): No space left on device", file=sys.stderr)
        print(json.dumps({"event": "start_failed", "error": "could not load model components"}), file=sys.stderr)
        return 1
    if mode == "vram":  # the load runs out of device memory; the reason stands only in the log
        print("cudaMalloc failed: out of memory", file=sys.stderr, flush=True)
        print(json.dumps({"event": "start_failed", "error": "pipeline load failed"}), file=sys.stderr, flush=True)
        return 1
    if mode in ("pack", "gpu", "driver"):
        description = f"model kokoro: mm_model_load(kokoro) failed (10 internal_error): {PACK_ERROR}"
        print(json.dumps({"event": "start_failed", "error": {"pack": description, "gpu": GPU_ERROR, "driver": DRIVER_ERROR}[mode]}),
              file=sys.stderr, flush=True)
        return 1
    if mode in ("checksum", "wrong-model"):
        error = "kokoro GGUF: SHA-256 mismatch for my.gguf" if mode == "checksum" else "GGUF lacks int32 whisper.n_vocab"
        print(json.dumps({"event": "start_failed", "error": error}), file=sys.stderr, flush=True)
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
    try:
        server = HTTPServer(("127.0.0.1", port), Runner)
    except OSError as error:  # as a real runner reports it: the command then starts one on another port
        failed = {"event": "listen_failed", "error": f"listen on 127.0.0.1:{port}: {error}"}
        print(json.dumps(failed), file=sys.stderr, flush=True)
        return 1
    print('{"event":"ready"}', flush=True)
    server.serve_forever()


@contextlib.contextmanager
def router(executable, root, env, *args):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([executable, "serve", "--port", str(port), "--device", "cuda:0", "--no-ui", *args],
                              cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline and server.poll() is None, "the router did not start"
                time.sleep(0.02)
        yield port
    finally:
        server.terminate()
        server.wait(15)


def speech(port, model):
    return urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech",
                                  json.dumps({"model": model, "input": "hello"}).encode(),
                                  {"Content-Type": "application/json"})


# FLUX.2 streams on a full card instead of failing to load, so the router unloads idle models before it starts.
def serve_and_stream(executable, root, env):
    for free, fills, steps in (
            ("24000", False, [("big", {"big"}), ("big-klein", {"big", "big-klein"})]),
            ("4096", False, [("big", {"big"}), ("big-klein", {"big-klein"}), ("big", {"big", "big-klein"})]),
            ("24000", True, [("big", {"big"}), ("big-klein", {"big-klein"})])):
        with router(executable, root, dict(env, MM_TEST_FREE_MIB=free), "--max-memory", "64GB") as port:
            for model, expected in steps:
                with contextlib.suppress(urllib.error.HTTPError):  # the runner refuses the text and stays loaded
                    urllib.request.urlopen(speech(port, model), timeout=15)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models/loaded", timeout=15) as reply:
                    loaded = {entry["id"].split(":")[0] for entry in json.load(reply)["data"]}
                assert loaded == expected, (free, model, loaded)
                if fills:  # another program takes the memory that was free when the server started
                    (root / "smi" / "nvidia-smi.full").touch()
    (root / "smi" / "nvidia-smi.full").unlink()


# An --offload that lowers the memory goes with the request to a server that was started without it.
def serve_and_offload(executable, root, env):
    with router(executable, root, env) as port:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=15).close()  # `run` finds it once it answers
        for asked, offload in (("8GB", {"device_budget_mib": 7629}), ("none", None)):
            result = subprocess.run([executable, "run", "big-klein", "hello", "--device", "cuda:0", "--offload", asked],
                                    cwd=root, env=env, text=True, capture_output=True, timeout=15, check=False)
            assert ("using    multimodal serve" in result.stderr) == bool(offload), result  # its runner refuses the text
            if offload:
                [written] = (root / "cache" / "runners").glob(f"serve-{port}-*-big-klein-f32-*.json")
                assert json.loads(written.read_text())["models"][0]["options"]["offload"] == offload
        # A request with a size that Wan2.1 cannot keep to is refused before its runner starts.
        request = speech(port, "wan")
        request.data = json.dumps({"model": "wan", "input": "hello", "offload": "8GB"}).encode()
        try:
            urllib.request.urlopen(request, timeout=15)
            raise AssertionError("a numeric offload for wan was accepted")
        except urllib.error.HTTPError as refused:
            error = json.load(refused)["error"]
            assert refused.code == 400 and error["message"] == "Wan2.1 numeric offload budgets are unavailable", error
        assert not list((root / "cache" / "runners").glob(f"serve-{port}-*-wan-f32-*.json"))
        # A dual-transformer Wan model keeps an explicit budget even above its streamed memory estimate.
        a14b = speech(port, "wan-a14b")
        a14b.data = json.dumps({"model": "wan-a14b", "input": "hello", "offload": "18GB"}).encode()
        try:
            urllib.request.urlopen(a14b, timeout=15).close()
        except urllib.error.HTTPError as rejected:
            # The fixture can run, then returns its configured voice error.
            error = json.load(rejected)["error"]
            assert rejected.code == 400 and error["message"] == VOICE_ERROR, error
        [written] = (root / "cache" / "runners").glob(f"serve-{port}-*-wan-a14b-f32-*.json")
        assert json.loads(written.read_text())["models"][0]["options"]["offload"] == {"device_budget_mib": 17166}


def serve_and_check(executable, root, env, status):
    with router(executable, root, env) as port:
        for _ in range(2):
            try:
                urllib.request.urlopen(speech(port, "big"), timeout=15)
                raise AssertionError("the request did not fail")
            except urllib.error.HTTPError as error:
                reply = json.load(error)["error"]
                assert error.code == status and "big:q8_0 needs about " in reply["hint"], (error.code, reply)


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
        manifest(catalog, "whisper-turbo", "transcription", "/v1/audio/transcriptions", ["transcribe"],
                 {"audio": {"main": True, "types": ["wav"]}}, {}, ["text"])
        manifest(catalog, "clone", "speech", "/v1/audio/speech", ["clone"],
                 {"text": {"main": True, "types": ["txt"]}, "ref_audio": {"types": ["wav"], "tasks": ["clone"]}},
                 {}, ["wav", "pcm"], stream=True)
        # Runner configurations as the catalog has them, on a GPU: the out-of-memory hint names --offload 8GB for the
        # runners where it would help, and not for the others.
        offload_runners = {
            "qwen-f32": ("qwen-image-21", {"flash_attention": True}),
            "klein": ("flux2-klein", {}),
            "z-image": ("z-image", {}),
            "flux3": ("flux-image-3", {}),
            "ltx": ("edge-ltx", {"max_vram_gb": 23.3, "dit_offload": True}),
            "wan": ("wan", {}),
            "wan-a14b": ("wan", {}),
            "qwen-q8": ("qwen-image-21", {"offload": "auto"}),
            "qwen-turbo-f32": ("qwen-image-21", {"stream_denoise_blocks": True}),
            "klein-f32": ("flux2-klein", {"stream_text": True}),
            "minimax-rocm": ("minimax-h3-image", {}),
            "ltx-metal": ("edge-ltx", {"max_vram_gb": 6.0, "dit_segment_mb": 600}),
            "wan-metal": ("edge-wan", {"max_vram_gb": 0}),
            "speech": ("multimodal", {}),
        }
        marker = "layout-version.txt"  # a pinned file: serve only loads a model whose files are here
        for model, (backend_name, options) in offload_runners.items():
            manifest(catalog, model, "speech", "/v1/audio/speech", ["tts"],
                     {"text": {"main": True, "types": ["txt"]}}, {}, ["wav"])
            path = catalog / (model + ".json")
            content = json.loads(path.read_text())
            backends = ["cpu", "cuda", "metal"] if model == "klein" else ["cpu", "cuda"]
            content["precisions"]["f32"].update(backends=backends, default_on=backends,
                                                server_config={"backend": backend_name, "options": options})
            if model == "wan-a14b":
                content["precisions"]["f32"].update(memory_gb=12, files=[marker])
                content["precisions"]["f32"]["server_config"]["assets"] = {"diffusion_low_noise": "second.gguf"}
            path.write_text(json.dumps(content))
        manifest(catalog, "qwen3-asr", "transcription", "/v1/audio/transcriptions", ["transcribe"],
                 {"audio": {"main": True, "types": ["wav"]}}, {}, ["json"])
        asr = catalog / "qwen3-asr.json"
        content = json.loads(asr.read_text())
        content["runner"] = "gguf-asr"
        content["precisions"]["f32"].update(backends=["cuda"], default_on=["cuda"])
        asr.write_text(json.dumps(content))
        manifest(catalog, "big", "speech", "/v1/audio/speech", ["tts"],
                 {"text": {"main": True, "types": ["txt"]}}, {}, ["wav"])
        big = catalog / "big.json"
        content = json.loads(big.read_text())
        release = json.loads((Path(__file__).resolve().parents[2] / "tools" / "gguf-release.json").read_text())
        weights = root / "cache" / "models" / release["repository"] / release["revision"] / marker
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"Multimodal.cpp weights layout 2: one folder per model.\n")
        content["precisions"] = {
            tag: {"backends": ["cpu", "cuda"], "default_on": ["cpu", "cuda"] if tag == "f32" else [], "files": [marker],
                  "memory_gb": gib} for tag, gib in (("f32", 8), ("f16", 6), ("q8_0", 2))}
        big.write_text(json.dumps(content))
        # A card with as much free memory as MM_TEST_FREE_MIB says, until the file `full` is there.
        smi = root / "smi" / "nvidia-smi"
        smi.parent.mkdir()
        smi.write_text('#!/bin/sh\n[ -e "$0.full" ] && MM_TEST_FREE_MIB=4096\n'
                       'case "$1" in --query-gpu=uuid,memory.free,memory.total,name) '
                       'echo "GPU-one, $MM_TEST_FREE_MIB, ${MM_TEST_TOTAL_MIB:-24576}, GPU" ;; *) exit 1 ;; esac\n')
        smi.chmod(0o700)
        (root / "input.wav").write_bytes(wav_bytes())
        runner = root / "multimodal-server"
        runner.write_bytes(b"#!/usr/bin/env python3\n" + Path(__file__).read_bytes())
        runner.chmod(0o700)
        # The test stands in for a CUDA package on any computer, so no GPU of this one answers.
        nvidia_smi = root / "nvidia-smi"
        nvidia_smi.write_bytes(b"#!/bin/sh\nexit 1\n")
        nvidia_smi.chmod(0o700)
        env = dict(os.environ, MULTIMODAL_HOME=str(root / "cache"), MULTIMODAL_RUNNER_DIR=str(root),
                   MULTIMODAL_CATALOG_DIR=str(catalog), PATH=str(root) + os.pathsep + os.environ.get("PATH", ""))

        def cli(mode, *args, quiet=("-q",), **extra):
            return subprocess.run([executable, "run", *quiet, *args], cwd=root, text=True, capture_output=True,
                                  env=dict(env, MM_TEST_RUNNER_MODE=mode, **extra), timeout=15, check=False)

        for mode, code, error, hint in [
            ("scratch", 4, "kokoro could not load: not enough disk space for temporary model weights",
             "free disk space or set ED_MAPPED_SCRATCH_DIR"),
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

        (root / "my.gguf").write_bytes(b"fixture")
        for mode, model, source, hint in [
            ("checksum", "kokoro", "hello", ".gguf.sha256"),
            ("wrong-model", "whisper-turbo", "input.wav", "Whisper Turbo GGUF"),
            ("library", "kokoro", "hello", "missing runtime library libsoxr.so.0"),
            ("vram", "kokoro", "hello", "free device memory"),
        ]:
            result = cli(mode, model, source, "--device", "cpu", "--set", "weights=my.gguf")
            assert result.returncode == 4 and hint in result.stderr.splitlines()[1], result
            assert "multimodal pull" not in result.stderr, result

        # --offload 8GB is named only where it would help, and only when the command did not set --offload.
        def hints(model, *args, device="cuda:0"):
            found = []
            for mode, code, error in (("memory", 5, "error: decode failed: out of memory"),
                                      ("vram", 4, f"error: {model} could not load: pipeline load failed: out of memory")):
                build = "metal" if device == "metal" else "cuda"
                result = cli(mode, model, "hello", "--device", device, *args, MULTIMODAL_TEST_BACKEND=build)
                lines = result.stderr.splitlines()
                assert result.returncode == code and lines[0].startswith(error), result
                found.append(lines[1])
            return found

        offload_hints = [
            "hint: free memory, choose a smaller precision, size or length, or add --offload 8GB",
            "hint: free device memory, for example by unloading idle models, choose a smaller precision, or add --offload 8GB",
        ]
        assert hints("ltx") == offload_hints, hints("ltx")
        for without in (hints("ltx", "--offload", "auto"), hints("ltx", device="cpu")):
            assert not any("--offload" in line for line in without), without
        # Klein manages streaming itself on Metal and NVIDIA, even when the catalog does not set stream_text, and FLUX.3,
        # Z-Image and Qwen Image on NVIDIA (Metal never names --offload). The fake models are not offered on ROCm.
        for model, device in (("klein", "metal"), ("klein", "cuda:0"), ("flux3", "cuda:0"), ("z-image", "cuda:0"),
                              ("qwen-f32", "cuda:0"), ("wan", "cuda:0")):
            assert hints(model, device=device) == [
                "hint: free memory, or choose a smaller precision, size or length",
                "hint: free device memory, for example by unloading idle models, or choose a smaller precision",
            ]
        for model in list(offload_runners)[6:]:
            assert not any("--offload" in line for line in hints(model)), (model, hints(model))
        # A size that a model cannot keep to is refused before anything loads. "auto" is what the others do, said once.
        for model, value, said in (("speech", "8GB", "error: speech does not support --offload"),
                                   ("flux3", "8GB", "error: flux3 does not support --offload 8GB on NVIDIA GPUs"),
                                   ("speech", "auto", "note     speech does not support --offload"),
                                   ("speech", "none", None), ("flux3", "auto", None), ("flux3", "none", None)):
            result = cli("memory", model, "hello", "--device", "cuda:0", "--offload", value, quiet=(), MULTIMODAL_TEST_BACKEND="cuda")
            assert result.returncode == (1 if value == "8GB" else 5), result
            assert [line for line in result.stderr.splitlines() if "does not support" in line] == [said] * bool(said), result
        assert "does not support" not in cli("memory", "speech", "hello", "--device", "cpu", "--offload", "auto").stderr
        # It goes only to a runner that reads it: some model plugins refuse an option they do not know.
        for model, (backend_name, _) in offload_runners.items():
            for written in (root / "cache" / "runners").glob(model + "--*.json"):
                written.unlink()
            cli("memory", model, "hello", "--device", "cuda:0", "--offload", "auto", MULTIMODAL_TEST_BACKEND="cuda")
            written = next((root / "cache" / "runners").glob(model + "--*.json"))
            options = json.loads(written.read_text())["models"][0].get("options", {})
            assert options.get("offload") == (None if backend_name == "multimodal" else "auto"), (model, options)
        native_configs = set((root / "cache" / "runners").glob("wan--*.json"))
        result = cli("memory", "wan", "hello", "--device", "cuda:0", "--offload", "8GiB",
                     MULTIMODAL_TEST_BACKEND="cuda")
        assert result.returncode == 1 and "Wan2.1 numeric offload budgets are unavailable" in result.stderr, result
        assert set((root / "cache" / "runners").glob("wan--*.json")) == native_configs
        for written in (root / "cache" / "runners").glob("wan-metal--*.json"):
            written.unlink()
        result = cli("memory", "wan-metal", "hello", "--device", "cuda:0", "--offload", "8GiB",
                     MULTIMODAL_TEST_BACKEND="cuda")
        assert result.returncode == 5, result
        edge_config = next((root / "cache" / "runners").glob("wan-metal--*.json"))
        assert json.loads(edge_config.read_text())["models"][0]["options"]["offload"] == {"device_budget_mib": 8192}
        # An out-of-memory error names the largest smaller precision that fits the free memory, if there is one.
        card = {"MULTIMODAL_TEST_BACKEND": "cuda", "PATH": str(smi.parent) + os.pathsep + env["PATH"]}
        for free, named in ((7168, "big:f16"), (6400, "big:q8_0"), (4096, "big:q8_0"), (1024, None)):
            for mode in ("memory", "vram"):
                result = cli(mode, "big", "hello", "--device", "cuda:0", MM_TEST_FREE_MIB=str(free), **card)
                hint = next(line for line in result.stderr.splitlines() if line.startswith("hint: "))
                assert (f"; {named} needs about " in hint) if named else ("should fit" not in hint), (free, result)
        # The router says the same, when the load fails and when a request does, and answers the next request.
        for mode, status in (("memory", 500), ("vram", 503)):
            serve_and_check(executable, root, dict(env, MM_TEST_RUNNER_MODE=mode, MM_TEST_FREE_MIB="4096", **card),
                            status)
        # Drama's experts go where the free memory has room: more on the CPU under 11 and 9 GiB, none from 22 GiB. A user's
        # own setting wins.
        manifest(catalog, "drama", "speech", "/v1/audio/speech", ["tts"],
                 {"text": {"main": True, "types": ["txt"]}}, {}, ["wav"])
        path = catalog / "drama.json"
        content = json.loads(path.read_text())
        content["server_model"] = "drama"
        content["precisions"]["f32"].update(backends=["cuda"], default_on=["cuda"])
        content.setdefault("params", {})["cpu_expert_layers"] = {
            "type": "int", "min": 0, "max": 40, "server": "cpu_expert_layers", "load": True}
        path.write_text(json.dumps(content))
        for free, extra, experts in ((8000, [], 40), (10240, [], 32), (11500, [], None), (23000, [], 0),
                                     (8000, ["--set", "cpu_expert_layers=12"], 12),
                                     (23000, ["--set", "cpu_expert_layers=4"], 4)):
            for written in (root / "cache" / "runners").glob("drama--*.json"):
                written.unlink()
            cli("memory", "drama", "hello", "--device", "cuda:0", *extra, MM_TEST_FREE_MIB=str(free), **card)
            written = next((root / "cache" / "runners").glob("drama--*.json"))
            options = json.loads(written.read_text())["models"][0].get("options", {})
            assert options.get("cpu_expert_layers") == experts, (free, extra, options)
        # Only a runner that reads --offload stands in for the low-memory warning.
        streamed = json.loads(big.read_text())
        for precision in streamed["precisions"].values():
            precision["server_config"] = {"backend": "z-image"}
        (catalog / "big-image.json").write_text(json.dumps(dict(streamed, id="big-image")))
        for model, warned in (("big", True), ("big-image", False)):
            result = cli("memory", model, "hello", "--device", "cuda:0", "--offload", "auto", MM_TEST_FREE_MIB="4096", **card)
            assert (f"warning: {model}:f32 needs about " in result.stderr) == warned, result
        content = json.loads(big.read_text())
        for precision in content["precisions"].values():
            precision["server_config"] = {"backend": "flux2-klein"}
        (catalog / "big-klein.json").write_text(json.dumps(dict(content, id="big-klein")))
        serve_and_stream(executable, root, dict(env, MM_TEST_RUNNER_MODE="voice", **card))
        serve_and_offload(executable, root, dict(env, MM_TEST_RUNNER_MODE="voice", MM_TEST_FREE_MIB="24000", **card))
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
