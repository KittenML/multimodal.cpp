import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError, wait
from contextlib import ExitStack, closing, contextmanager, suppress
from email.parser import BytesParser
from email.policy import default as email_policy
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import zlib

# An HTTPServer looks up its own name as it binds, which takes 35 s on some Macs; the stand-ins need no name.
socket.getfqdn = lambda name="": name


SPEECH = "/v1/audio/speech"
ASR = "/v1/audio/transcriptions"
CLIPS = "/v1/clips"
IMAGES = "/v1/images/generations"
EDITS = "/v1/images/edits"
VOICE = "qwen3-tts-custom"
RUNNERS = {VOICE: "fake-tts", "whisper": "fake-asr", "ltx": "fake-video", "flux": "fake-image"}
WEIGHTS = {
    VOICE: "Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-talker-q8_0.gguf",
    "whisper": "Whisper-Large-v3-Turbo-GGUF/whisper-large-v3-turbo-q8_0.gguf",
    "ltx": "LTX-2.5-GGUF/ltx-2.5-22b-dev-q8_0.gguf",
    "flux": "FLUX.3-Image-Klein-GGUF/flux-3-image-klein-q8_0.gguf",
}
WHISPER_FILE = "Whisper-Large-v3-Turbo-GGUF/whisper-large-v3-turbo-{}.gguf"
REAL_CATALOG = Path(__file__).parents[2] / "models/catalog"
SPEAKERS = ("wespeaker-resnet34-lm", "nemotron-3-diarization")  # they answer with speakers, not with words
PREVIEW_VIDEOS = ("wan2.2-ti2v-5b", "ltx-2.5-dev", "ltx-2.5-distilled")
PREVIEW_MODELS = ("flux-2-klein-4b", "flux-3-image-klein", "z-image-turbo", "qwen-image-2.1", "qwen-image-2.1-turbo")
FIXTURES = (
    (VOICE, ["test-voice"], "speech", SPEECH, ["tts", "clone"], "text"),
    ("whisper", [], "transcription", ASR, ["transcribe", "translate"], "audio"),
    ("ltx", [], "video", CLIPS, ["t2v", "i2v", "e2v", "flf2v", "a2v"], "prompt"),
    ("flux", [], "image", IMAGES, ["t2i", "i2i"], "prompt"),
)


def write_manifests(catalog):
    catalog.mkdir()
    for model, aliases, kind, route, tasks, main in FIXTURES:
        params = {}
        inputs = {main: {"types": ["wav" if main == "audio" else "txt"], "main": True}}
        if kind == "speech":
            params["voice"] = {"type": "enum", "values": ["lee", "mia"], "server": "voice"}
            params["ref_text"] = {"type": "string", "server": "reference_text"}
            inputs["ref_audio"] = {"types": ["wav"], "tasks": ["clone"]}
        if kind == "transcription":
            params["lanes"] = {"type": "int", "min": 1, "max": 8, "server": "lanes", "load": True}
        if kind == "video":
            inputs.update({
                "image": {"types": ["png"], "tasks": ["i2v", "flf2v", "a2v"], "required_on": ["i2v", "flf2v"]},
                "end_image": {"types": ["png"], "tasks": ["e2v", "flf2v", "a2v"], "required_on": ["e2v", "flf2v"]},
                "audio": {"types": ["wav"], "tasks": ["a2v"], "required": True, "server": "audio_reference"},
            })
            params["frames"] = {"type": "int", "min": 1, "max": 625, "step": 8, "server": "num_frames"}
            params["audio"] = {"type": "bool", "server": "audio"}
        if kind == "image":
            inputs["image"] = {"types": ["png"], "tasks": ["i2i"], "required_on": ["i2i"]}
            params["output_resolution"] = {"type": "int", "server": "output_resolution"}
            params["pack"] = {"type": "enum", "values": ["on", "off"], "server": "pack_weights", "load": True}
        manifest = {
            "schema": "multimodal.model.v1",
            "id": model,
            "aliases": aliases,
            "name": "Qwen3-TTS 12Hz CustomVoice" if model == VOICE else model,
            "kind": kind,
            "runner": RUNNERS[model],
            "server_model": RUNNERS[model],
            "license": "MIT",
            "license_url": "https://opensource.org/license/mit",
            "gated": False,
            "tasks": tasks,
            "inputs": inputs,
            "params": params,
            "outputs": {"formats": ["wav", "pcm"] if kind == "speech" else ["json"], "stream": True},
            "route": route,
            "precisions": {
                "q8_0": {
                    "aliases": [f"{model}-old"],
                    "backends": ["cpu"],
                    "default_on": ["cpu"],
                    "files": [WEIGHTS[model]],
                    "memory_gb": 3 if kind == "video" else 1,
                    "memory_by_backend": {"cpu": {"memory_gb": 1e9 / 2**30, "memory_gb_source": "estimate"}},
                    "server_config": {"kind": kind},
                },
            },
            "features": {"stream": "now"},
        }
        if kind == "speech":
            manifest["outputs"]["sample_rate"] = 24000  # the page plays what it gets at this rate
        if kind == "video":
            manifest["outputs"] = {"formats": ["mp4"], "default": "mp4", "stream": False}
            manifest["features"]["stream"] = "future"
        if kind == "image":
            manifest["outputs"] = {"formats": ["png"], "default": "png", "stream": False}
            manifest["features"]["stream"] = "future"
        if model == "whisper":
            for field in ("memory_gb", "memory_by_backend"):
                del manifest["precisions"]["q8_0"][field]
            manifest["precisions"]["whole"] = {**manifest["precisions"]["q8_0"], "aliases": [], "default_on": [], "stream": False}
        if model == "ltx":
            manifest["precisions"]["q8_0"]["runner_env"] = {"ED_LTX_KEEP_LOADED": "1"}
            manifest["precisions"]["q8_0"]["memory_by_backend"]["cpu"]["minimum_gb"] = 5e8 / 2**30
        (catalog / f"{model}.json").write_text(json.dumps(manifest), encoding="utf-8")


class Mirror(ThreadingHTTPServer):
    """A weights host with one small pinned file. A stalled transfer stops after 19 bytes until `flow` is set."""

    asset = "layout-version.txt"
    payload = b"Multimodal.cpp weights layout 2: one folder per model.\n"
    daemon_threads = True

    def __init__(self, release, port=0):
        super().__init__(("127.0.0.1", port), self.Handler)
        assert hashlib.sha256(self.payload).hexdigest() == release["sha256"][self.asset]
        assert len(self.payload) == release["sizes"][self.asset]
        self.flow = threading.Event()
        self.status = 200
        self.reason = self.location = None
        self.ranges = []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            mirror = self.server
            asked = self.headers.get("Range")
            mirror.ranges.append(asked)
            start = int(asked[6:].split("-")[0]) if asked else 0
            body = mirror.payload[start:] if mirror.status == 200 else b""
            self.send_response(206 if start and body else mirror.status, mirror.reason)
            if mirror.location:
                self.send_header("Location", mirror.location)
            self.send_header("Content-Length", str(len(body)))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(mirror.payload) - 1}/{len(mirror.payload)}")
            self.end_headers()
            try:
                if not mirror.flow.is_set():
                    if not start:
                        self.wfile.write(body[:19])
                        self.wfile.flush()
                        body = body[19:]
                    mirror.flow.wait(15)
                self.wfile.write(body)
            except OSError:
                pass  # the client cancelled


class Router:
    def __init__(self, cli, runner, release, state, args, missing=(), crash="", pressure="", queue_limit=None, server_config=None,
                 configured="flux", mirror=False, gpus=False, old_card=False, driver=None, card_mib=None, video_gb=None,
                 preview_fixture=False, text_encoder=False, copy_only=False, upscaler=False, sized=False, params=None, shipped_media=False, needs=None,
                 mac=False, unlisted=False,
                 short_card=False, whisper_weights=False, visible=None,
                 converted_voice=None, earlier_voice=False, without_runners=(), several=False, virtual_mac=False, one_copies=False,
                 real=(), larger=None, two_precisions=False, streams=False, self_checked=False, no_invites=False,
                 turbo=False, nvidia_card=False):
        self.cli = cli
        self.release = release
        self.state = state
        self.catalog = state / "catalog"
        self.home = state / "home"
        self.files = self.home / "models" / release["repository"] / release["revision"]
        self.files.mkdir(parents=True)
        write_manifests(self.catalog)
        for name in real:  # a model of the real catalog, with everything it offers, on a stand-in engine
            manifest = json.loads((REAL_CATALOG / f"{name}.json").read_text(encoding="utf-8"))
            like = {"speech": VOICE, "transcription": "whisper", "image": "flux", "upscale": "flux", "video": "ltx", "music": VOICE}[manifest["kind"]]
            stand_in = json.loads((self.catalog / f"{like}.json").read_text())
            if name == "sano":
                manifest.update(runner=stand_in["runner"], server_model=stand_in["server_model"])
                (self.catalog / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
                continue
            precision = {**stand_in["precisions"]["q8_0"], "aliases": [], "source": "hf"}
            if gpus:
                precision.update(backends=["cpu", "cuda"], default_on=["cpu", "cuda"])
            manifest.pop("convert_command", None)
            precisions = {"q8_0": precision}
            if name == "kokoro":  # the one with the Japanese voices
                precisions["f32-multilingual"] = {**precision, "default_on": []}
            manifest.update(aliases=[], runner=stand_in["runner"], precisions=precisions, text_encoders={}, source="hf",
                            server_model=f"fake-speakers-{name}" if name in SPEAKERS else stand_in["server_model"])
            (self.catalog / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
        if one_copies:  # a model whose usual precision copies no voice, and which needs the words of a short recording
            manifest = json.loads((self.catalog / f"{VOICE}.json").read_text())
            manifest.update(id="picky", name="Picky", aliases=[])
            manifest["inputs"]["ref_audio"].update(server="reference_audio_b64", required=True, precisions=["q8_0"],
                                                   min_seconds=1, max_seconds=30, needs_words=True)
            usual = {**manifest["precisions"]["q8_0"], "aliases": []}
            manifest["precisions"] = {"fast": usual, "q8_0": {**usual, "default_on": []}}
            (self.catalog / "picky.json").write_text(json.dumps(manifest))
        if whisper_weights:
            path = self.catalog / "whisper.json"
            manifest = json.loads(path.read_text())
            path.unlink()
            manifest.update(id="whisper-turbo", aliases=["whisper"])
            precision = manifest["precisions"]["q8_0"]
            precision["server_config"].update(pack="$file:" + WEIGHTS["whisper"], revision="pinned", quant="q8_0", dtype="q8_0w+fp32")
            (self.catalog / "whisper-turbo.json").write_text(json.dumps(manifest))
            manifest.update(id="other-asr", aliases=[])
            precision["aliases"] = []
            (self.catalog / "other-asr.json").write_text(json.dumps(manifest))
        if converted_voice:
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["q8_0"].update(
                source="convert", convert_command="prepare",
                backends=converted_voice, default_on=converted_voice,
                server_config={"pack": "$file:gpu.bin", "$backend": {"cpu": {"pack": "$file:cpu.bin"}}})
            path.write_text(json.dumps(manifest))
            pack = self.home / "converted" / VOICE / "q8_0"
            pack.mkdir(parents=True)
            (pack / "gpu.bin").write_bytes(b"weights")
            if "cpu" not in converted_voice:
                (pack / "cpu.bin").write_bytes(b"weights")
        if earlier_voice:  # its files are published, and a pack that was converted before that is here
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            usual = manifest["precisions"]["q8_0"]
            manifest["precisions"] = {"q8_0": {**usual, "default_on": [], "converted_config": {"pack": "$file:earlier.bin"}},
                                      "f32": {**usual, "aliases": [], "files": [WHISPER_FILE.format("f32")]}}  # larger, not downloaded
            path.write_text(json.dumps(manifest))
            pack = self.home / "converted" / VOICE / "q8_0"
            pack.mkdir(parents=True)
            (pack / "earlier.bin").write_bytes(b"weights")
        if two_precisions:  # each model's usual precision is too large for any computer, and a small second one is not
            for name in (VOICE, "whisper", "flux", "ltx"):
                path = self.catalog / f"{name}.json"
                manifest = json.loads(path.read_text())
                usual = manifest["precisions"]["q8_0"]
                usual.update(memory_gb=1e6, memory_by_backend={})
                manifest["precisions"] = {"q8_0": usual, "q4_k": {**usual, "aliases": [], "default_on": [],
                                                                  "files": [Mirror.asset], "memory_gb": 0.1}}
                path.write_text(json.dumps(manifest))
        if sized:  # the page reads dimensions for both pictures and clips
            for name in ("flux", "ltx"):
                path = self.catalog / f"{name}.json"
                manifest = json.loads(path.read_text())
                for side in ("width", "height"):
                    manifest["params"][side] = {"type": "int", "default": 1024, "min": 256, "max": 2048, "step": 16}
                manifest["params"]["seed"] = {"type": "int"}
                if name == "ltx":
                    manifest["params"]["frames"]["default"] = 49
                    manifest["params"]["fps"] = {"type": "int", "default": 24, "min": 1, "max": 60}
                path.write_text(json.dumps(manifest))
        if copy_only:  # the speech model speaks only as the voice it is given, so the page offers its recorder
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            manifest["tasks"] = ["clone"]
            manifest["inputs"]["ref_audio"]["server"] = "reference_audio_b64"
            del manifest["params"]["voice"]
            path.write_text(json.dumps(manifest))
        if preview_fixture:
            # Exercise the production model gate while reusing the fake image runner and pinned fixture.
            for model in PREVIEW_MODELS:
                preview_model = json.loads((self.catalog / "flux.json").read_text())
                preview_model["precisions"]["q8_0"]["aliases"] = []
                preview_model["inputs"]["image"]["max_items"] = 10
                preview_model.update(id=model, name=model, server_model=model, aliases=[])
                if model == "flux-2-klein-4b":
                    preview_model["inputs"]["mask"] = {"types": ["png"], "tasks": ["i2i"]}
                (self.catalog / f"{model}.json").write_text(json.dumps(preview_model), encoding="utf-8")
            video = json.loads((self.catalog / "ltx.json").read_text())
            video["precisions"]["q8_0"]["aliases"] = []
            for model in PREVIEW_VIDEOS:
                video.update(id=model, name=model, server_model=model, aliases=[])
                (self.catalog / f"{model}.json").write_text(json.dumps(video), encoding="utf-8")
        if shipped_media:  # the media models with their own places and settings, on the fake runners
            for model in (*PREVIEW_MODELS, "ideogram-4.6-dev", "minimax-h3-image", *PREVIEW_VIDEOS):
                shipped = json.loads((Path(__file__).parents[2] / f"models/catalog/{model}.json").read_text(encoding="utf-8"))
                manifest = json.loads((self.catalog / ("ltx.json" if shipped["kind"] == "video" else "flux.json")).read_text())
                manifest["precisions"]["q8_0"].update(aliases=[], files=[Mirror.asset])  # small enough to be there whole, for the terminal
                (self.files / Mirror.asset).write_bytes(Mirror.payload)
                manifest.update({key: shipped[key] for key in ("id", "name", "tasks", "inputs", "params")}, server_model=model, aliases=[])
                (self.catalog / f"{model}.json").write_text(json.dumps(manifest), encoding="utf-8")
        if text_encoder:
            path = self.catalog / "flux.json"
            manifest = json.loads(path.read_text())
            base = "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-bf16.gguf"
            compact = "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf"
            manifest["text_encoders"] = {"bf16": {"file": base, "memory_gb": 7.5},
                                         "q4_k": {"file": compact, "memory_gb": 2.6}}
            manifest["precisions"]["q8_0"]["files"].append(base)
            manifest["precisions"]["q8_0"]["server_config"]["assets"] = {
                "text": "$file:" + base, "tokenizer": "$file:" + base}
            path.write_text(json.dumps(manifest))
            for asset in (base, compact):
                file = self.files / asset
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"fake GGUF")
        if upscaler:  # the fake image runner as an upscaler with two places
            model = json.loads((self.catalog / "flux.json").read_text())
            model.update(id="upscaler", name="upscaler", kind="upscale", route="/v1/images/upscale", aliases=[])
            model["precisions"]["q8_0"].update(aliases=[])
            model["precisions"]["q8_0"]["server_config"] = {"kind": "image", "cpu_max_inflight": 2}
            (self.catalog / "upscaler.json").write_text(json.dumps(model), encoding="utf-8")
        if queue_limit is not None:
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["second"] = {**manifest["precisions"]["q8_0"], "aliases": [], "default_on": []}
            path.write_text(json.dumps(manifest))
        if server_config is not None:
            path = self.catalog / f"{configured}.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["q8_0"]["server_config"].update(server_config)
            if needs is not None:  # its memory in GiB. 0: nobody measured it
                manifest["precisions"]["q8_0"].update(memory_gb=needs, memory_by_backend={})
                if not needs:
                    del manifest["precisions"]["q8_0"]["memory_gb"]
            manifest["params"].update(params or {})
            path.write_text(json.dumps(manifest))
        if video_gb is not None:
            path = self.catalog / "ltx.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["q8_0"]["memory_by_backend"]["cpu"]["memory_gb"] = video_gb * 1e9 / 2**30
            path.write_text(json.dumps(manifest))
        if unlisted:  # the image model without a memory figure
            path = self.catalog / "flux.json"
            manifest = json.loads(path.read_text())
            for field in ("memory_gb", "memory_by_backend"):
                del manifest["precisions"]["q8_0"][field]
            path.write_text(json.dumps(manifest))
        if gpus:  # the speech model runs on both, transcription on the processor only, and flux's runner is not installed
            for model, change in ((VOICE, {"backends": ["cpu", "cuda"], "default_on": ["cpu", "cuda"],
                                           "server_config": {"kind": "speech", "max_inflight": 4}}),
                                  ("flux", {"backends": ["cpu", "cuda"], "runner": "not-installed"})):
                path = self.catalog / f"{model}.json"
                manifest = json.loads(path.read_text())
                manifest["precisions"]["q8_0"].update(change)
                path.write_text(json.dumps(manifest))
            path = self.catalog / f"{VOICE}.json"  # and a precision that neither card is new enough for
            manifest = json.loads(path.read_text())
            manifest["precisions"]["newer"] = {**manifest["precisions"]["q8_0"], "aliases": [], "backends": ["cuda"],
                                               "default_on": [], "cuda_min_compute_capability": [9, 0]}
            path.write_text(json.dumps(manifest))
            path = self.catalog / "ltx.json"  # and a video model that can change a part of a video on a card
            manifest = json.loads(path.read_text())
            manifest["tasks"].append("retake")
            manifest["inputs"]["video"] = {"types": ["mp4"], "tasks": ["retake"], "required_on": ["retake"], "server": "video_reference"}
            manifest["params"].update({name: {"type": "float", "min": 0, "max": 3600, "server": name} for name in ("retake_start_time", "retake_end_time")},
                                      seed={"type": "int", "min": -1, "server": "seed"},
                                      **{name: {"type": "bool", "server": name} for name in ("retake_video", "retake_audio", "retake_keep_source")})
            manifest["precisions"]["card"] = {**manifest["precisions"]["q8_0"], "aliases": [], "backends": ["cuda"], "default_on": ["cuda"]}
            path.write_text(json.dumps(manifest))
        if turbo:  # the speech model runs as Turbo does: by a ggml plugin on the processor, and natively on a GPU
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            manifest["server_model"] = "chatterbox-turbo"
            config = manifest["precisions"]["q8_0"].setdefault("server_config", {})
            config.update(plugin="chatterbox-turbo-ggml", **{"$backend": {"cuda": {"plugin": None}}})
            path.write_text(json.dumps(manifest))
        for model in (VOICE, "flux") if mac else (VOICE,) if virtual_mac else ():  # they run on Metal and on the processor
            path = self.catalog / f"{model}.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["q8_0"].update(backends=["cpu", "metal"], default_on=["cpu", "metal"])
            path.write_text(json.dumps(manifest))
        if streams:  # the image model on a card, with a runner that reads "offload", and a file that `run` can check
            path = self.catalog / "flux.json"
            manifest = json.loads(path.read_text())
            manifest["precisions"]["q8_0"].update(
                default_on=["cpu", "cuda"], runner=RUNNERS["flux"], files=[Mirror.asset],
                server_config={"kind": "image", "backend": "flux2-klein" if streams is True else streams},
                memory_by_backend={"cuda": {"memory_gb": 12, "memory_gb_source": "measured"}})
            path.write_text(json.dumps(manifest))
            if "flux" not in missing:
                (self.files / Mirror.asset).write_bytes(Mirror.payload)
        if old_card:  # the speech model with a precision for the processor, and one for cards newer than these two
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            usual = manifest["precisions"]["q8_0"]
            manifest["precisions"] = {
                "q8_0": {**usual, "backends": ["cuda"], "default_on": ["cuda"], "cuda_min_compute_capability": [9, 0]},
                "small": {**usual, "aliases": [], "backends": ["cpu"], "default_on": ["cpu"]}}
            # More memory than any computer has, so the server does not move the model to the processor by itself.
            manifest["precisions"]["small"].update(memory_gb=1e6, memory_by_backend={})
            path.write_text(json.dumps(manifest))
        if driver:  # KittenTTS 2's two precisions: q8_0 anywhere, and the default on a new enough card of the Linux package
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            usual = manifest["precisions"]["q8_0"]
            manifest["params"]["voice"].update(values=["Bruno"], default="Bruno")
            manifest["precisions"] = {
                "q8_0": {**usual, "backends": ["cpu", "cuda"], "default_on": ["cpu", "cuda"], "voices": ["Bruno", "Otis"]},
                "ternary": {**usual, "aliases": [], "backends": ["cuda"], "default_on": ["cuda"],
                            "voices": ["Bruno", "Willow"], "cuda_min_compute_capability": [7, 5],
                            "backend_platforms": {"cuda": ["linux-x86_64"]}}}
            path.write_text(json.dumps(manifest))
        if short_card:  # both models' precision is one that a card short of memory leaves to the processor
            for model in (VOICE, "whisper"):
                path = self.catalog / f"{model}.json"
                manifest = json.loads(path.read_text())
                manifest["precisions"]["q8_0"].update(
                    backends=["cpu", "cuda"], default_on=["cpu", "cuda"], cpu_if_gpu_memory_short=["linux-x86_64"],
                    memory_by_backend={backend: {"memory_gb": gb, "memory_gb_source": "measured"}
                                       for backend, gb in (("cpu", 1), ("cuda", 2))})
                path.write_text(json.dumps(manifest))
        if mirror:
            self.mirror = Mirror(release)
            for model in (VOICE, "whisper", *(name for name in real if name in (*SETUP_MODELS, "omnivoice"))):
                path = self.catalog / f"{model}.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                for precision in manifest["precisions"].values():
                    precision["files"] = [Mirror.asset]
                    precision.setdefault("memory_gb", 1)  # the setup screen needs a figure to say that a model fits
                path.write_text(json.dumps(manifest))
        if self_checked:  # the image model's engine does not check its file itself
            path = self.catalog / "flux.json"
            manifest = json.loads(path.read_text())
            precision = manifest["precisions"]["q8_0"]
            precision["files"] = [Mirror.asset]
            precision["server_config"]["options"] = {"verify_sha256": False}
            path.write_text(json.dumps(manifest))
            (self.files / Mirror.asset).write_bytes(Mirror.payload)
        if larger is not None:  # a precision whose files are larger than the default's, listed with less memory
            path = self.catalog / f"{VOICE}.json"
            manifest = json.loads(path.read_text())
            usual = manifest["precisions"]["q8_0"]
            peak = lambda gb, source="measured": {"cuda": {"memory_gb": gb, "memory_gb_source": source}}
            usual["memory_by_backend"] = peak(larger.get("needs", 4))
            config = {**usual["server_config"],
                      "options": {**usual["server_config"].get("options", {}), **larger.get("options", {})}}
            manifest["precisions"]["f32"] = {**usual, "aliases": [], "default_on": [],
                                             "memory_by_backend": peak(3, larger.get("source", "estimate")),
                                             "files": [WHISPER_FILE.format("f32")], "server_config": config}
            path.write_text(json.dumps(manifest))
        if several:  # precisions with files of their own, of which only the image model's q8_0 is downloaded
            path = self.catalog / "whisper.json"
            manifest = json.loads(path.read_text())
            usual, everywhere = {**manifest["precisions"]["q8_0"], "aliases": []}, ["cpu", "cuda", "metal"]
            manifest["params"]["diarizer"] = {"type": "enum", "values": ["speakers"], "server": "speaker_turns"}
            manifest["precisions"] = {tag: {**usual, "backends": where, "default_on": default, "files": [file]}
                                      for tag, where, default, file in (
                ("f16", everywhere, everywhere, WHISPER_FILE.format("f16")),
                ("f32", ["cuda", "metal"], [], WHISPER_FILE.format("f32")),
                ("nvfp4", everywhere, [], "whisper.gguf"),
                ("q4_k", everywhere, [], Mirror.asset),  # a real file, which `run` checks before it uses it
                ("q8_0", everywhere, [], WHISPER_FILE.format("q8_0")))}
            # Converted on this computer, so no download size says whether it is larger than the default.
            manifest["precisions"]["nvfp4"].update(source="convert", convert_command="convert")
            path.write_text(json.dumps(manifest))
            (self.catalog / "speakers.json").write_text(json.dumps({**manifest, "id": "speakers"}))
            path = self.catalog / "flux.json"
            manifest = json.loads(path.read_text())
            usual = manifest["precisions"]["q8_0"]
            usual["runner"] = RUNNERS["flux"]
            manifest["precisions"]["bf16"] = {**usual, "aliases": [], "files": [
                WEIGHTS["flux"].replace("q8_0", "bf16"), *usual["files"][1:]]}
            usual["default_on"] = []
            path.write_text(json.dumps(manifest))
        for model in RUNNERS:
            if model not in missing:
                self.pull_fixture(model)
        runners = state / "runners"
        for family in RUNNERS.values():
            if family in without_runners:
                continue
            target = runners / family / ("multimodal-server" + runner.suffix)
            target.parent.mkdir(parents=True)
            shutil.copy2(runner, target)
        env = dict(
            os.environ,
            MULTIMODAL_HOME=str(self.home),
            MULTIMODAL_CATALOG_DIR=str(self.catalog),
            MULTIMODAL_RUNNER_DIR=str(runners),
            MM_SERVE_TEST_STATE=str(self.state),
            MM_SERVE_TEST_CRASH=crash,
            MM_SERVE_TEST_PRESSURE=pressure,
        )
        for name in ("MULTIMODAL_CLOUD_URL", "MULTIMODAL_CLOUD_WAITLIST"):
            env.pop(name, None)  # as a user starts it, unless a check gives an address
        if no_invites:
            env["MULTIMODAL_CLOUD_WAITLIST"] = "0"
        if "MM_SERVE_TEST_CLOUD" in os.environ:
            env["MULTIMODAL_CLOUD_URL"] = os.environ["MM_SERVE_TEST_CLOUD"]
        if queue_limit is not None:
            env["MULTIMODAL_TEST_QUEUE_LIMIT"] = str(queue_limit)
        if mac:
            env["MULTIMODAL_TEST_BACKEND"] = "metal"
        if gpus or driver or short_card:  # a test build stands in for the CUDA package, and a script for nvidia-smi
            smi = state / "bin" / "nvidia-smi"
            smi.parent.mkdir()
            smi.write_text(f"#!{sys.executable}\n" + (HELD_SMI if short_card else driver or STAND_IN_SMI))
            smi.chmod(0o700)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env.update(MULTIMODAL_TEST_BACKEND="cuda", PATH=str(smi.parent) + os.pathsep + env["PATH"])
        if virtual_mac:  # a test build stands in for the Metal package on a virtual machine's GPU
            env.update(MULTIMODAL_TEST_BACKEND="metal", MULTIMODAL_TEST_VIRTUAL_GPU="1")
        if gpus:  # a computer with two unlike cards, where CUDA counts the card in the second slot first
            env["MULTIMODAL_TEST_CUDA_ORDER"] = "GPU-fast,GPU-slow"
            if card_mib:  # both cards with this much memory
                env["MM_SERVE_TEST_CARD_MIB"] = str(card_mib)
        if visible:  # a list of cards, and those that CUDA then counts
            env["CUDA_VISIBLE_DEVICES"], env["MULTIMODAL_TEST_CUDA_ORDER"] = visible
        if driver or short_card:
            env["MULTIMODAL_TEST_PLATFORM"] = "linux-x86_64"
        if driver:  # one that fails or does not answer; HELD_SMI answers, however long a busy computer takes to start it
            env["MULTIMODAL_TEST_DRIVER_WAIT_MS"] = "1000"
        if nvidia_card:  # an NVIDIA card on the bus with its driver loaded, as gpu_note() looks for one
            device = state / "system/sys/bus/pci/devices/0000:01:00.0"
            loaded = state / "system/proc/driver/nvidia/version"
            device.mkdir(parents=True)
            loaded.parent.mkdir(parents=True)
            (device / "vendor").write_text("0x10de\n")
            (device / "class").write_text("0x030000\n")
            loaded.write_text("NVRM\n")
            env["MULTIMODAL_SYSTEM_ROOT"] = str(state / "system")
        if mirror:
            env = {k: v for k, v in env.items() if not k.lower().endswith("_proxy")}
            env.update(HF_ENDPOINT=f"http://127.0.0.1:{self.mirror.server_port}", HF_TOKEN="", HF_HOME=str(state))
        self.port = port_for_later()
        self.log = self.state / "serve.log"
        self.start = {"env": env, "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0}
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(
                [str(cli), "serve", "--host", "127.0.0.1", "--port", str(self.port), *args],
                stdout=log, stderr=subprocess.STDOUT, **self.start,
            )

    def __enter__(self):
        try:
            deadline = time.monotonic() + 30  # a busy Windows runner; a server that exits ends the wait at once
            while time.monotonic() < deadline and self.process.poll() is None:
                if self.healthy(self.port):
                    return self
                time.sleep(0.02)
            raise AssertionError("router did not become ready")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, error_type, *_):
        try:
            if self.process.poll() is None:
                try:
                    self.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                    self.process.wait(timeout=4)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait(timeout=4)
        finally:
            (self.state / "stop").touch()
            ports = [port for model in RUNNERS for port in self.starts(model)]
            deadline = time.monotonic() + 1
            while any(self.healthy(port) for port in ports) and time.monotonic() < deadline:
                time.sleep(0.02)
            if error_type:
                for path in (self.log, *sorted((self.home / "logs").glob("*.log"))):
                    print(f"\n{path.name}\n{path.read_text(encoding='utf-8', errors='replace')}", file=sys.stderr)

    def pull_fixture(self, model):
        path = self.files / WEIGHTS[model]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake GGUF")

    def starts(self, model):
        path = self.state / f"start-{RUNNERS[model]}"
        return list(map(int, path.read_text().splitlines())) if path.exists() else []

    def healthy(self, port, timeout=5):
        """Whether the server that this test started at this port answers. The port of a runner that has ended can go to a
        program of another test, so each fake runner names the state folder of its test."""
        try:
            # Windows tries a port that nothing listens on for two seconds; one that is open connects at once.
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=min(0.3, timeout))) as conn:
                conn.connect()
                conn.sock.settimeout(timeout)
                conn.request("GET", "/health")
                response = conn.getresponse()
                answer = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            return False
        is_runner = any(port in self.starts(model) for model in RUNNERS)
        owner = self.state.name if is_runner else None
        return response.status == 200 and isinstance(answer, dict) and answer.get("state") == owner

    def request(self, path, body=None, content_type="application/json", timeout=20):  # a busy Windows runner can take over 8 s
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)) as conn:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, body if isinstance(body, bytes) else json.dumps(body),
                             {"Content-Type": content_type})
            response = conn.getresponse()
            raw = response.read()
            try:
                return response.status, json.loads(raw)
            except (ValueError, UnicodeError) as error:
                raise AssertionError(f"{path} returned HTTP {response.status}, expected JSON, got {raw[:200]!r}") from error

    def send(self, method, path, body=None, headers=None):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)) as conn:
            headers = {**({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})}
            conn.request(method, path, None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())

    def stream(self, content, model=VOICE, *, timeout=20, **more):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        body = {"model": model, "input": content, "stream": True,
                "stream_format": "sse" if content.startswith("sse") else "audio", "response_format": "pcm", **more}
        conn.request("POST", SPEECH, json.dumps(body),
                     {"Content-Type": "application/json"})
        return conn


def expect_ok(result):
    status, payload = result
    assert status == 200, (status, payload)
    return payload


def expect_accepted(result):
    status, payload = result
    assert status == 202, (status, payload)
    return payload


def expect_error(result, expected_status):
    status, payload = result
    assert status == expected_status, (status, payload)
    error = payload["error"]
    assert all(error.get(key) for key in ("message", "hint", "code")), payload
    return error


def healthy_within(router, port, seconds=10):
    """Allow a successful runner's loopback health probe to survive Windows CI scheduling jitter."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        healthy = router.healthy(port, timeout=min(0.3, remaining))
        if time.monotonic() > deadline:
            return False
        if healthy:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.05, remaining))


def speech(router, prompt="say hello"):
    return expect_ok(router.request(SPEECH, {"model": VOICE, "input": prompt}))


def batch_seats(router, seats):
    """A model loaded for max_batch requests is sent as many; with one seat in the catalog it is loaded for one."""
    speech(router)
    entry = json.loads(next((router.home / "runners").glob(f"*{VOICE}*.json")).read_text())["models"][0]
    assert (entry["max_inflight"], entry["options"]["max_batch"]) == (seats, seats), entry
    print(f"A speech model set to more requests at once runs {seats}")


def voices_disabled(router):
    assert expect_ok(router.request("/v1/audio/models")) == {"models": []}
    error = expect_error(router.request("/v1/audio/voices?model=test-voice"), 404)
    assert error["code"] == "model_disabled", error
    assert expect_ok(router.request("/v1/audio/voices")) == {"voices": []}


def voices_unpulled(router):
    assert expect_ok(router.request("/v1/audio/models")) == {"models": [{"id": VOICE}]}
    # The merged list covers downloaded models only; a named model is listed either way.
    assert expect_ok(router.request("/v1/audio/voices")) == {"voices": []}
    assert expect_ok(router.request("/v1/audio/voices?model=test-voice"))["voices"] == [{"id": "lee", "name": "lee"}, {"id": "mia", "name": "mia"}]


def install_sano_pack(router, pack):
    for file in pack["files"]:
        path = router.files / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake pack")


def install_sano_default(router):
    manifest = json.loads((router.catalog / "sano.json").read_text(encoding="utf-8"))
    install_sano_pack(router, manifest["precisions"]["f32"])


def sano_first_setup(router):
    manifest = json.loads((router.catalog / "sano.json").read_text(encoding="utf-8"))
    base = manifest["precisions"]["f32"]
    shared = set(base["files"])

    def listed():
        rows = expect_ok(router.request("/v1/models"))["data"]
        return next(row for row in rows if row["id"] == "sano")

    empty = listed()
    assert not empty["pulled"] and not empty.get("voice_packs_pulled", False), empty
    for name in ("hfc", "id", "vi", "kristin"):
        pack = base["voice_packs"][name]
        install_sano_pack(router, pack)
        row = listed()
        assert not row["pulled"] and not row["pulled_precisions"] and row["voice_packs_pulled"], (name, row)
        for file in set(pack["files"]) - shared:
            (router.files / file).unlink()
        assert not listed().get("voice_packs_pulled", False), name
    install_sano_pack(router, base)
    row = listed()
    assert row["pulled"] and "f32" in row["pulled_precisions"] and not row.get("voice_packs_pulled", False), row
    assert not router.starts(VOICE), "listing must not start a runner"


def sano_catalog(router):
    pull, cancel = "/v1/models/pull", "/v1/models/pull/cancel"
    generate = "/v1/generate"
    manifest = json.loads((router.catalog / "sano.json").read_text(encoding="utf-8"))
    base = manifest["precisions"]["f32"]
    hfc = base["voice_packs"]["hfc"]
    kristin = base["voice_packs"]["kristin"]

    def voices(model):
        data = expect_ok(router.request(f"/v1/audio/voices?model={model}&device=cpu"))
        assert data["default_voice"] == "amy", data["default_voice"]
        assert len(data["voices"]) == 449
        return {voice["id"]: voice for voice in data["voices"]}

    install_sano_pack(router, base)
    assert expect_ok(router.request("/v1/models/sano-amy")) == expect_ok(router.request("/v1/models/sano")) == manifest
    catalog = voices("sano:f32")
    assert catalog.keys() == {voice["id"] for voice in manifest["voice_catalog"]} and catalog == voices("sano-amy")
    assert (catalog["amy"]["status"], catalog["amy"]["pulled"], catalog["amy"]["license"]) == ("available", True, "GPL-3.0")
    alternate_supported = sys.platform.startswith("linux") and platform.machine() == "x86_64"
    for voice in ("hfc", "kristin", "amy-1p8m", "de", "es", "fr"):
        row = catalog[voice]
        assert (row["status"], row["pulled"], row["license"]) == (
            "available" if alternate_supported else "pending", False, None), row
    assert catalog["heart-nano-s"]["canonical_id"] == "heart-nano" and not catalog["heart-nano-s"]["pulled"]
    assert catalog["cs-nano"]["license"] == "CC0"

    for voice, code in (("heart-nano-s", "voice_pending"), ("no-such-sano-voice", "invalid_request")):
        for route, body in (
            (pull, {"model": "sano", "voice": voice}),
            (generate, {"model": "sano", "prompt": "hello", "params": {"voice": voice}}),
            (SPEECH, {"model": "sano", "input": "hello", "voice": voice}),
        ):
            error = expect_error(router.request(route, body), 400)
            assert (error["code"], error["param"]) == (code, "voice"), (route, error)
    if not alternate_supported:
        for voice in ("hfc", "kristin", "amy-1p8m", "de", "es", "fr"):
            error = expect_error(router.request(pull, {"model": "sano", "voice": voice}), 400)
            assert error["code"] == "voice_device_unavailable" and not router.mirror.ranges
        return
    request = {"model": "sano", "prompt": "hello", "params": {"voice": "HFC"}}
    missing = expect_error(router.request(generate, request), 503)
    assert missing["code"] == "model_not_pulled" and "--voice hfc" in missing["hint"], missing
    assert not router.mirror.ranges and not router.starts(VOICE)

    selection = {"model": "sano:f32", "voice": "hfc"}
    job = "sano:f32 --voice hfc"
    try:
        with events(router) as wait:
            started = expect_accepted(router.request(pull, selection))
            size = sum(router.release["sizes"][file] for file in hfc["files"])
            assert (started["model"], started["total"]) == (job, size), started
            wait(job, "downloading")
            eventually(lambda: router.mirror.ranges, "the HFC pull did not reach the loopback mirror")
            assert expect_error(router.request(cancel, {"model": "sano:f32"}), 404)["code"] == "download_not_found"
            stopped = expect_accepted(router.request(cancel, selection))
            assert (stopped["model"], stopped["attempt"]) == (job, started["attempt"]), stopped
            wait(job, "cancelled")
    finally:
        router.mirror.flow.set()
    after_cancel = voices("sano")
    assert after_cancel["amy"]["pulled"] and not after_cancel["hfc"]["pulled"]

    amy = expect_ok(router.request(SPEECH, {"model": "sano-amy", "input": "Amy default"}))
    assert amy["runner"] == RUNNERS[VOICE] and amy["request"]["voice"] == "amy", amy
    install_sano_pack(router, hfc)
    assert voices("sano")["hfc"]["pulled"]
    made = expect_ok(router.request(generate, request))
    spoken = expect_ok(router.request(SPEECH, {"model": "sano", "input": "HFC direct", "voice": "hfc"}))
    for result in (made, spoken):
        assert (result["route"], result["runner"], result["request"]["voice"]) == (SPEECH, RUNNERS[VOICE], "hfc"), result
    assert router.starts(VOICE) == [amy["port"], made["port"]] and spoken["port"] == made["port"]
    config = next((router.home / "runners").glob("*sano-f32-voice-hfc*.json"))
    entry = json.loads(config.read_text())["models"][0]
    gguf = hfc["server_config"]["options"]["gguf"].removeprefix("$file:")
    assert entry["default_voice"] == "hfc" and Path(entry["options"]["gguf"]) == router.files / gguf, entry

    selected = {"model": "sano-amy", "input": "Kristin direct", "voice": "kristin"}
    missing = expect_error(router.request(SPEECH, selected), 503)
    assert missing["code"] == "model_not_pulled" and "--voice kristin" in missing["hint"], missing
    install_sano_pack(router, kristin)
    assert voices("sano-amy")["kristin"]["pulled"]
    result = expect_ok(router.request(SPEECH, selected))
    assert (result["route"], result["runner"], result["request"]["voice"]) == (SPEECH, RUNNERS[VOICE], "kristin"), result
    assert result["port"] not in {amy["port"], made["port"]}, result
    config = next((router.home / "runners").glob("*sano-f32-voice-kristin*.json"))
    entry = json.loads(config.read_text())["models"][0]
    assert (entry["default_voice"], entry["revision"]) == ("kristin", kristin["server_config"]["revision"]), entry
    for option in ("gguf", "config"):
        relative = kristin["server_config"]["options"][option].removeprefix("$file:")
        assert Path(entry["options"][option]) == router.files / relative, entry

    raw_voice = "amy-1p8m"
    raw_pack = base["voice_packs"][raw_voice]
    selected = {"model": "sano-amy", "input": "Amy carries the morning message clearly.", "voice": raw_voice}
    missing = expect_error(router.request(SPEECH, selected), 503)
    assert missing["code"] == "model_not_pulled" and "--voice amy-1p8m" in missing["hint"], missing
    install_sano_pack(router, raw_pack)
    inventory = voices("sano-amy")
    assert inventory[raw_voice]["pulled"] and inventory["amy"]["pulled"] and not inventory["amy-1p1m"]["pulled"]
    spoken = expect_ok(router.request(SPEECH, selected))
    made = expect_ok(router.request(generate, {"model": "sano", "prompt": selected["input"], "params": {"voice": raw_voice}}))
    for response in (spoken, made):
        assert (response["route"], response["runner"], response["request"]["voice"]) == (SPEECH, RUNNERS[VOICE], raw_voice), response
    assert spoken["port"] == made["port"] and spoken["port"] != amy["port"]
    config = next((router.home / "runners").glob("*sano-f32-voice-amy-1p8m*.json"))
    entry = json.loads(config.read_text())["models"][0]
    pack_dir = router.files / "SanoTTS-GGUF" / "voices" / raw_voice
    options = entry["options"]
    assert entry["default_voice"] == raw_voice and Path(entry["pack"]) == pack_dir, entry
    assert options["raw_package"] == "amy-en-1p8m", options
    for option, name in (("raw_weights", "weights.fp16.bin"), ("raw_manifest", "manifest.json"),
                         ("raw_phonemes", "piper-phoneme-config.json")):
        assert Path(options[option]) == pack_dir / name, options

    for voice, folder, raw_package, language in (
        ("de", "de-thorsten-1p57m", "de_DE-flores-20260908", "de"),
        ("es", "es-davefx-1p56m", "es_ES-flores-20260908", "es"),
        ("fr", "fr-siwis-1p57m", "fr_FR-flores-20260908", "fr"),
    ):
        pack = base["voice_packs"][voice]
        prefix = f"SanoTTS-GGUF/voices/{folder}/"
        options = pack["server_config"]["options"]
        assert options["raw_package"] == raw_package and options["voice"] == voice and options["language"] == language
        assert all(f"{prefix}{name}" in pack["files"] for name in (
            "weights.fp16.bin", "manifest.json", "piper-phoneme-config.json")), pack
        assert all(not name.lower().endswith(".gguf") for name in pack["files"]), pack["files"]
        assert catalog[voice]["license"] is None, catalog[voice]
        chosen = {"model": "sano", "input": f"{voice} route fixture", "voice": voice}
        missing = expect_error(router.request(SPEECH, chosen), 503)
        assert missing["code"] == "model_not_pulled" and f"--voice {voice}" in missing["hint"], missing
        install_sano_pack(router, pack)
        made = expect_ok(router.request(generate, {"model": "sano", "prompt": chosen["input"],
                                                   "params": {"voice": voice}}))
        spoken = expect_ok(router.request(SPEECH, chosen))
        assert all((result["route"], result["runner"], result["request"]["voice"]) ==
                   (SPEECH, RUNNERS[VOICE], voice) for result in (made, spoken)), (made, spoken)
        config = next((router.home / "runners").glob(f"*sano-f32-voice-{voice}*.json"))
        configured = json.loads(config.read_text())["models"][0]
        pack_dir = router.files / "SanoTTS-GGUF" / "voices" / folder
        assert configured["default_voice"] == voice and Path(configured["pack"]) == pack_dir, configured
        for option, name in (("raw_weights", "weights.fp16.bin"), ("raw_manifest", "manifest.json"),
                             ("raw_phonemes", "piper-phoneme-config.json")):
            assert Path(configured["options"][option]) == pack_dir / name, configured


def sano_auto_device(router):
    def voices(query=""):
        return {row["id"]: row for row in expect_ok(router.request("/v1/audio/voices?model=sano" + query))["voices"]}

    automatic = voices()
    assert (automatic["hfc"]["status"], automatic["hfc"]["devices"]) == ("available", ["cpu"]), automatic["hfc"]
    assert automatic["amy"]["status"] == "available" and "cuda" in automatic["amy"]["devices"], automatic["amy"]
    assert automatic["heart-nano"]["status"] == "pending", automatic["heart-nano"]

    pinned_gpu = voices("&device=cuda:0")
    assert (pinned_gpu["hfc"]["status"], pinned_gpu["hfc"]["devices"]) == ("pending", ["cpu"]), pinned_gpu["hfc"]
    assert pinned_gpu["amy"]["status"] == "available", pinned_gpu["amy"]

    pinned_cpu = voices("&device=cpu")
    assert (pinned_cpu["hfc"]["status"], pinned_cpu["hfc"]["devices"]) == ("available", ["cpu"]), pinned_cpu["hfc"]


def sano_server_pinned_device(router):
    voices = {row["id"]: row for row in expect_ok(router.request("/v1/audio/voices?model=sano"))["voices"]}
    assert voices["hfc"]["status"] == "pending" and voices["hfc"]["devices"] == ["cpu"], voices["hfc"]
    assert voices["amy"]["status"] == "available", voices["amy"]


def routing(router):
    listing = expect_ok(router.request("/v1/models"))["data"]
    assert {model["id"]: model["pulled"] for model in listing} == {
        VOICE: True, "whisper": True, "ltx": False, **dict.fromkeys(PREVIEW_VIDEOS, False), "flux": True, **dict.fromkeys(PREVIEW_MODELS, True),
    }, listing
    assert expect_ok(router.request("/v1/audio/models")) == {"models": [{"id": VOICE}]}
    manifest = json.loads((router.catalog / f"{VOICE}.json").read_text())
    assert expect_ok(router.request("/v1/models/test-voice")) == manifest
    unknown = expect_error(router.request(SPEECH, {"model": "unknown", "input": "hello"}), 404)
    assert "unknown" in unknown["message"], unknown
    expect_error(router.request("/v1/models/unknown"), 404)
    voices = {"voices": [{"id": "lee", "name": "lee"}, {"id": "mia", "name": "mia"}]}
    for path in ("/v1/audio/voices", "/v1/audio/voices?model=test-voice:q8_0"):
        assert expect_ok(router.request(path)) == voices, path
    assert expect_ok(router.request("/v1/audio/voices?model=whisper")) == {"voices": []}
    expect_error(router.request("/v1/audio/voices?model=unknown"), 404)
    for selector in ("test-voice:", "test-voice:bogus"):
        expect_error(router.request(f"/v1/audio/voices?model={selector}"), 400)
    expect_error(router.request("/v1/videos", {"model": "ltx", "prompt": "flowers"}), 503)
    assert all(not router.starts(model) for model in RUNNERS), "metadata or invalid request started a runner"
    expect_error(router.request("/v1/generate", {
        "model": VOICE, "prompt": "say hello", "params": {"voice": "bad-voice"},
    }), 400)
    expect_error(router.request("/v1/generate", {
        "model": VOICE, "inputs": {"text": "http://127.0.0.1/health"},
    }), 400)
    with socket.create_connection(("127.0.0.1", router.port), timeout=2) as conn:
        conn.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: 90000000\r\n\r\n")
        response = http.client.HTTPResponse(conn)
        response.begin()
        assert response.status == 413 and response.getheader("Connection") == "close"
        assert json.loads(response.read())["error"]["code"] == "request_too_large"
    assert not router.starts(VOICE), "invalid generate request started a runner"

    for fields, code, message in (
        ({}, "invalid_request_error", "input is required and must be a string"),
        ({"input": 123}, "invalid_request_error", "input is required and must be a string"),
        ({"input": None}, "invalid_request_error", "input is required and must be a string"),
        ({"input": ""}, "invalid_input", "input must not be blank"),
        ({"input": " \t\r\n"}, "invalid_input", "input must not be blank"),
    ):
        result = router.request(SPEECH, {"model": VOICE, **fields})
        assert result == (400, {"error": {
            "message": message, "hint": "Check the value of 'input'.", "param": "input", "code": code,
        }}), result
        assert not router.starts(VOICE), "invalid speech input started a runner"

    first = speech(router)
    assert first["request"]["model"] == RUNNERS[VOICE], first
    assert first["request"]["input"] == "say hello" and router.starts(VOICE) == [first["port"]], first
    generated = expect_ok(router.request("/v1/generate", {
        "model": "test-voice", "task": "clone", "prompt": "say hello",
        "inputs": {"ref_audio": "UklGRg=="}, "params": {"voice": "lee"},
    }))
    assert generated["route"] == SPEECH, generated
    assert generated["request"]["model"] == RUNNERS[VOICE], generated
    assert generated["request"]["input"] == "say hello", generated
    assert generated["request"]["reference_audio_b64"] == "UklGRg==", generated
    assert generated["request"]["voice"] == "lee", generated
    assert generated["port"] == first["port"] and router.starts(VOICE) == [first["port"]], generated
    upstream_error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "reject"}), 422)
    assert upstream_error["message"] == "fake runner rejected input", upstream_error
    assert upstream_error["param"] == "input" and "'input'" in upstream_error["hint"], upstream_error

    translated = expect_ok(router.request("/v1/generate", {
        "model": "whisper", "task": "translate", "inputs": {"audio": "UklGRg=="},
    }))
    assert translated["route"] == "/v1/audio/translations" and translated["multipart"], translated
    assert 'name="file"' in translated["contents"] and "RIFF" in translated["contents"], translated
    assert RUNNERS["whisper"] in translated["contents"], translated

    multipart = (
        b'--serve-test\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
        b'--serve-test\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
        b'Content-Type: audio/wav\r\n\r\nRIFF\x00sample\r\n--serve-test--\r\n'
    )
    transcribed = expect_ok(router.request(ASR, multipart, "multipart/form-data; boundary=serve-test"))
    assert transcribed["route"] == ASR and transcribed["multipart"], transcribed
    assert RUNNERS["whisper"] in transcribed["contents"] and "RIFF\x00sample" in transcribed["contents"], transcribed
    assert 'name="precision_selector"' not in transcribed["contents"], transcribed
    selected = multipart.replace(b"\r\nwhisper\r\n", b"\r\nwhisper:q8_0\r\n")
    qualified = expect_ok(router.request(ASR, selected, "multipart/form-data; boundary=serve-test"))
    assert 'name="precision_selector"\r\n\r\nwhisper:q8_0\r\n' in qualified["contents"], qualified
    assert RUNNERS["whisper"] in qualified["contents"] and qualified["port"] == transcribed["port"], qualified
    alignment = multipart.replace(b"--serve-test--", b'--serve-test\r\nContent-Disposition: form-data; name="text"\r\n\r\nsaid words\r\n--serve-test--')
    aligned = expect_ok(router.request("/v1/audio/alignments", alignment, "multipart/form-data; boundary=serve-test"))
    assert aligned["route"] == "/v1/audio/alignments" and "said words" in aligned["contents"], aligned
    # A recording may be larger than any other request.
    large = expect_ok(router.request(ASR, multipart.replace(b"sample\r\n", b"sample" * 5_000_000 + b"\r\n"), "multipart/form-data; boundary=serve-test"))
    assert len(large["contents"]) > 30_000_000, len(large["contents"])
    assert "256 MiB" in refused_size(router, ASR, 300_000_000) and "25 MiB" in refused_size(router, SPEECH, 30_000_000)
    router.pull_fixture("ltx")
    video = expect_ok(router.request("/v1/videos", {"model": "ltx", "prompt": "flowers"}))
    assert video["route"] == CLIPS and video["request"]["model"] == RUNNERS["ltx"], video
    generic_video = expect_ok(router.request("/v1/generate", {"model": "ltx", "task": "t2v", "prompt": "flowers"}))
    assert generic_video["route"] == CLIPS and generic_video["request"]["prompt"] == "flowers", generic_video
    assert generic_video["request"]["model"] == RUNNERS["ltx"] and generic_video["request"]["task"] == "t2v", generic_video
    first_frame = {"image": "iVBORw=="}
    last_frame = {"end_image": "iVBORw0="}
    for task, inputs in (
        ("i2v", first_frame),
        ("e2v", last_frame),
        ("flf2v", {**first_frame, **last_frame}),
        ("a2v", {**first_frame, "audio": "UklGRg=="}),
    ):
        result = expect_ok(router.request("/v1/generate", {
            "model": "ltx", "prompt": "flowers", "inputs": inputs, "params": {"frames": 49, "audio": False},
        }))
        expected_inputs = {("audio_reference" if role == "audio" else role): value for role, value in inputs.items()}
        assert result["route"] == CLIPS, result
        assert result["request"] == {
            "model": RUNNERS["ltx"], "task": task, "prompt": "flowers",
            "num_frames": 49, "audio": False, **expected_inputs,
        }, result
    err = expect_error(router.request("/v1/generate", {
        "model": "ltx", "task": "flf2v", "prompt": "flowers", "inputs": first_frame,
    }), 400)
    assert "missing required input 'end_image'" in err["message"], err
    steps = expect_ok(router.request("/v1/generate", {"model": "ltx", "prompt": "flowers", "params": {"stream": True}}))
    assert steps["request"]["stream"] is True, steps
    err = expect_error(router.request("/v1/generate", {
        "model": "whisper:whole", "inputs": {"audio": "UklGRg=="}, "params": {"stream": True},
    }), 400)
    assert "does not support streamed output" in err["message"], err
    named = {"model": "ltx", "prompt": "flowers", "params": {"num_frames": 49}}
    assert expect_ok(router.request("/v1/generate", named))["request"]["num_frames"] == 49
    expect_ok(router.request("/v1/generate", {**named, "stream": False, "n": 1, "response_format": "b64_json", "user": "u"}))
    named["params"]["frames"] = 49
    assert "under its other name" in expect_error(router.request("/v1/generate", named), 400)["message"]
    err = expect_error(router.request("/v1/generate", {"model": "ltx", "prompt": "flowers", "steps": 4}), 400)
    assert "'steps' is not a field" in err["message"] and "params" in err["hint"], err

    print("Catalog, lazy start, warm reuse, JSON and multipart routes, and readable errors passed")


def preview_routing(router):
    for model in PREVIEW_MODELS:
        base = {"model": model, "prompt": "kite", "params": {"stream": True}}
        for preview in (None, False, True):
            request = {**base, **({} if preview is None else {"preview": preview})}
            generated = expect_ok(router.request("/v1/generate", request))
            assert generated["route"] == IMAGES and generated["request"]["stream"] is True, generated
            assert generated["request"].get("preview") is (True if preview else None), generated
        for change in ({"params": {}}, {"params": {"stream": False}}, {"preview": "yes"},
                       {"inputs": {"image": "aGk="}}, {"inputs": {"image": ["aGk=", "aGk="]}}):
            expect_error(router.request("/v1/generate", {**base, "preview": True, **change}), 400)

    masked = {"model": "flux-2-klein-4b", "prompt": "kite", "params": {"stream": True},
              "inputs": {"image": "aGk=", "mask": "aGk="}}
    assert expect_ok(router.request("/v1/generate", masked))["route"] == EDITS
    expect_error(router.request("/v1/generate", {**masked, "preview": True}), 400)
    other = {"model": "flux", "prompt": "kite", "params": {"stream": True}}
    non_flux_false = expect_ok(router.request("/v1/generate", {**other, "preview": False}))
    assert non_flux_false["route"] == IMAGES and non_flux_false["request"].get("preview") is None, non_flux_false
    expect_error(router.request("/v1/generate", {**other, "preview": True}), 400)
    print("Image preview routing passed")


def video_preview_routing(router):
    for model in PREVIEW_VIDEOS:
        clip_preview = {"model": model, "prompt": "a kite", "params": {"stream": True}, "preview": True}
        clip = expect_ok(router.request("/v1/generate", clip_preview))
        assert clip["route"] == CLIPS and clip["request"]["preview"] and clip["request"]["task"] == "t2v", clip
        for change in ({"params": {}}, {"model": "ltx"}, {"inputs": {"image": "aGk="}}, {"task": "i2v"}):
            expect_error(router.request("/v1/generate", {**clip_preview, **change}), 400)
    print("Video preview routing passed")


def video_size(router):
    """A picture that an H.264 video cannot hold is refused before the model loads, on every way in."""
    square = {"width": 4096, "height": 4096}
    ways = (CLIPS, square), ("/v1/videos", {"size": "4096x4096"}), ("/v1/generate", {"task": "t2v", "params": square})
    for model in PREVIEW_VIDEOS:
        for path, body in ways:
            error = expect_error(router.request(path, {"model": model, "prompt": "a kite", **body}), 400)
            assert error["message"].endswith("the largest size is 4096x2304"), (path, error)
    assert not list(router.state.glob("start-*")), "a model was loaded"
    tall = expect_ok(router.request(CLIPS, {"model": PREVIEW_VIDEOS[0], "prompt": "a kite", "width": 2304, "height": 4096}))
    assert tall["request"]["height"] == 4096, tall
    print("A video too large for H.264 is refused before the model loads")


def generic_text_encoder(router):
    # The page offers each text encoder with its size, and says of each whether it is here.
    flux = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == "flux")
    entry, = flux["precisions"]
    sizes = router.release["sizes"]
    for name, file in (("bf16", "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-bf16.gguf"), ("q4_k", "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf")):
        one = entry["text_encoders"][name]
        assert (one["pulled"], one["file_bytes"], one["download_bytes"]) == (True, sizes[file], sizes[file] + sizes[WEIGHTS["flux"]]), one
    assert entry["text_encoder"] == "bf16" and entry["download_bytes"] == entry["text_encoders"]["bf16"]["download_bytes"], entry
    request = {"model": "flux:q8_0", "prompt": "a kite", "text_encoder": "q4_k"}
    result = expect_ok(router.request("/v1/generate", request))
    assert result["route"] == IMAGES and "text_encoder" not in result["request"], result
    assert result["request"]["prompt"] == "a kite", result
    # The same precision with its own text encoder takes that runner's place.
    other = expect_ok(router.request("/v1/generate", {**request, "text_encoder": "bf16"}))
    assert not router.healthy(result["port"]) and healthy_within(router, other["port"]), (result, other)
    # So does a run that names it. The command's list of files has one that the mirror gives, to find it complete.
    router.mirror.flow.set()
    path = router.catalog / "flux.json"
    manifest = path.read_text(encoding="utf-8")
    mine = json.loads(manifest)
    del mine["precisions"]["q8_0"]["files"][0]
    mine["text_encoders"]["q4_k"]["file"] = Mirror.asset
    path.write_text(json.dumps(mine), encoding="utf-8")
    before = len(router.starts("flux"))
    said = subprocess.run([str(router.cli), "run", "flux", "a kite", "--text-encoder", "q4_k", "-o", str(router.state / "kite.png")],
                          capture_output=True, text=True, timeout=15, env=router.start["env"]).stderr
    path.write_text(manifest, encoding="utf-8")
    assert "using    multimodal serve" in said and len(router.starts("flux")) == before + 1 and not router.healthy(other["port"]), said
    other = expect_ok(router.request("/v1/generate", {**request, "text_encoder": "bf16"}))
    # A request for an encoder that is not here is refused and leaves the runner that is.
    (router.files / "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf").unlink()
    assert expect_error(router.request("/v1/generate", request), 503)["code"] == "model_not_pulled"
    assert healthy_within(router, other["port"]), other
    flux = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == "flux")
    gone = flux["precisions"][0]["text_encoders"]["q4_k"]
    assert flux["pulled_precisions"] == ["q8_0"] and not gone["pulled"] and gone["missing_bytes"] == gone["file_bytes"], flux
    err = expect_error(router.request("/v1/generate", {**request, "text_encoder": "unknown"}), 400)
    assert "text encoder" in err["message"], err
    err = expect_error(router.request("/v1/generate", {"model": "ltx", "prompt": "flowers", "text_encoder": "q4_k"}), 400)
    assert "'text_encoder' is not a field" in err["message"], err


def server_text_encoder(router):
    (router.files / "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-bf16.gguf").unlink()
    flux = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == "flux")
    assert flux["pulled_precisions"] == ["q8_0"], flux
    size = sum(router.release["sizes"][name] for name in (WEIGHTS["flux"], "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf"))
    entry = next(p for p in flux["precisions"] if p["id"] == "q8_0")
    assert entry["download_bytes"] == size and entry["missing_bytes"] == 0, (size, entry)
    assert entry["text_encoder"] == "q4_k" and not entry["text_encoders"]["bf16"]["pulled"], entry
    expect_ok(router.request("/v1/generate", {"model": "flux:q8_0", "prompt": "a kite"}))
    expect_ok(router.request("/v1/models/unload", {"model": "flux:q8_0"}))

    # A pull needs free disk space for each file that is not here, 8 GB for this one: a stand-in asks for none.
    (router.files / "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-bf16.gguf").write_bytes(b"fake GGUF")

    # A download without a text encoder takes the server's, under the name that the page follows. Another one is named.
    pull, cancel, model = "/v1/models/pull", "/v1/models/pull/cancel", {"model": "flux:q8_0"}
    own = expect_accepted(router.send("POST", pull, model))
    full = expect_accepted(router.send("POST", pull, {**model, "text_encoder": "bf16"}))
    assert (own["model"], own["total"], full["model"]) == ("flux:q8_0", size, "flux:q8_0+bf16"), (own, full)
    with events(router) as wait:
        expect_accepted(router.send("POST", cancel, model))
        wait("flux:q8_0", "cancelled")
        # The other encoder's download still holds the precision: nothing is deleted under it.
        error = expect_error(router.send("DELETE", "/v1/models/flux:q8_0"), 409)
        assert error["message"] == "flux:q8_0+bf16 is downloading", error
        assert (router.files / WEIGHTS["flux"]).exists()
        expect_accepted(router.send("POST", cancel, {**model, "text_encoder": "bf16"}))
        wait("flux:q8_0+bf16", "cancelled")
    expect_ok(router.send("DELETE", "/v1/models/flux:q8_0"))
    # Every encoder's download is forgotten: a new listener hears of none before the one that starts now.
    expect_accepted(router.send("POST", pull, {"model": VOICE}))
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("GET", "/v1/events")
        response, seen = conn.getresponse(), []
        while f"{VOICE}:q8_0" not in seen:
            line = response.readline()
            assert line, seen
            if line.startswith(b"data: "):
                seen.append(json.loads(line[6:]).get("model"))
    assert not [name for name in seen if str(name).startswith("flux")], seen


def offload(router, own):
    """A request can ask for less graphics memory than the server's own --offload, `own`, and never for more."""
    def draw(**more):
        return router.request("/v1/generate", {"model": "flux", "prompt": "a kite", **more})

    def loaded():
        written = max((router.home / "runners").glob("serve-*flux-q8_0-*.json"), key=lambda path: path.stat().st_mtime_ns)
        return json.loads(written.read_text())["models"][0].get("options", {}).get("offload")

    def listed(query=""):
        return {m["id"]: m["precisions"][0].get("offload") for m in expect_ok(router.request("/v1/models" + query))["data"]}

    # The list says where a request can save a graphics card's memory, which is not where the server does it by itself.
    assert listed() == {VOICE: None, "whisper": None, "ltx": None, "flux": None if own else "8GB"}, listed()
    assert not any(listed("?device=cpu").values())
    port = expect_ok(draw())["port"]
    assert loaded() == own
    budget = lambda gb: {"device_budget_mib": int(gb * 1e9 / 2**20)}
    for value, name, option in ("6.9GB", "6GB", budget(6)), ("1M", "1GB", budget(1)):
        reply = expect_ok(draw(offload=value))
        assert "offload" not in reply["request"] and loaded() == option, (value, reply, loaded())
        assert not router.healthy(port), "the card holds two copies of one precision"
        port = reply["port"]
        assert expect_ok(draw(offload=name))["port"] == port, "the same setting loaded the model again"
        [held] = expect_ok(router.request("/v1/models/loaded"))["data"]
        assert held["offload"] == name, held
        [title, row] = router_cli(router, "ps").splitlines()
        assert title.split()[-1] == "OFFLOAD" and row.split()[-1] == name, (title, row)
    # Nothing, and what allows as much as the server's own or more, is the server's own.
    port = expect_ok(draw())["port"]
    for value in (None, "", "auto", "900GB", "14GB") + (("9GB", "8GB") if isinstance(own, dict) else ()):
        assert expect_ok(draw(offload=value))["port"] == port and loaded() == own, (value, loaded())
    # Many sizes are few copies: each one stays in the server's list.
    expect_ok(draw(offload="7GB"))
    files = set((router.home / "runners").glob("serve-*flux-q8_0-*.json"))
    for mib in range(6700, 7600, 50):
        expect_ok(draw(offload=f"{mib}MiB"))
    assert set((router.home / "runners").glob("serve-*flux-q8_0-*.json")) == files
    # An upload takes the field too.
    form = b"".join(b'--t\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % field
                    for field in ((b"model", b"flux"), (b"prompt", b"a kite"), (b"offload", b"7GB")))
    form += b'--t\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n\r\nPNG\r\n--t--\r\n'
    edited = expect_ok(router.request(EDITS, form, "multipart/form-data; boundary=t"))
    assert "offload" not in edited["request"] and loaded() == budget(7), edited
    # `run` names its own with the request to a server that has none, and otherwise loads the model itself.
    starts = len(router.starts("flux"))
    said = subprocess.run([str(router.cli), "run", "flux", "a kite", "--offload", "6GB", "-o", str(router.state / "kite.png")],
                          capture_output=True, text=True, timeout=15, env=router.start["env"]).stderr
    assert ("using    multimodal serve" in said) == (not own) and "did not take it" not in said, said
    assert loaded() == budget(7 if own else 6), loaded()
    starts = len(router.starts("flux"))
    # A model without the option does what "auto" and "none" ask for already: no second copy.
    for value in ("auto", "none", None):
        expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hi", "offload": value}))
    # Refused, with the loaded runner left alone.
    for path, body, message in ((SPEECH, {"model": VOICE, "input": "hi", "offload": "8GB"}, f"{VOICE} does not support offload"),
                                ("/v1/generate", {"model": "ltx", "prompt": "hi", "offload": "8GB"}, "ltx does not support offload"),
                                (IMAGES, {"model": "flux", "prompt": "hi", "offload": "none"}, "a request can only lower the graphics memory"),
                                (IMAGES, {"model": "flux", "prompt": "hi", "offload": "12"}, "invalid offload size '12'"),
                                (IMAGES, {"model": "flux", "prompt": "hi", "offload": 12}, "offload must be a string")):
        refused = expect_error(router.request(path, body), 400)
        assert refused["message"] == message and refused["code"] == "invalid_request" and refused["hint"], refused
    assert len(router.starts("flux")) == starts and len(router.starts(VOICE)) == 1 and not router.starts("ltx")
    print("A request chose how much of a model stays on the card")


def threads(router, served):
    """A request names its CPU threads, as `run --threads`: that copy of the model runs with them. `served` is the server's
    own --threads, or None."""
    draw = lambda **more: expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "a kite", **more}))
    def count():  # of the runner that was set up last
        newest = max((router.home / "runners").glob("*flux-q8_0-*.json"), key=lambda path: path.stat().st_mtime_ns)
        return json.loads(newest.read_text())["models"][0].get("options", {}).get("threads")
    held = lambda: [model.get("threads") for model in expect_ok(router.request("/v1/models/loaded"))["data"]]
    system = expect_ok(router.request("/v1/system"))
    most = system["max_threads"]
    assert most >= 1 and system.get("threads") == served, system
    usual = draw()
    own = count()
    assert own == served or served is None, own
    told = expect_ok(router.request("/v1/models/flux/threads"))
    assert told["max"] == most and told.get("default") == own, (told, own)
    other = 1 if served != 1 else 2
    reply = draw(threads=other)
    assert "threads" not in reply["request"] and count() == other and held() == [other], (reply, count(), held())
    assert not router.healthy(usual["port"]), "the computer holds two copies of one precision"
    assert draw(threads=str(other))["port"] == reply["port"], "the same count loaded the model again"
    # An upload takes the field too.
    form = b"".join(b'--t\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % field
                    for field in ((b"model", b"flux"), (b"prompt", b"a kite"), (b"threads", str(other).encode())))
    form += b'--t\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n\r\nPNG\r\n--t--\r\n'
    edited = expect_ok(router.request(EDITS, form, "multipart/form-data; boundary=t"))
    assert "threads" not in edited["request"] and edited["port"] == reply["port"], edited
    expect_ok(router.request("/v1/generate", {"model": "flux", "prompt": "a kite", "threads": other}))
    for wrong in (0, -1, most + 1, "two", 1.5):
        refused = expect_error(router.request(IMAGES, {"model": "flux", "prompt": "a kite", "threads": wrong}), 400)
        assert refused["message"] == f"threads must be a whole number from 1 to {most}", refused
    # Nothing, and the server's own count, is the server's own copy.
    port = draw()["port"]
    assert count() == own and held() == [None], (count(), held())
    if served:
        assert draw(threads=served)["port"] == port and held() == [None], held()
    print("A request chose the CPU threads of its model")


def threads_fixed(router):
    """Turbo's native CUDA runner has no thread count: a request that names one there loads nothing again, and the model
    list says that there is none. Its ggml plugin, on the processor, takes one."""
    say = lambda **more: expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hi", **more}))
    listed = lambda query="": next(p for m in expect_ok(router.request("/v1/models" + query))["data"] if m["id"] == VOICE
                                   for p in m["precisions"] if p["id"] == "q8_0").get("threads")
    held = lambda: expect_ok(router.request("/v1/models/loaded"))["data"]
    assert (listed(), listed("?device=cpu")) == (False, None), (listed(), listed("?device=cpu"))
    starts = lambda: len((router.state / "start-chatterbox-turbo").read_text().split())
    say()
    say(threads=1)
    [after] = held()
    assert starts() == 1 and "threads" not in after, (starts(), after)
    say(threads=1, device="cpu")
    assert starts() == 2 and sorted(model.get("threads", 0) for model in held()) == [0, 1], (starts(), held())
    print("A thread count that the engine does not take loaded nothing again")


def offload_unchanged(router, values, own):
    """Each of `values` allows what the server's own setting, `own`, does or more: it is that setting, and loads nothing."""
    draw = lambda **more: expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "a kite", **more}))
    port = draw()["port"]
    for value in values:
        assert draw(offload=value)["port"] == port, (value, "loaded the model again")
        assert runner_options(router, "flux") == own, (value, runner_options(router, "flux"))
    print("A request that allows more than the server's own setting changed nothing")


def offload_lowers(router, asked, budget):
    """A size below what the engine would take without it reaches the engine, whatever memory the model is said to need."""
    expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "a kite", "offload": asked}))
    assert runner_options(router, "flux")["offload"] == {"device_budget_mib": budget}, runner_options(router, "flux")
    print("A request chose a size where the engine has no limit of its own")


def offload_limited(router):
    """The size of the page's switch is one that the server takes as it is: here its --max-memory."""
    size = {m["id"]: m["precisions"][0].get("offload") for m in expect_ok(router.request("/v1/models"))["data"]}["flux"]
    assert size == "6GB", size
    expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "a kite", "offload": size}))
    [held] = expect_ok(router.request("/v1/models/loaded"))["data"]
    assert held["offload"] == size, held
    print("The page offered a size below the limit of the server")


def offload_fixed(router):
    """FLUX.3 on an NVIDIA GPU keeps to no size: a request gets the answer of `run`, and the server counts the whole model."""
    refused = expect_error(router.request(IMAGES, {"model": "flux", "prompt": "a kite", "offload": "8GB"}), 400)
    assert refused["message"] == "flux does not support offload 8GB on NVIDIA GPUs", refused
    said = subprocess.run([str(router.cli), "run", "flux", "a kite", "--offload", "8GB", "-o", str(router.state / "kite.png")],
                          capture_output=True, text=True, timeout=15, env=router.start["env"])
    assert said.returncode == 1 and "flux does not support --offload 8GB on NVIDIA GPUs" in said.stderr, said
    assert not router.starts("flux")
    expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "a kite"}))
    [held] = expect_ok(router.request("/v1/models/loaded"))["data"]
    assert "offload" not in held and held["memory_gb"] > 12 and "OFFLOAD" not in router_cli(router, "ps"), held
    print("A size that the engine does not keep to is refused, and counts for nothing")


def offload_offered(router):
    """The page offers to save memory where nobody noted what the model needs."""
    listed = {m["id"]: m["precisions"][0].get("offload") for m in expect_ok(router.request("/v1/models?device=cuda:0"))["data"]}
    assert listed["flux"] == "8GB" and not listed["ltx"], listed
    print("A model of unknown memory has the switch")


def idle(router):
    first = speech(router)
    assert router.starts(VOICE) == [first["port"]], router.starts(VOICE)
    # A slot remains listed while its runner is unloading. Its absence means stop_runner has finished.
    deadline = time.monotonic() + 12
    while True:
        loaded = expect_ok(router.request("/v1/models/loaded"))["data"]
        if all(model["id"] != f"{VOICE}:q8_0" for model in loaded):
            break
        assert time.monotonic() < deadline, f"runner still loaded after the idle deadline: {loaded}"
        time.sleep(0.05)
    second = speech(router)
    # The fake runner appends one start record per process; a reused port is still a new start.
    assert router.starts(VOICE) == [first["port"], second["port"]], router.starts(VOICE)
    print("Idle runner stopped and the next request started a replacement")


def lru(router):
    first = speech(router)
    transcribe = {"model": "whisper", "inputs": {"audio": "UklGRg=="}}
    second = expect_ok(router.request("/v1/generate", transcribe))
    assert speech(router)["port"] == first["port"], "first runner was not reused"
    third = expect_ok(router.request(CLIPS, {"model": "ltx", "prompt": "flowers"}))
    assert router.healthy(first["port"]), "recently used runner was evicted"
    assert not router.healthy(second["port"]), "least recently used runner was not evicted"
    assert router.healthy(third["port"]), "new runner did not stay ready"
    restarted = expect_ok(router.request("/v1/generate", transcribe))
    assert router.starts("whisper") == [second["port"], restarted["port"]], router.starts("whisper")
    print("3 GB budget held two runners and evicted the least recently used runner")


def budget(router):
    first = speech(router)
    second = expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    assert not router.healthy(first["port"]), "missing estimate or runner context was omitted from the budget"
    assert healthy_within(router, second["port"]), second
    print("2.5 GB budget charged the missing estimate and both runner contexts")


def oversize(router):
    first = speech(router)
    second = expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    assert not router.healthy(first["port"]), "a model above the budget should run alone"
    assert healthy_within(router, second["port"]), second
    print("models above a 0.5 GB budget load alone instead of failing with memory_limit")


def keep_loaded(router, value):
    expect_ok(router.request(CLIPS, {"model": "ltx", "prompt": "flowers"}, timeout=25 if value == "0" else 20))
    assert (router.state / "keep-loaded").read_text() == value
    print(f"the runner started with ED_LTX_KEEP_LOADED={value}")


def streaming(router):
    speech(router)
    for content, mime, first, last in (
        ("sse", "text/event-stream", b"data: first\n\n", b"data: last\n\n"),
        ("pcm", "audio/pcm", b"first", b"last"),
    ):
        release = router.state / "release"
        if release.exists():
            release.unlink()
        start = time.monotonic()
        with closing(router.stream(content)) as conn:
            response = conn.getresponse()
            assert response.status == 200, (response.status, response.read())
            assert response.getheader("Content-Type").startswith(mime), response.getheaders()
            assert response.getheader("X-Fake-Runner") == "streaming", response.getheaders()
            byte = response.read(1)
            elapsed = time.monotonic() - start
            assert byte == first[:1] and elapsed < 3, f"{mime} first byte took {elapsed:.3f} s"
            print(f"{mime} first byte in {elapsed:.3f} s before the second chunk was released")
            release.touch()
            assert byte + response.read() == first + last, f"{mime} payload changed"

    # Status 200 is sent before the rest is known, so the request list says what went wrong after it.
    assert "error" not in expect_ok(router.request("/v1/requests"))["data"][0]
    for content, error in (("sse-error", "no memory left"), ("sse-stop", "the model runner stopped during the answer")):
        with closing(router.stream(content)) as conn:
            try:
                conn.getresponse().read()
            except http.client.IncompleteRead:
                assert content == "sse-stop"
        listed(router, error)
    (router.state / "release").unlink()
    with closing(router.stream("pcm")) as conn:
        assert conn.getresponse().read(1) == b"f"
    listed(router, "the client left during the answer")


def memory(router):
    """A runner that got no more memory says so only in its log. The answer has to say it, and only for that request."""
    for content in ("memory", "fail"):
        error = expect_error(router.request(SPEECH, {"model": VOICE, "input": content}), 500)
        assert error["message"] == "decode failed" + (": out of memory" if content == "memory" else ""), error
        assert ("smaller precision" in error["hint"]) == (content == "memory"), error
    # A model that resizes each picture of an edit needs memory for them, not for the size asked for.
    picture = base64.b64encode(b"\x89PNG one").decode()
    edit = expect_error(router.request("/v1/generate", {"model": "flux", "prompt": "memory", "inputs": {"image": picture}}), 500)
    assert "fewer pictures" in edit["hint"] and "output_resolution" in edit["hint"], edit
    assert "smaller precision" in expect_error(router.request(IMAGES, {"model": "flux", "prompt": "memory"}), 500)["hint"]
    (router.state / "release").touch()
    with closing(router.stream("sse-memory")) as conn:
        first, last, rest = conn.getresponse().read().decode().split("\n\n")
    assert not rest, rest
    event = json.loads(last.removeprefix("data: "))
    assert first == "data: first" and event["type"] == "error", (first, event)
    assert event["error"]["message"] == "decode failed: out of memory" and "smaller precision" in event["error"]["hint"], event
    listed(router, "decode failed: out of memory")

    # A refusal that does not say what would be accepted gets that as its hint.
    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "instruct"}), 400)
    assert error["param"] == "instructions" and "comma-separated" in error["hint"], error

    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "die"}), 503)
    assert error["message"] == "The model runner stopped: out of memory." and "smaller precision" in error["hint"], error


def memory_larger(router, named):
    """After an out-of-memory error, a precision with larger files is named only if it streams its weights or both
    memory figures were measured."""
    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "memory"}), 500)
    assert (f"{VOICE}:f32 needs about" in error["hint"]) == named, error
    listed = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
    f32 = next(p for p in listed["precisions"] if p["id"] == "f32")
    assert named == bool(f32.get("streams") or f32.get("memory_measured")), listed["precisions"]


def low_memory_larger(router, named):
    """The warning before a load follows the same rule as the out-of-memory hint."""
    router.mirror.flow.set()
    (router.state / "release").touch()  # the text "pcm" has the stand-in runner answer with audio, at once
    # This server serves another model, so the run loads the speech model itself and judges the card's free memory.
    command = [str(router.cli), "run", f"{VOICE}:q8_0", "pcm", "-o", str(router.state / "a.wav"), "--device", "cuda"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, env=router.start["env"])
    assert result.returncode == 0 and f"{VOICE}:q8_0 needs about" in result.stderr, (result.returncode, result.stderr)
    assert (f"{VOICE}:f32" in result.stderr) == named, result.stderr


def memory_load(router):
    """A load can fail with an error that leaves out why, after a line that says memory ran out."""
    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "hello"}), 503)
    assert error["message"].endswith("pipeline load failed: out of memory") and "smaller precision" in error["hint"], error


def queue(router):
    first = speech(router)
    with closing(router.stream("pcm-queue", timeout=30)) as conn, ThreadPoolExecutor(max_workers=1) as executor:
        response = conn.getresponse()
        assert response.status == 200 and response.read(5) == b"first", response.status
        waiting = executor.submit(router.request, SPEECH, {"model": VOICE, "input": "queued"}, timeout=70)
        try:
            # The test-only acknowledgement is emitted only after this runner's waiter enters its queue.
            deadline = time.monotonic() + 15
            while "test: model request queued" not in router.log.read_text(encoding="utf-8", errors="replace"):
                assert router.process.poll() is None and time.monotonic() < deadline, "request was not admitted to the queue"
                assert not waiting.done(), "same-runner request finished before queue admission"
                time.sleep(0.01)
            other = expect_ok(router.request(CLIPS, {"model": "ltx", "prompt": "independent"}, timeout=25))
            assert other["runner"] == RUNNERS["ltx"], other
            assert not waiting.done(), "second request to the same runner bypassed its queue"
        finally:
            (router.state / "release").touch()
        assert response.read() == b"last"
        assert expect_ok(waiting.result(timeout=15))["port"] == first["port"]
    print("Same-runner request waited for the stream while an independent runner replied")


def buffered_upload_lifetime(router):
    origin = "https://app.example.com:8443"

    def start(connection, upload, mode="", stream=False):
        form = (b'--serve-test\r\nContent-Disposition: form-data; name="model"\r\n\r\ntinyasr:q8_0\r\n'
                b'--serve-test\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
                b'Content-Type: audio/wav\r\n\r\n' + upload + b"\r\n")
        if stream:
            form += b'--serve-test\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n'
        connection.request("POST", ASR, form + b"--serve-test--\r\n", {
            "Content-Type": "multipart/form-data; boundary=serve-test", "Origin": origin, "X-Serve-Test-Upload": mode,
            "X-Request-ID": "segmented-fixture",
        })

    def send(upload, mode="", stream=False):
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=25)) as connection:
            start(connection, upload, mode, stream)
            response = connection.getresponse()
            return response.status, response.headers, response.read()

    def check_forwarded(raw, upload, stream=False):
        boundary = raw.split(b"\r\n", 1)[0][2:]
        form = BytesParser(policy=email_policy).parsebytes(
            b"Content-Type: multipart/form-data; boundary=" + boundary + b"\r\n\r\n" + raw)
        fields = {item.get_param("name", header="content-disposition"): item for item in form.iter_parts()}
        recording = fields["file"]
        assert recording.get_filename() == "input.wav" and recording.get_content_type() == "audio/wav"
        assert hashlib.sha256(recording.get_payload(decode=True)).digest() == hashlib.sha256(upload).digest()
        assert fields["model"].get_payload() == RUNNERS["whisper"]
        assert fields["precision_selector"].get_payload() == "tinyasr:q8_0"
        if stream:
            assert fields["stream"].get_payload() == "true"

    def check_capture(mode, upload, stream=False):
        body = (router.state / f"upload-{mode}").read_bytes()
        headers = json.loads((router.state / f"upload-{mode}.headers").read_bytes())
        assert headers == {"content_length": str(len(body)), "origin": origin,
                           "request_id": "segmented-fixture", "te": "x-stream-error"}, headers
        check_forwarded(body, upload, stream)

    upload = b"RIFF\0\x01\r\nretained audio bytes\0" * 1000  # the stand-in returns valid UTF-8 bytes in JSON
    assert "256 MiB" in refused_size(router, ASR, 300_000_000)
    with ThreadPoolExecutor(max_workers=1) as executor:
        held = executor.submit(send, upload, "hold")
        try:
            eventually(lambda: (router.state / "upload-hold").exists(), "the first upload did not reach the runner")
            with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=5)) as connection:
                start(connection, upload, "cancelled")
                eventually(lambda: "test: model request queued" in router.log.read_text(), "the upload was not queued")
            eventually(lambda: "status=499" in router.log.read_text(), "the queued cancellation did not release its lease")
            assert not (router.state / "upload-cancelled").exists(), "the cancelled upload reached the runner"
        finally:
            (router.state / "release").touch()
        status, headers, raw = held.result(timeout=20)
    assert status == 200 and headers.get_all("Access-Control-Allow-Origin") == [origin], (status, headers)
    assert headers["Connection"] == "close"
    check_forwarded(json.loads(raw)["contents"].encode(), upload)
    check_capture("hold", upload)

    status, headers, _ = send(upload, "close")
    assert status == 503 and headers.get_all("Access-Control-Allow-Origin") == [origin], (status, headers)
    check_capture("close", upload)
    status, _, raw = send(upload)
    assert status == 200
    check_forwarded(json.loads(raw)["contents"].encode(), upload)

    status, headers, raw = send(upload, "sse", stream=True)
    assert status == 200 and headers["Content-Type"] == "text/event-stream" and raw == b"data: first\n\ndata: last\n\n"
    check_capture("sse", upload, stream=True)


def two_seats(router):
    def image(prompt):
        return expect_ok(router.request(IMAGES, {"model": "flux", "prompt": prompt}))

    image("load")
    with ThreadPoolExecutor(max_workers=3) as executor:
        try:
            held = [executor.submit(image, "hold")]
            time.sleep(0.2)
            image("second")
            assert not held[0].done(), "the runner answered one request while it held another"
            held.append(executor.submit(image, "hold"))
            time.sleep(0.2)
            waiting = executor.submit(image, "third")
            try:
                waiting.result(timeout=0.2)
            except TimeoutError:
                pass
            else:
                raise AssertionError("a third request went to a runner that takes two")
        finally:
            (router.state / "release").touch()
        for request in (*held, waiting):
            request.result(timeout=20)
    assert len(router.starts("flux")) == 1
    threads = (router.state / "threads-fake-image").read_text()
    assert threads == "4", f"two places, {threads} network threads"
    print("The runner had two requests at once and the third one waited")


def video_alone(router):
    def upscale(kind, prompt):
        return expect_ok(router.request(f"/v1/{kind}s/upscale", {"model": "upscaler", kind: "UklGRg==", "prompt": prompt}))

    def waits_behind(held, *next_one):
        with ThreadPoolExecutor(max_workers=2) as executor:
            try:
                first = executor.submit(upscale, *held)
                time.sleep(0.2)
                second = executor.submit(upscale, *next_one)
                time.sleep(0.5)
                assert not second.done(), f"the {next_one[0]} went to the runner beside the {held[0]}"
            finally:
                (router.state / "release").touch()
            first.result(timeout=20)
            second.result(timeout=20)
        (router.state / "release").unlink()

    upscale("image", "load")
    # A video may be larger than any other request, as a recording may. A picture may not.
    expect_ok(router.request("/v1/videos/upscale", {"model": "upscaler", "video": "A" * 30_000_000, "prompt": "large"}, timeout=240))
    assert "25 MiB" in refused_size(router, "/v1/images/upscale", 30_000_000)
    with ThreadPoolExecutor(max_workers=1) as executor:  # the runner has two places
        try:
            held = executor.submit(upscale, "image", "hold")
            time.sleep(0.2)
            upscale("image", "beside")
            assert not held.done()
        finally:
            (router.state / "release").touch()
        held.result(timeout=20)
    (router.state / "release").unlink()
    waits_behind(("video", "hold"), "image", "next")
    waits_behind(("image", "hold"), "video", "next")
    print("A video had its upscaler to itself")


def recording_seats(router, runner_limit=32):
    """serve counts requests and the runner recordings: one request brings up to 16, and they must not wait there."""
    expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    config = next((router.home / "runners").glob("*whisper*.json"))
    entry = json.loads(config.read_text())["models"][0]
    assert entry["max_inflight"] == runner_limit and "cpu_max_inflight" not in entry, config.read_text()
    print("The runner takes every recording of its requests")


def cpu_seats(router):
    """cpu_max_inflight: on the processor a speech runner takes that many requests at once, and is told so."""
    with closing(router.stream("pcm", device="cpu")) as conn, ThreadPoolExecutor(max_workers=1) as executor:
        response = conn.getresponse()
        assert response.status == 200 and response.read(5) == b"first", response.status
        second = executor.submit(router.request, SPEECH, {"model": VOICE, "input": "second", "device": "cpu"})
        done, _ = wait([second], timeout=3)
        (router.state / "release").touch()
        assert done, "the second request waited"
        assert response.read() == b"last"
        expect_ok(second.result(timeout=20))
    entry = json.loads(next((router.home / "runners").glob(f"*{VOICE}*.json")).read_text())["models"][0]
    assert entry["max_inflight"] == 2 and "cpu_max_inflight" not in entry, entry
    print("A speech model with cpu_max_inflight 2 took two requests at once on the processor")


def devices_seats(router):
    """A speech model with four places gets two requests at once on a graphics card and one after the other on the processor."""
    release = router.state / "release"
    for device, together in (("cuda:0", True), ("cpu", False)):
        release.unlink(missing_ok=True)
        with closing(router.stream("pcm", device=device)) as conn, ThreadPoolExecutor(max_workers=1) as executor:
            response = conn.getresponse()
            assert response.status == 200 and response.read(5) == b"first", (device, response.status)
            second = executor.submit(router.request, SPEECH, {"model": VOICE, "input": "second", "device": device})
            done, _ = wait([second], timeout=3 if together else 0.5)
            release.touch()
            assert bool(done) == together, f"{device}: the second request {'waited' if together else 'did not wait'}"
            threads = (router.state / "threads-fake-tts").read_text()
            assert threads == ("8" if together else "4"), f"{device}: {threads} network threads"
            assert response.read() == b"last"
            expect_ok(second.result(timeout=20))
    print("A speech model with four seats took two requests at once on a GPU and one at a time on the processor")


def overload(router):
    limit = 24
    admitted = 0
    with ExitStack() as connections:
        def send(prompt, model=VOICE):
            conn = connections.enter_context(closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=3)))
            conn.request("POST", SPEECH, json.dumps({"model": model, "input": prompt}),
                         {"Content-Type": "application/json"})
            return conn

        def enqueue(prompt):
            nonlocal admitted
            conn = send(prompt)
            admitted += 1
            # A send on a separate connection can reach the router before an earlier send.
            deadline = time.monotonic() + 20
            while router.log.read_text(encoding="utf-8", errors="replace").count("test: model request queued") < admitted:
                assert router.process.poll() is None and time.monotonic() < deadline, f"the router did not queue {prompt}"
                time.sleep(0.01)
            return conn

        def expect_overloaded():
            start = time.monotonic()
            conn = send("overflow", f"{VOICE}:second")
            response = conn.getresponse()
            assert response.status == 429 and response.getheader("Retry-After") == "1"
            assert json.loads(response.read())["error"]["code"] == "server_overloaded"
            assert time.monotonic() - start < 0.5

        stream = connections.enter_context(closing(router.stream("pcm"))).getresponse()
        assert stream.status == 200 and stream.read(5) == b"first"
        second = connections.enter_context(closing(router.stream("pcm", f"{VOICE}:second"))).getresponse()
        assert second.status == 200 and second.read(5) == b"first"
        waiting = {}
        for i in range(limit):
            prompt = f"queued-{i}"
            waiting[prompt] = enqueue(prompt)
        expect_overloaded()
        for path in ("/health", "/v1/models"):
            start = time.monotonic()
            expect_ok(router.request(path))
            assert time.monotonic() - start < 0.5
        for i in range(20):
            disconnected = waiting.pop(f"queued-{i + 1}")
            disconnected.sock.shutdown(socket.SHUT_RDWR)
            disconnected.close()
        deadline = time.monotonic() + 20
        while router.log.read_text().count("status=499") < 20 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert router.log.read_text().count("status=499") == 20, "the router kept disconnected waiters"
        for i in range(20):
            prompt = f"replacement-{i}"
            waiting[prompt] = enqueue(prompt)
        expect_overloaded()
        (router.state / "release").touch()
        assert stream.read() == b"last"
        assert second.read() == b"last"
        for prompt, conn in waiting.items():
            response = conn.getresponse()
            assert response.status == 200, (prompt, response.status, response.read())
            assert json.loads(response.read())["request"]["input"] == prompt
        forwarded = (router.state / f"request-{RUNNERS[VOICE]}").read_text().splitlines()
        assert forwarded == [f"{SPEECH}\t{prompt}" for prompt in waiting], forwarded
    speech(router, "after overload")


def allowed_origin(router):
    # --allow-origin lets the named pages use the models. They still cannot manage the server, and no other page gets in.
    speech_body = {"model": VOICE, "input": "hello"}
    for origin in ("chrome-extension://abc", "https://app.example.com:8443"):
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
            conn.request("OPTIONS", SPEECH, headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
            response = conn.getresponse()
            response.read()
            assert response.status == 204, (origin, response.status)
            assert response.headers["Access-Control-Allow-Origin"] == origin, response.headers
            conn.request("POST", SPEECH, json.dumps(speech_body), {"Origin": origin, "Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            assert response.status == 200, (origin, response.status)
            assert response.headers["Access-Control-Allow-Origin"] == origin, response.headers
        for method, path, body in (("DELETE", f"/v1/models/{VOICE}:q8_0", None),
                                   ("POST", "/v1/models/unload", {"model": VOICE})):
            error = expect_error(router.send(method, path, body, {"Origin": origin}), 403)
            assert error["code"] == "forbidden_origin_or_host", (path, error)
    # An app in a Docker Desktop container calls this computer by another name. It gets what a named page gets.
    container = {"Host": f"host.docker.internal:{router.port}"}
    expect_ok(router.send("POST", SPEECH, speech_body, container))
    for method, path, body in (("DELETE", f"/v1/models/{VOICE}:q8_0", None),
                               ("POST", "/v1/models/unload", {"model": VOICE}),
                               ("GET", "/v1/requests", None)):
        error = expect_error(router.send(method, path, body, container), 403)
        assert error["code"] == "forbidden_origin_or_host", (path, error)
    # A web page that points this name at this computer sends it as its Origin too, and gets nothing.
    page = {**container, "Origin": f"http://host.docker.internal:{router.port}"}
    assert expect_error(router.send("POST", SPEECH, speech_body, page), 403)["code"] == "forbidden_origin_or_host"
    for origin in ("chrome-extension://abd", "http://app.example.com:8443", "https://app.example.com", "null"):
        error = expect_error(router.send("POST", SPEECH, speech_body, {"Origin": origin}), 403)
        assert error["code"] == "forbidden_origin_or_host", (origin, error)
    # `multimodal stop` sends no Origin, and a page served from this computer may still unload.
    for headers in ({}, {"Origin": "http://localhost:3000"}):
        expect_ok(router.send("POST", "/v1/models/unload", {"model": VOICE}, headers))
    for bad in ("*", "null", "example.com", "https://app.example.com/", "https://*.example.com"):
        result = subprocess.run([str(router.process.args[0]), "serve", "--allow-origin", bad],
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == 1 and "--allow-origin takes one origin" in result.stderr, (bad, result)


def trust(router):
    body = json.dumps({"model": VOICE, "input": "hello"})
    cases = [
        (SPEECH, body, {"Origin": "http://example.invalid", "Content-Type": "text/plain"}, 403),
        (SPEECH, body, {"Content-Type": "text/plain"}, 415),
        (SPEECH, body, {"Content-Type": "application/jsonp"}, 415),
        ("/health", None, {"Host": "example.invalid"}, 403),
        ("/health", None, {"Origin": "http://localhost:80@example.invalid"}, 403),
        ("/health", None, {"Origin": "http://localhost:80/"}, 403),
        ("/health", None, {"Origin": "null"}, 403),
        ("/health", None, {"Origin": "https://[::1]:9000", "Host": "LOCALHOST"}, 200),
        ("/health", None, {"Origin": "http://127.0.0.2:9000"}, 200),
        ("/health", None, {"Origin": "http://[0:0:0:0:0:0:0:1]"}, 200),
        (f"{SPEECH}/stream?model={VOICE}", None, {"Origin": "http://example.invalid",
          "Upgrade": "websocket", "Connection": "Upgrade",
          "Sec-WebSocket-Key": "c2VydmUtdGVzdC1rZXkhIQ==", "Sec-WebSocket-Version": "13"}, 403),
    ]
    for path, data, headers, expected in cases:
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=2)) as conn:
            conn.request("GET" if data is None else "POST", path, data, headers)
            response = conn.getresponse()
            assert response.status == expected, (path, headers, response.status, response.read())
    assert not router.starts(VOICE), "a rejected request loaded a runner"
    expect_ok(router.request(SPEECH, json.loads(body), "Application/JSON; charset=utf-8"))
    cors(router, body)
    result = subprocess.run([str(router.process.args[0]), "serve", "--port", str(router.port)],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 1 and "could not listen" in result.stderr, result


def cors(router, body):
    # A browser page on another local port: preflight, then requests, on one kept-alive connection.
    origin = "http://localhost:3000"
    preflight = {"Origin": origin, "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "authorization,content-type"}
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("OPTIONS", SPEECH, headers=preflight)
        response = conn.getresponse()
        response.read()
        assert response.status == 204, response.status
        assert response.headers["Access-Control-Allow-Origin"] == origin, response.headers
        assert response.headers["Access-Control-Allow-Methods"] == "GET, POST", response.headers
        assert response.headers["Access-Control-Allow-Headers"] == "authorization,content-type", response.headers
        assert response.headers["Connection"] != "close", response.headers
        # The 404 closes the connection, so it goes last.
        for path, data, expected in (("/v1/models", None, 200), (SPEECH, body, 200), ("/v1/unknown", None, 404)):
            conn.request("GET" if data is None else "POST", path, data,
                         {"Origin": origin, "Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            assert response.status == expected, (path, response.status)
            assert response.headers.get_all("Access-Control-Allow-Origin") == [origin], (path, response.headers)
            assert response.headers["Vary"] == "Origin", (path, response.headers)
            assert response.headers["Access-Control-Expose-Headers"] == "Retry-After", (path, response.headers)
    for method, headers, expected in (("OPTIONS", {**preflight, "Origin": "http://example.invalid"}, 403),
                                      ("GET", {}, 200)):
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=2)) as conn:
            conn.request(method, "/health", headers=headers)
            response = conn.getresponse()
            response.read()
            assert response.status == expected, (headers, response.status)
            assert response.headers["Access-Control-Allow-Origin"] is None, response.headers


def interrupt(router):
    """Ctrl-C ends a command that waits for its runner, and a server that waits for the rest of a request."""
    stop = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
    router.mirror.flow.set()
    command = [str(router.cli), "run", VOICE, "slow", "-o", str(router.state / "a.wav"), "--threads", "1"]
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True, **router.start) as run:
        deadline = time.monotonic() + 8
        while not (router.state / "slow").exists():
            assert run.poll() is None and time.monotonic() < deadline, run.stderr.read()
            time.sleep(0.02)
        run.send_signal(stop)
        assert run.wait(timeout=20) == 130 and "interrupted" in run.stderr.read()
    with socket.create_connection(("127.0.0.1", router.port)) as conn:
        conn.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: a")
        time.sleep(0.3)
        router.process.send_signal(stop)
        assert router.process.wait(timeout=20) == 130


def run_command(router, *args, env=None, audio_bytes=b"RIFF"):
    """`multimodal run whisper` on a recording: the port of the runner that answered, and what it wrote on stderr."""
    audio, out = router.state / "a.wav", router.state / "out.json"
    audio.write_bytes(audio_bytes)
    command = [str(router.cli), "run", "whisper", str(audio), "-o", str(out), *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, env={**router.start["env"], **(env or {})})
    assert result.returncode == 0, (args, result.returncode, result.stderr)
    return json.loads(out.read_text())["port"], result.stderr


def playground_env(router, port):
    # Test builds use this port, record the browser URL and shorten the helper's five minutes to one second.
    env = dict(router.start["env"], MULTIMODAL_TEST_PLAYGROUND_PORT=str(port), MULTIMODAL_SYSTEM_ROOT=str(router.state))
    for name in ("CI", "SSH_TTY", "SSH_CLIENT", "SSH_CONNECTION", "MULTIMODAL_MCP_CALL"):
        env.pop(name, None)
    return env


PORT_CLAIMS = []  # held until this process ends


def port_for_later():
    """A free port for a server that starts a little later. It is below the range that bind(0) picks from, and a UDP
    socket holds its number while this test runs, so no test beside this one picks it too and reads the other's server."""
    while True:
        port = random.randrange(20000, 30000)
        claim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # apart from the TCP port that the server takes
        try:
            claim.bind(("127.0.0.1", port))
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        except OSError:
            claim.close()
            continue
        PORT_CLAIMS.append(claim)
        return port


@contextmanager
def moved_playground(router, port):
    """The page of a bare `run` that finds its port in use."""
    log = router.home / "browser.log"
    process = subprocess.Popen([router.cli, "run"], env=playground_env(router, port), stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    try:
        deadline = time.monotonic() + 10
        while not (log.exists() and log.read_text().endswith("\n")):
            assert time.monotonic() < deadline and process.poll() is None, "no page on a free port"
            time.sleep(0.05)
        moved = int(log.read_text().splitlines()[-1].rsplit(":", 1)[1].strip("/"))
        assert port < moved <= port + 10 or port > 65525, moved  # near by, so that the browser finds its results again
        yield SimpleNamespace(port=moved)
    finally:
        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        process.communicate(timeout=10)
        log.unlink(missing_ok=True)


def playground(router):
    """Only open a page after binding it. The API alone and an explicit serve never open a browser."""
    log = router.home / "browser.log"
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        env = playground_env(router, port)
        for args in (["--run-playground"], ["run", "--no-ui"], ["run", "--no-ui", "--json"]):
            failed = subprocess.run([router.cli, *args], env=env, capture_output=True, timeout=10)
            assert failed.returncode == 1 and not log.exists(), failed
            assert (b"missing model" if "--json" in args else b"could not listen") in failed.stderr, failed
        if os.name != "nt":  # another run that looks for a page at the same moment is not a server
            import fcntl
            with open(router.home / "serve" / f"{port}.page.lock") as looking:
                fcntl.flock(looking, fcntl.LOCK_SH)
                failed = subprocess.run([router.cli, "--run-playground"], env=env, capture_output=True, timeout=10)
                assert failed.returncode == 1 and not log.exists(), failed
        occupied.setblocking(False)
        with suppress(BlockingIOError):
            occupied.accept()[0].close()
            raise AssertionError("a different program received a connection")

        # Bare `run` moves to a free port and opens that one.
        with moved_playground(router, port) as page:
            assert "other_server" not in expect_ok(Router.request(page, "/v1/system"))

    stop = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT

    def first_event(page):
        with closing(http.client.HTTPConnection("127.0.0.1", page.port, timeout=10)) as conn:
            conn.request("GET", "/v1/events")
            return json.loads(conn.getresponse().readline().removeprefix(b"data: "))["type"]

    @contextmanager
    def start(*args, **changes):
        page = SimpleNamespace(port=port_for_later())
        env = playground_env(router, page.port)
        if args[0] == "serve":
            args += ("--port", str(page.port))
        flags = router.start["creationflags"]
        with subprocess.Popen([router.cli, *args], env={**env, **changes}, creationflags=flags,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            try:
                assert healthy_within(router, page.port)
                yield process, page
            finally:
                if process.poll() is None:
                    try:
                        process.send_signal(stop)
                        process.wait(timeout=6)
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                        raise

    # The page says that another multimodal server has the port, while that one runs and has a page.
    for flags in ((), ("--no-ui",)):
        with start("serve", *flags) as (process, other), moved_playground(router, other.port) as page:
            said = lambda: expect_ok(Router.request(page, "/v1/system")).get("other_server")
            assert said() == (None if flags else other.port), said()
            process.send_signal(stop)
            process.wait(timeout=6)
            assert said() is None, "the page names a server that has ended"

    with start("run") as (process, page):
        url = f"http://127.0.0.1:{page.port}/"
        assert get(page, "/")[0] == 200
        time.sleep(1.3)  # foreground mode stays up, even with no page open
        assert router.healthy(page.port) and log.read_text().splitlines() == [url]
        # A later model run opens the same page again.
        again = subprocess.run([router.cli, "--run-playground"], env=playground_env(router, page.port),
                               capture_output=True, timeout=10)
        assert again.returncode == 0 and log.read_text().splitlines() == [url, url], again
        process.send_signal(stop)
        output = process.communicate(timeout=6)[0]
        assert process.returncode == 130 and url[:-1] in output and "Ctrl+C" in output, output
        assert "GET /" not in output, output  # its files do not push the address off the terminal
    log.unlink()
    with start("ui") as (process, page):  # `multimodal ui` is bare `run`: the same page
        assert get(page, "/")[0] == 200 and get(page, "/v1/models")[0] == 200
        process.send_signal(stop)
        assert process.communicate(timeout=6)[0] is not None
    extra = subprocess.run([router.cli, "ui", "model"], capture_output=True, timeout=10)
    assert extra.returncode != 0 and b"ui takes no other arguments" in extra.stderr, extra
    log.unlink()
    with start("run", "--no-ui") as (process, page):
        assert get(page, "/")[0] == 404 and get(page, "/v1/models")[0] == 200
        process.send_signal(stop)
        assert "open " not in process.communicate(timeout=6)[0]
    with start("run", "-v", "--no-ui") as (process, page):
        assert get(page, "/v1/models")[0] == 200
        process.send_signal(stop)
        assert "GET /v1/models" in process.communicate(timeout=6)[0]
    with start("run", SSH_CONNECTION="remote") as (_, page):
        assert get(page, "/")[0] == 200
    with start("serve") as (_, page):
        assert get(page, "/")[0] == 200 and first_event(page) == "loaded"
    assert not log.exists()
    with start("--run-playground") as (process, page):
        assert first_event(page) == "temporary"
        with events(page):
            time.sleep(1.3)
            assert router.healthy(page.port) and log.read_text().splitlines() == [f"http://127.0.0.1:{page.port}/"]
            assert not (router.home / "serve" / f"{page.port}.json").exists()
            if sys.platform == "linux":  # it leaves the caller's folder, so that a USB stick can be taken out
                assert os.readlink(f"/proc/{process.pid}/cwd") == "/"
        # A download belongs to the server even after the tab closes.
        expect_accepted(Router.send(page, "POST", "/v1/models/pull", {"model": VOICE}))
        try:
            time.sleep(1.3)
            assert process.poll() is None
        finally:
            router.mirror.flow.set()
        assert process.wait(timeout=8) == 0
        assert (router.files / Mirror.asset).read_bytes() == Mirror.payload
    if hasattr(signal, "SIGSTOP"):  # the computer sleeps: the page gets its time again, then the server ends as before
        with start("--run-playground") as (process, _):
            time.sleep(0.3)
            process.send_signal(signal.SIGSTOP)
            time.sleep(1.5)
            process.send_signal(signal.SIGCONT)
            time.sleep(0.5)
            assert process.poll() is None, "the server ended as soon as the computer woke up"
            assert process.wait(timeout=5) == 0


def run_playground(router):
    """A real foreground terminal opens one local page after success, without passing any model or file name."""
    router.mirror.flow.set()
    port = port_for_later()
    env = playground_env(router, port)
    log = router.home / "browser.log"
    audio, out = router.state / "private recording.wav", router.state / "out.json"
    audio.write_bytes(b"RIFF")
    command = [str(router.cli), "run", "whisper", str(audio), "-o", str(out)]
    captured = subprocess.run(command, capture_output=True, env=env, timeout=15)
    assert captured.returncode == 0 and json.loads(out.read_text())["port"], captured

    def terminal(*args, failed=False, **changes):
        # Set the controlling terminal in a fresh interpreter. The parent has a thread running the fixture mirror.
        session = ("import fcntl, os, sys, termios; os.setsid(); fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
                   "os.execv(sys.argv[1], sys.argv[1:])")
        out.unlink(missing_ok=True)
        master, slave = os.openpty()

        def drain():  # macOS keeps a process from exiting until its terminal output is read.
            with suppress(OSError):
                while os.read(master, 4096):
                    pass

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            result = subprocess.run([sys.executable, "-c", session, *command, *args], stdin=slave, stdout=slave,
                                    stderr=slave, env={**env, **changes}, timeout=15)
            if failed:
                assert result.returncode > 0 and not out.exists(), result
            else:
                assert result.returncode == 0 and json.loads(out.read_text())["port"], result
        finally:
            os.close(slave)
            reader.join(5)
            os.close(master)

    terminal("--no-ui")
    terminal("--set", "unknown_parameter=1", failed=True)
    terminal("--json")
    terminal("--quiet")
    terminal(SSH_TTY="remote")
    assert not log.exists()

    lock = router.home / "serve" / f"{port}.page.lock"  # the helper holds it while it shows the page

    def shows_page():
        import fcntl
        if not lock.exists():
            return False
        with open(lock) as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def no_page():
        if shows_page():
            return "the helper started but does not answer"
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                return "another program took the helper's port"
        return "the helper ended early" if lock.exists() else "the helper never started to serve"

    # The recorded "browser" is a pipe. The helper writes the address before its idle time starts, and that write waits
    # for a reader: the helper cannot end before this test has its page open, however long the command takes to exit
    # (ThreadSanitizer adds a second, which is the helper's whole idle time here).
    os.mkfifo(log)
    browser = None
    try:
        terminal()
        assert healthy_within(router, port, 20), no_page()
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=20)) as tab:
            tab.request("GET", "/v1/events")  # an open page holds this stream
            with closing(tab.getresponse()) as events:  # it owns the socket: closing only `tab` keeps it open
                first = json.loads(events.readline().removeprefix(b"data: "))
                assert first["type"] == "temporary", "another server has the helper's port"
                assert shows_page()
                browser = os.open(log, os.O_RDONLY | os.O_NONBLOCK)  # lets the helper go on
                status = "the helper ended early, with the page open"
                with suppress(OSError):
                    status = get(SimpleNamespace(port=port), "/")[0]
                assert status == 200, status
        eventually(lambda: not shows_page(), "the detached helper did not exit after the page closed", 20)
        assert not router.healthy(port)
        assert os.read(browser, 4096) == f"http://127.0.0.1:{port}/\n".encode(), "the page was not opened once"
    finally:
        if browser is None:  # a failed test must not leave a helper waiting for a reader
            browser = os.open(log, os.O_RDONLY | os.O_NONBLOCK)
        log.unlink()
        os.close(browser)


def bare_name(router):
    """A model named without a precision: the default if it is downloaded, else the largest downloaded one below it."""
    def put(name, data=b"fake GGUF"):
        (router.files / name).parent.mkdir(parents=True, exist_ok=True)
        (router.files / name).write_bytes(data)

    def taken(query="", model="whisper"):
        entry = next(m for m in expect_ok(router.request("/v1/models" + query))["data"] if m["id"] == model)
        return entry["default_precision"], entry["precision"]

    def used(*args):
        log = subprocess.run([str(router.cli), "run", "whisper", str(router.state / "a.wav"), "-o", str(router.state / "a.json"), *args],
                             capture_output=True, text=True, timeout=15, env=router.start["env"])
        assert log.returncode == 0 or "iphone" in args, log
        return [line for line in log.stderr.splitlines() if "which is downloaded" in line], log.stdout

    (router.state / "a.wav").write_bytes(b"RIFF")
    missing = lambda reply: expect_error(reply, 503)["message"]
    note = "note     using {}, which is downloaded; the default is f16"
    assert taken() == taken("?device=cpu") == ("f16", "f16")  # nothing is downloaded
    assert missing(recording(router)) == "whisper:f16 is not pulled"
    put(WHISPER_FILE.format("f32"))  # larger than the default: it may not fit
    made = router.home / "converted/whisper/nvfp4"
    made.mkdir(parents=True)
    (made / "weights.bin").write_bytes(b"x")
    assert taken() == taken("?device=cpu") == ("f16", "f16")
    assert missing(recording(router)) == "whisper:f16 is not pulled"

    # Only q4_k is here. A download of the default that stopped half-way changes nothing.
    put(Mirror.asset, Mirror.payload)
    put(WHISPER_FILE.format("f16") + ".part")
    assert taken() == taken("?device=cpu") == ("f16", "q4_k")
    first = expect_ok(recording(router))["port"]
    assert expect_ok(recording(router))["port"] == expect_ok(recording(router, model=b"whisper:q4_k"))["port"] == first
    assert missing(recording(router, model=b"whisper:q8_0")) == "whisper:q8_0 is not pulled"  # one that is named is not changed
    assert used()[0] == [note.format("q4_k")] and used("--quiet")[0] == []
    said, report = used("--json")
    assert said == [] and json.loads(report)["precision"] == "q4_k", (said, report)
    assert len(router.starts("whisper")) == 1, "a run did not use the server's copy"
    assert used("--threads", "1")[0] == [note.format("q4_k")]  # which the server was not started with
    assert len(router.starts("whisper")) == 2, router.starts("whisper")
    assert router.mirror.ranges == [], "a run downloaded something"
    # The model that says who spoke is found the same way.
    form = b"".join(b'--t\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % field
                    for field in ((b"model", b"whisper"), (b"diarizer", b"speakers")))
    form += b'--t\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nRIFF\r\n--t--\r\n'
    router.request(ASR, form, "multipart/form-data; boundary=t")
    log = router.log.read_text(encoding="utf-8")
    for model in ("whisper", "speakers"):
        assert log.count(note.format("q4_k").replace("using", model + ": using")) == 1, log

    assert used("--device", "iphone")[0] == [note.format("q4_k")]
    put(WHISPER_FILE.format("q8_0"))  # comes before q4_k
    assert taken() == taken("?device=cpu") == ("f16", "q8_0")

    # Pull and delete mean the default. Once it is downloaded, so does everything else.
    assert expect_accepted(router.send("POST", "/v1/models/pull", {"model": "whisper"}))["model"] == "whisper:f16"
    eventually(lambda: router.send("POST", "/v1/models/pull/cancel", {"model": "whisper"})[0] == 404, "the download did not stop")
    put(WHISPER_FILE.format("f16"))
    assert taken() == taken("?device=cpu") == ("f16", "f16")
    status, deleted = router.send("DELETE", "/v1/models/whisper")
    assert (status, deleted["id"]) == (200, "whisper:f16") and (router.files / Mirror.asset).exists(), deleted

    # A picture's text encoder counts: a precision is downloaded with the one that the request names.
    draw = lambda **more: router.request("/v1/generate", {"model": "flux", "prompt": "a kite", **more})
    assert taken(model="flux") == ("bf16", "q8_0")
    expect_ok(draw())
    expect_ok(draw(text_encoder="q4_k"))
    (router.files / "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf").unlink()
    assert missing(draw(text_encoder="q4_k")) == "flux:bf16 is not pulled"
    expect_ok(draw())
    print("A model name alone used what was downloaded")


def terminal_output(router):
    """In a terminal the redrawn lines fit the window, also after it narrows, and a written file is named once."""
    import fcntl, select, struct, termios
    env = router.start["env"]

    def terminal(*args, columns=80, meanwhile=None, fails=False, **streams):
        master, slave = os.openpty()
        resize = lambda width: fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, width, 0, 0))
        resize(columns)
        seen = bytearray()

        def read(seconds):
            if select.select([master], [], [], seconds)[0]:
                seen.extend(os.read(master, 4096))
                return True
            return False

        process = subprocess.Popen([str(router.cli), *args], env=env, stdin=subprocess.DEVNULL,
                                   stdout=streams.get("stdout", slave), stderr=slave)
        try:
            if meanwhile:
                meanwhile(read, resize, seen)
            deadline = time.monotonic() + 20
            while process.poll() is None:
                assert time.monotonic() < deadline, bytes(seen)
                read(0.05)
            while read(0.1):
                pass
            piped = process.stdout.read().decode() if process.stdout else ""
            assert bool(process.returncode) == fails, (args, bytes(seen))
            return seen.decode(), piped
        finally:
            process.kill()
            os.close(slave)
            os.close(master)

    def narrow(read, resize, seen):
        deadline = time.monotonic() + 10
        while b"pulling" not in seen:  # the mirror holds the rest of the file back
            assert time.monotonic() < deadline, bytes(seen)
            read(0.05)
        resize(20)
        seen.extend(b"<narrowed>")
        router.mirror.flow.set()

    shown, _ = terminal("pull", VOICE, columns=40, meanwhile=narrow)
    before, after = shown.split("<narrowed>")
    drawn = lambda text: [line for line in re.split(r"[\r\n]+", text) if line.startswith("pulling")]
    assert drawn(before) and all(len(line) < 40 and "%" in line for line in drawn(before)), shown
    assert drawn(after) and all(len(line) < 20 for line in drawn(after)), shown

    audio, out = router.state / "one.wav", router.state / "out.json"
    audio.write_bytes(b"RIFF")
    command = ("run", "whisper", str(audio), "--no-ui", "-o", str(out))
    shown, _ = terminal(*command)
    assert shown.count(str(out)) == 1, shown
    shown, piped = terminal(*command, stdout=subprocess.PIPE)
    assert piped.strip() == str(out) and shown.count(str(out)) == 1, (shown, piped)

    # The line that counts the seconds of a request. This stand-in's reply is no audio, so the run fails after it.
    shown, _ = terminal("run", VOICE, "work 1500", "--no-ui", "-o", str(router.state / "said.wav"), columns=20, fails=True)
    counted = [line for line in re.split(r"[\r\n]+", shown) if line.startswith("speaking") or (line and not line.strip())]
    assert counted and all(len(line) < 20 for line in counted), shown

    slip = subprocess.run([str(router.cli), "rnu"], env=env, capture_output=True, text=True, timeout=15)
    assert slip.returncode == 1 and "did you mean multimodal run?" in slip.stderr, slip


def run_uses_server(router):
    """`run` sends its work to this computer's server, which keeps the model loaded, and runs alone when it cannot."""
    router.mirror.flow.set()
    loads = lambda: len(router.starts("whisper"))
    first, log = run_command(router)
    again, again_log = run_command(router)
    assert first == again == router.starts("whisper")[0] and loads() == 1, (first, again, router.starts("whisper"))
    assert "using    multimodal serve" in log and "loaded " in log and "loaded " not in again_log, (log, again_log)
    named, _ = run_command(router, "--device", "cpu")
    assert named == first and loads() == 1, "the server's own device is the same copy of the model"
    # A model too large for this computer is warned about once, however many recordings the server takes.
    path = Path(router.start["env"]["MULTIMODAL_CATALOG_DIR"]) / "whisper.json"
    manifest = path.read_text(encoding="utf-8")
    large = json.loads(manifest)
    large["precisions"]["q8_0"]["memory_gb"] = 100000
    path.write_text(json.dumps(large), encoding="utf-8")
    command = [str(router.cli), "run", "whisper", "-o", str(router.state / ".json")]
    for name in ("one.wav", "two.wav"):
        (router.state / name).write_bytes(b"RIFF")
        command.append(str(router.state / name))
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, env=router.start["env"])
    path.write_text(manifest, encoding="utf-8")
    assert result.returncode == 0 and result.stderr.count("warning:") == 1 and loads() == 1, result
    # Settings the server does not have, a graphics card list it does not have, and the model's own log: all run alone.
    for args, env, why in ((["--threads", "1"], None, "started with other settings"),
                           ([], {"CUDA_VISIBLE_DEVICES": "7"}, "started with other settings"),
                           (["--verbose"], None, "")):
        before = loads()
        port, log = run_command(router, *args, env=env)
        assert port != first and loads() == before + 1 and why in log and "using    multimodal serve" not in log, (args, env, log)

    # Ctrl-C leaves the server and its model.
    stop = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
    command = [str(router.cli), "run", VOICE, "slow", "-o", str(router.state / "b.wav")]
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True, **router.start) as run:
        deadline = time.monotonic() + 8
        while not (router.state / "slow").exists():
            assert run.poll() is None and time.monotonic() < deadline, run.stderr.read()
            time.sleep(0.02)
        run.send_signal(stop)
        assert run.wait(timeout=20) == 130
        log = run.stderr.read()
    assert "using    multimodal serve" in log and "interrupted" in log, log
    assert router.healthy(router.port) and router.healthy(router.starts(VOICE)[0]) and len(router.starts(VOICE)) == 1

    # A server that was killed leaves its file, which names nobody.
    router.process.kill()
    router.process.wait()
    assert list((router.home / "serve").glob("*.json")), "a killed server cannot remove its file"
    before = loads()
    _, log = run_command(router)
    assert loads() == before + 1 and "multimodal serve" not in log, log
    print("run used the server's loaded model, and ran by itself when the server could not or was gone")


def run_short_card(router):
    """A server's model fills the card: `run` still sends its work to that copy. A run that loads alone takes the CPU."""
    router.mirror.flow.set()
    (router.state / "release").touch()  # the text "pcm" has the stand-in runner answer with audio, at once

    def run(model, given, out):
        command = [str(router.cli), "run", model, given, "-o", str(router.state / out)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=15, env=router.start["env"])
        assert result.returncode == 0, (command, result.returncode, result.stderr)
        return result.stderr

    run(VOICE, "pcm", "a.wav")
    (router.state / "held").touch()  # the card now has little free: the server's copy is what holds it
    log = run(VOICE, "pcm", "b.wav")
    assert "using    multimodal serve" in log and "on the CPU" not in log, log
    assert len(router.starts(VOICE)) == 1, ("the server loaded a second copy", router.starts(VOICE))
    # A model that this server does not serve: the run loads it itself, and the card has no room for it.
    (router.state / "c.wav").write_bytes(b"RIFF")
    log = run("whisper", str(router.state / "c.wav"), "c.json")
    assert "did not take it" in log and "on the CPU: this GPU does not have enough free memory for it" in log, log
    assert "whisper:q8_0 on CPU" in log, log
    print("run shared the server's copy on a full card, and took the CPU when it loaded by itself")


def run_refused(router):
    router.mirror.flow.set()
    # A finite data declaration with one complete sample still present.
    header = struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", 40, b"WAVEfmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", 4)
    port, log = run_command(router, audio_bytes=header + b"\x01\x00")
    assert port == router.starts("whisper")[0] and "did not take it" in log and "unavailable on this router" in log, log
    assert log.count("WAV file 'a.wav' is truncated") == 1, log
    print("run loaded the model itself after the server refused it")


def picture(router, prompt="kite"):
    return router.request(IMAGES, {"model": "flux", "prompt": prompt})


def words(router):
    return router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}})


def clip(router):
    return router.request(CLIPS, {"model": "ltx", "prompt": "flowers"})


def eventually(done, what, timeout=6):
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def at_work(router, model):
    models = expect_ok(router.request("/v1/models/loaded"))["data"]
    return any(entry["id"].startswith(model) and entry["state"] == "busy" for entry in models)


def waits(router, model, count=1):
    """Until `count` requests for this model have said in the server's log that they wait for memory."""
    eventually(lambda: router.log.read_text().count(f"waiting  {model}") >= count, f"{model} does not wait")


@contextmanager
def within(router, limit_gb, runners):
    """While this runs, the loaded models never count more than the limit, and no more than `runners` processes answer."""
    over, stop = [], threading.Event()

    def watch():
        while not stop.wait(0.005):
            models = expect_ok(router.request("/v1/models/loaded"))["data"]
            alive = [(model, RUNNERS[model], port) for model in RUNNERS
                     for port in router.starts(model)[-1:] if router.healthy(port)]
            # Asking takes time, on Windows 0.3 s for a port where nothing listens, so one runner may end and another
            # start in between. Those that also answer a second time were all there at the same moment.
            alive = [(model, family, port) for model, family, port in alive if router.healthy(port)]
            endpoints = {port for _, _, port in alive}
            if sum(model["memory_gb"] for model in models) > limit_gb + 0.01 or len(endpoints) > runners:
                over.append((models, alive))

    with ThreadPoolExecutor(1) as pool:
        watching = pool.submit(watch)
        try:
            yield
        finally:
            stop.set()
        watching.result()
    assert not over, over[0]


def queue_behind_picture(router, pool):
    # A newly loaded runner gets as long as its load took before it has to yield memory.
    log = lambda: router.log.read_text(encoding="utf-8", errors="replace")
    eventually(lambda: "test: model held for memory flux:q8_0" in log(), "Flux was not held for memory")
    queued = "test: model request queued"
    before = log().count(queued)
    later = pool.submit(picture, router)
    eventually(lambda: log().count(queued) > before, "the later Flux request was not queued")
    return later


def memory_turns(router):
    """Each model counts 1.5 GB of 2 GB. A request for another model than the one at work waits for it to finish."""
    go = lambda name: (router.state / name).touch()
    with ThreadPoolExecutor(8) as pool, within(router, 2, 1):
        held = pool.submit(picture, router, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        waiting = [pool.submit(speech, router)]
        waits(router, VOICE)
        waiting.append(pool.submit(words, router))
        waits(router, "whisper")
        # What can never be answered does not wait.
        began = time.monotonic()
        assert expect_error(clip(router), 503)["code"] == "model_not_pulled"
        expect_error(router.request(SPEECH, {"model": "unknown", "input": "hello"}), 404)
        assert time.monotonic() - began < 1, "a request that cannot be answered waited"
        waiting.append(queue_behind_picture(router, pool))
        assert not held.done() and all(not request.done() for request in waiting) and not router.starts(VOICE)
        go("one")
        expect_ok(held.result())
        waiting[0].result()  # speech checks HTTP success
        expect_ok(waiting[1].result())
        expect_ok(waiting[2].result())
        reserve = "test: model reserved memory "
        log = router.log.read_text(encoding="utf-8", errors="replace")
        order = [line.removeprefix(reserve) for line in log.splitlines() if line.startswith(reserve)]
        assert order == ["flux:q8_0", f"{VOICE}:q8_0", "whisper:q8_0", "flux:q8_0"], order
        starts = [len(router.starts(model)) for model in ("flux", VOICE, "whisper")]
        assert starts == [2, 1, 1], starts

        # A stream is whole before its model gives way.
        with closing(router.stream("pcm")) as conn:
            response = conn.getresponse()
            assert response.read(5) == b"first"
            waiting = pool.submit(picture, router)
            waits(router, "flux", 2)
            time.sleep(0.2)
            assert not waiting.done()
            go("release")
            assert response.read() == b"last"
        expect_ok(waiting.result())
    said = [line for line in router.log.read_text().splitlines() if line.startswith("waiting  ")]
    assert said[0] == f"waiting  {VOICE}:q8_0 for the memory of flux:q8_0", said
    print("Models that do not fit together took turns, in the order of their requests")


def memory_batch(router):
    """Four models take turns under load, and loading (0.3 s) must not take most of the time. One cannot load at all."""
    with ThreadPoolExecutor(32) as pool, within(router, 2, 1):
        ask = {VOICE: lambda: expect_ok(router.request(SPEECH, {"model": VOICE, "input": "work 40"})),
               "flux": lambda: expect_ok(picture(router, "work 40")), "whisper": lambda: expect_ok(words(router)),
               "ltx": lambda: expect_error(clip(router), 503)}
        loads = lambda: sum(len(router.starts(model)) for model in RUNNERS)
        # Requests that take turns in arriving are answered model by model.
        began = time.monotonic()
        together = [pool.submit(ask[model]) for _ in range(6) for model in (VOICE, "flux", "whisper")]
        for request in together:
            request.result()
        assert loads() <= 9, f"{loads()} loads for {len(together)} requests"
        pace = (time.monotonic() - began) / loads()

        # Nobody waits for longer than the turns of the others take, however many requests these get. A turn is counted by
        # its load, because a busy computer stretches its seconds. A request is answered in the next turn of its model,
        # the fourth at most, or in the one after that if this turn is too short for all eight users. Two more can start
        # while the turns are counted. Three turns of every model take about as long as 13 loads above took, and 25 if the
        # turns are four times too long.
        turns = lambda: {model: len(router.starts(model)) for model in ask}
        before, until = turns(), time.monotonic() + max(14, 22 * pace)
        rounds = lambda: min(count - before[model] for model, count in turns().items())
        waited, served = dict.fromkeys(ask, 0), dict.fromkeys(ask, 0)

        def user(model):
            while rounds() < 3 and time.monotonic() < until:
                began = loads()
                ask[model]()
                waited[model] = max(waited[model], loads() - began)
                served[model] += 1

        users = [pool.submit(user, model) for model, count in ((VOICE, 8), ("flux", 4), ("whisper", 1), ("ltx", 1))
                 for _ in range(count)]
        while rounds() < 3 and time.monotonic() < until:
            time.sleep(0.01)
        in_time = rounds()  # the requests that are still under way take more turns
        for request in users:
            request.result()
        assert in_time >= 3 and max(waited.values()) <= 10, (in_time, waited, served)
        taken = loads() - sum(before.values())
        assert (served[VOICE] + served["flux"]) / taken > 1.5, (served, taken)
    print(f"answers {served} in {taken} turns, waited for up to {waited} turns")


def memory_one_by_one(router):
    """Loading takes 0.3 s here. Clients that send one request after the other must not pay that for each answer."""
    def ask(path, body):
        began = time.monotonic()
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            assert response.status == 200, (response.status, response.read())
            response.read()
            load = response.getheader("Server-Timing", "load;dur=0").removeprefix("load;dur=")
        return time.monotonic() - began, float(load) / 1000

    talk = lambda text="work 20": ask(SPEECH, {"model": VOICE, "input": text})
    paint = lambda text="work 20": ask(IMAGES, {"model": "flux", "prompt": text})
    loads = lambda: sum(len(router.starts(model)) for model in RUNNERS)
    with ThreadPoolExecutor(4) as pool, within(router, 2, 1):
        until = time.monotonic() + 5

        def user(send):
            count = 0
            while time.monotonic() < until:
                send()
                count += 1
            return count

        served = [one.result() for one in [pool.submit(user, talk), pool.submit(user, paint)]]
        assert min(served) > 5 and sum(served) > 3 * loads(), f"{served} answers with {loads()} loads"

        # One client that changes the model each time waits only a moment longer than loading takes.
        talk()
        for send in (paint, talk) * 2:
            took, load = send()
            assert load >= 0.3 and took - load < 0.6, (took, load)

        # The load time does not count the wait for another model.
        held = pool.submit(paint, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        before = router.log.read_text().count(f"waiting  {VOICE}")
        waiting = pool.submit(talk)
        waits(router, VOICE, before + 1)
        time.sleep(1)
        (router.state / "one").touch()
        held.result()
        took, load = waiting.result()
        assert load >= 0.3 and took - load > 0.9, (took, load)
    print(f"answers {served}; a wait of {took:.1f} s for a load of {load:.1f} s")


def memory_session(router):
    """What a live session sends while it waits for its model is kept, and does not hide that its client has left. The
    limit is two waiting requests."""
    update = json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "transcription": {"model": "whisper"}}}}}).encode()
    audio = [bytes([65 + i % 26]) * 60000 for i in range(30)]

    class Left(Exception):
        pass

    def session(frames, ready=lambda: None, leave=False):
        with suppress(Left), ws_connect(router, "/v1/realtime") as (conn, stream):
            assert json.loads(ws_frame(stream)[1])["type"] == "session.created"
            ws_send(conn, 1, update)
            for frame in frames:
                ws_send(conn, 1, frame)
            ready()
            if leave:
                raise Left
            assert json.loads(ws_frame(stream)[1])["type"] == "session.waiting"
            return [ws_frame(stream)[1] for _ in range(1 + len(frames))]

    def said():
        return router.log.read_text().count("waiting  whisper")

    def left(count):
        eventually(lambda: router.log.read_text().count("status=101") >= count, "a session whose client left still waits")

    with ThreadPoolExecutor(4) as pool, within(router, 2, 1):
        held = pool.submit(picture, router, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        for turn, frames in ((1, audio[:1]), (2, audio)):
            both, before = threading.Barrier(3, timeout=20), said()
            gone = [pool.submit(session, frames, lambda: (both.wait(), both.wait()), True) for _ in range(2)]
            both.wait()
            waits(router, "whisper", before + 1)
            time.sleep(0.2)
            assert expect_error(words(router), 429)["code"] == "server_overloaded"
            both.wait()
            for one in gone:
                one.result()
            left(2 * turn)
        before, sent = said(), threading.Event()
        stays = pool.submit(session, audio, sent.set)
        waits(router, "whisper", before + 1)
        # It reads nothing until it has sent all, so the echoes must not start before that: macOS buffers too little.
        assert sent.wait(20), "the session could not send while it waited"
        time.sleep(0.5)
        assert not stays.done() and not router.starts("whisper"), "a session whose client left had its model loaded"
        (router.state / "one").touch()
        expect_ok(held.result())
        assert stays.result() == [update, *audio], "the session lost what it sent while it waited"
        assert len(router.starts("whisper")) == 1
    print("Sessions whose clients left gave up their places, and one that stayed lost nothing")


def memory_gone(router):
    """The limit is two waiting requests. Those that wait for memory count, and leave when their client does."""
    def left(count):
        eventually(lambda: router.log.read_text().count("status=499") == count, "a client that left still waits")

    def ask(model, text):
        conn = http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)
        conn.request("POST", SPEECH, json.dumps({"model": model, "input": text}), {"Content-Type": "application/json"})
        return conn

    with ThreadPoolExecutor(4) as pool:
        held = pool.submit(picture, router, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        for turn in (1, 2):
            first = ask(VOICE, "gone")
            waits(router, VOICE, turn)
            second = ask(VOICE, "gone too")
            time.sleep(0.1)
            for send in (words, picture):  # one that would wait for memory, and one that would wait for its model
                began = time.monotonic()
                assert expect_error(send(router), 429)["code"] == "server_overloaded"
                assert time.monotonic() - began < 0.5
            first.close()
            second.close()
            left(2 * turn)
        # Nobody waits for memory now, so the model at work goes on with its own requests.
        queued = pool.submit(picture, router)
        time.sleep(0.2)
        (router.state / "one").touch()
        expect_ok(held.result())
        expect_ok(queued.result())
        assert not router.starts(VOICE) and len(router.starts("flux")) == 1, "a client that left had its model loaded"
        speech(router)
    print("Clients that left gave up their places")


def memory_limit(router):
    """Requests wait for memory for 1 s here. The image model takes two requests at once."""
    def refused(asked, *models):
        began = time.monotonic()
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
            conn.request("POST", SPEECH, json.dumps({"model": asked, "input": "hello"}), {"Content-Type": "application/json"})
            response = conn.getresponse()
            error = expect_error((response.status, json.loads(response.read())), 503)
        assert error["code"] == "memory_busy" and response.getheader("Retry-After") == "1", (error, response.headers)
        assert all(model in error["message"] for model in models), error
        return time.monotonic() - began

    def answered_at_once(prompt="kite"):
        began = time.monotonic()
        expect_ok(picture(router, prompt))
        assert time.monotonic() - began < 0.5, "a request for the model at work waited"

    with ThreadPoolExecutor(8) as pool:
        # A live session lasts as long as its client wants. The others are told so, and all at the same time.
        with ws_connect(router, f"{ASR}/stream?model=whisper") as (conn, stream):
            ws_frame(stream)
            took = [request.result() for request in [pool.submit(refused, VOICE, "whisper") for _ in range(3)]]
            assert 0.9 < min(took) and max(took) < 2, took
            ws_send(conn, 1, b"still here")
            assert ws_frame(stream) == (1, b"still here"), "the session was cut"
            waiting = pool.submit(picture, router)
            waits(router, "flux")
        expect_ok(waiting.result())  # the session ended in time

        held = pool.submit(picture, router, "until two")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        before = router.log.read_text().count(f"waiting  {VOICE}")
        refusal = pool.submit(refused, VOICE, "flux")
        waits(router, VOICE, before + 1)
        behind = queue_behind_picture(router, pool)
        time.sleep(0.2)
        assert not behind.done(), "a later request for the model at work kept the other one waiting"
        assert refusal.result() < 2
        expect_ok(behind.result(timeout=0.5))
        # This picture has outlasted one that waited. It holds up nobody else for the next one.
        refusal = pool.submit(refused, VOICE, "flux")
        waits(router, VOICE, before + 2)
        for _ in range(5):
            time.sleep(0.1)
            answered_at_once()
        refusal.result()
        # A live session does not hold up the requests beside it either.
        (router.state / "two").touch()
        expect_ok(held.result())
        speech(router)
    print("Nobody waited for memory longer than the limit, and nobody else had to wait for that")


def memory_beside(router):
    """The video model needs all of the 3 GB. The image model is at work and the speech model stays loaded beside it."""
    with ThreadPoolExecutor(8) as pool, within(router, 3, 2):
        first = speech(router)
        held = pool.submit(picture, router, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        waiting = pool.submit(clip, router)
        waits(router, "ltx")
        for _ in range(20):
            began = time.monotonic()
            assert speech(router)["port"] == first["port"], "the speech model was unloaded for one that cannot load yet"
            assert time.monotonic() - began < 0.5, "a loaded model waited for one that cannot load yet"
        # It may also make way for a third model, which fits.
        expect_ok(words(router))
        assert not waiting.done()

        def talk():
            while not waiting.done():
                expect_ok(words(router))

        talking = [pool.submit(talk) for _ in range(3)]
        time.sleep(0.2)
        (router.state / "one").touch()
        expect_ok(held.result())
        expect_ok(waiting.result(timeout=20))
        for request in talking:
            request.result()
    print("A model that needs all memory got it, and the others worked until its turn came")


def memory_kept(router):
    """A runner that refuses one request for its memory goes on with the others. It does not start again, and nobody waits."""
    speech(router)
    with ws_connect(router, f"{SPEECH}/stream?model={VOICE}") as (conn, stream):
        ws_frame(stream)
        error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "memory"}), 500)
        assert error["message"] == "decode failed: out of memory" and error["code"] == "media_generation_failed", error
        begun = time.monotonic()
        speech(router)
        assert time.monotonic() - begun < 3, "a request waited for the live session"
        ws_send(conn, 1, b"still here")
        assert ws_frame(stream) == (1, b"still here")
    speech(router)
    assert len(router.starts(VOICE)) == 1, router.starts(VOICE)


def memory_dropped(router):
    """After a failed command of a Mac's GPU nothing works in that runner any more, so the next request gets a new one."""
    ids = lambda: {model["id"].split(":")[0] for model in expect_ok(router.request("/v1/models/loaded"))["data"]}
    speech(router)
    expect_ok(picture(router))
    expect_ok(words(router))
    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "metal"}), 500)
    assert error["code"] == "runner_out_of_memory" and error["message"] == "GGML graph compute failed on MTL0: out of memory", error
    eventually(lambda: ids() == {"flux", "whisper"}, "a runner that works no more was kept")
    speech(router)
    assert len(router.starts(VOICE)) == 2 and ids() == {VOICE, "whisper"}, ids()  # whisper is not on the GPU
    speech(router)
    assert len(router.starts(VOICE)) == 2, "a runner that works was started again"

    # A live session in it holds nobody up, and ends.
    waited = left = None
    with suppress(AssertionError, OSError), ws_connect(router, f"{SPEECH}/stream?model={VOICE}") as (conn, stream):
        ws_frame(stream)
        expect_error(router.request(SPEECH, {"model": VOICE, "input": "metal"}), 500)
        begun = time.monotonic()
        speech(router)
        waited = time.monotonic() - begun
        left = stream.read()
    assert waited is not None and waited < 4 and left is not None, (waited, left)
    assert len(router.starts(VOICE)) == 3, router.starts(VOICE)

    # The end of a stream and a session of its own can bring it too. Not only memory does.
    (router.state / "release").touch()
    with closing(router.stream("sse-metal")) as conn:
        event = json.loads(conn.getresponse().read().decode().split("data: ")[-1])
    assert event["error"]["code"] == "runner_out_of_memory", event
    speech(router)
    assert len(router.starts(VOICE)) == 4, router.starts(VOICE)
    with suppress(AssertionError, OSError), ws_connect(router, f"{SPEECH}/stream?model={VOICE}") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, b"fail on Metal")
        ws_frame(stream)
    eventually(lambda: VOICE not in ids(), "a runner that works no more was kept after a session")
    speech(router)
    error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "metal hang"}), 500)
    assert error["code"] == "runner_unavailable" and error["message"] == "The model runner stopped.", error


def runner_ends(router):
    """A request whose runner ends says so, with a code for the page, and the next one gets a new runner at once."""
    speech(router)
    (router.state / "release").touch()
    last = lambda: expect_ok(router.request("/v1/requests"))["data"][0]
    def cut(text):
        with closing(router.stream(text)) as conn, suppress(http.client.IncompleteRead):
            conn.getresponse().read()
        return last()
    failed = lambda text: expect_error(router.request(SPEECH, {"model": VOICE, "input": text}), 503)
    # One that was asked to end runs on for a while.
    for ask, code, message in ((lambda: cut("sse-die"), "runner_unavailable", "the model runner stopped during the answer"),
                               (lambda: cut("sse-drain"), "runner_unavailable", "the model runner stopped during the answer"),
                               (lambda: cut("sse-full"), "runner_out_of_memory", "the model runner stopped: out of memory"),
                               (lambda: failed("drain"), "runner_unavailable", "The model runner stopped."),
                               (lambda: failed("die"), "runner_out_of_memory", "The model runner stopped: out of memory.")):
        count, said = len(router.starts(VOICE)), ask()
        assert said["code"] == code and message == said.get("error", said.get("message")), said
        assert ("Unload idle models" in said.get("hint", "")) == (code == "runner_out_of_memory"), said
        speech(router)
        assert len(router.starts(VOICE)) == count + 1, (said, router.starts(VOICE))
    assert "code" not in cut("sse-memory")  # the runner said why, and works on


def busy_runner(router):
    """A runner that runs but does not accept for a second keeps its job; one whose process has ended is noticed at once."""
    if sys.platform != "linux":
        return print("SIGSTOP and a full backlog are tried on Linux only")
    speech(router)
    port, pid = router.starts(VOICE)[0], int((router.state / f"pid-{RUNNERS[VOICE]}").read_text())
    held = []
    os.kill(pid, signal.SIGSTOP)
    resume = threading.Timer(1, os.kill, (pid, signal.SIGCONT))
    try:
        with suppress(socket.timeout):
            while len(held) < 16:  # until the backlog takes no more
                held.append(socket.create_connection(("127.0.0.1", port), timeout=0.2))
        assert len(held) < 16, "the backlog did not fill"
        resume.start()
        begun = time.monotonic()
        speech(router)
        assert time.monotonic() - begun > 0.9, "the runner was not busy"
        assert len(router.starts(VOICE)) == 1, router.starts(VOICE)
    finally:
        resume.cancel()
        os.kill(pid, signal.SIGCONT)
        for conn in held:
            conn.close()

    with closing(router.stream("sse")) as conn, suppress(http.client.IncompleteRead):
        response = conn.getresponse()
        assert response.read1() == b"data: first\n\n"
        begun = time.monotonic()
        os.kill(pid, signal.SIGKILL)
        response.read()
    last = expect_ok(router.request("/v1/requests"))["data"][0]
    assert last["code"] == "runner_unavailable" and time.monotonic() - begun < 1, last
    speech(router)
    assert len(router.starts(VOICE)) == 2, router.starts(VOICE)


def memory_unlisted(router):
    """A model without a memory figure counts as its files, not as next to nothing."""
    expect_ok(picture(router))
    loaded, = expect_ok(router.request("/v1/models/loaded"))["data"]
    files = json.loads(Path(sys.argv[4]).read_text())["sizes"][WEIGHTS["flux"]]
    assert abs(loaded["memory_gb"] - files / 1e9 - 0.5) < 0.01, (loaded, files)
    speech(router)
    loaded = expect_ok(router.request("/v1/models/loaded"))["data"]
    assert [model["id"] for model in loaded] == [f"{VOICE}:q8_0"], loaded  # both do not fit


def memory_shutdown(router):
    with ThreadPoolExecutor(8) as pool:
        held = pool.submit(picture, router, "until never")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        say = lambda router: router.request(SPEECH, {"model": VOICE, "input": "say hello"})
        waiting = [pool.submit(send, router) for send in (say, words, clip, picture, say)]
        for model in (VOICE, "whisper", "ltx"):
            waits(router, model)
        router.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        assert router.process.wait(timeout=4) == 130
        for request in (held, *waiting):
            # The server refuses what waits and closes the connections. Which reaches a client first is open.
            try:
                status, payload = request.result()
            except (OSError, http.client.HTTPException):
                continue
            assert status == 503, ("a request was served while the server stopped", status, payload)
    assert not any(router.healthy(port) for model in RUNNERS for port in router.starts(model)), "a runner is left"
    assert not router.starts(VOICE) and not router.starts("whisper"), "a model was loaded while the server stopped"
    print("The server stopped at once with requests waiting for memory")


def memory_run(router):
    """`multimodal run` sends its work to the server and waits there like the others."""
    router.mirror.flow.set()
    with ThreadPoolExecutor(2) as pool:
        held = pool.submit(picture, router, "until one")
        eventually(lambda: at_work(router, "flux"), "no picture is being made")
        waiting = pool.submit(run_command, router)
        waits(router, "whisper")
        time.sleep(0.2)
        assert not waiting.done()
        (router.state / "one").touch()
        expect_ok(held.result())
        port, log = waiting.result()
    assert [port] == router.starts("whisper") and "did not take it" not in log, log
    print("run waited for the server's memory")


def crash(router):
    err = expect_error(router.request(CLIPS, {"model": "ltx", "prompt": "flowers"}), 503)
    assert "exit 42" in err["message"], err
    assert len(router.starts("ltx")) == 1 and router.healthy(router.port), err
    assert speech(router)["runner"] == RUNNERS[VOICE]
    # What a developer sees of both: newest first, with the reason of a failure and none of the content.
    deadline = time.monotonic() + 6
    while len(both := expect_ok(router.request("/v1/requests"))["data"]) < 2:  # listed once the reply is sent
        assert time.monotonic() < deadline, both
        time.sleep(0.02)
    spoken, failed = both
    assert (spoken["path"], spoken["model"], spoken["status"], spoken["loaded"]) == (SPEECH, f"{VOICE}:q8_0", 200, True), spoken
    assert failed["status"] == 503 and "exit 42" in failed["error"] and 0 <= spoken["time"] - failed["time"] < 60000, failed
    assert "flowers" not in str(failed) and "error" not in spoken and spoken["ms"] > 0, (spoken, failed)
    print("Runner exited 42 during load. Router returned 503 with hint and stayed healthy")


def stuck(router):
    def clip(prompt):
        return expect_ok(router.request(CLIPS, {"model": "ltx", "prompt": prompt}))

    def sent():
        path = router.state / f"request-{RUNNERS['ltx']}"
        return [line.split("\t")[1] for line in path.read_text().splitlines()] if path.exists() else []

    def wait_until(done):
        deadline = time.monotonic() + 5
        while not done():
            assert time.monotonic() < deadline, (sent(), router.starts("ltx"))
            time.sleep(0.02)

    @contextmanager
    def steps():
        router.request("/v1/models/unload", {"model": "ltx"})  # a runner that repeats a clip does not get stuck again
        runs = sent().count("stuck stream")
        with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
            conn.request("POST", "/v1/generate", json.dumps({"model": "ltx", "prompt": "stuck stream", "params": {"stream": True}}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            assert response.read(13) == b"data: first\n\n" and sent().count("stuck stream") == runs + 1
            yield response

    # The runner ends with the code for stuck GPU work: a new one answers the same request, and the queue goes on.
    first = clip("say hello")
    with ThreadPoolExecutor(2) as pool:
        (router.state / "hold-start").touch()
        repeated = pool.submit(clip, "stuck once")
        wait_until(lambda: len(router.starts("ltx")) == 2)
        queued = pool.submit(clip, "queued")
        time.sleep(0.3)
        assert not queued.done() and "queued" not in sent(), sent()
        (router.state / "hold-start").unlink()
        repeated, queued = repeated.result(), queued.result()
    assert repeated["request"]["prompt"] == "stuck once" and repeated["port"] == queued["port"] != first["port"]
    assert sent() == ["say hello", "stuck once", "stuck once", "queued"], sent()
    assert "got stuck" in router.log.read_text(), router.log.read_text()
    # Only once, and only for this code.
    for prompt, runs in (("stuck always", 2), ("stuck otherwise", 1)):
        before = len(router.starts("ltx"))
        expect_error(router.request(CLIPS, {"model": "ltx", "prompt": prompt}), 503)
        assert sent().count(prompt) == runs, (prompt, sent())
        clip("next")
        assert len(router.starts("ltx")) == before + runs, (prompt, router.starts("ltx"))
    # Not for a client that has gone.
    before = len(router.starts("ltx"))
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("POST", CLIPS, json.dumps({"model": "ltx", "prompt": "stuck later"}),
                     {"Content-Type": "application/json"})
        wait_until(lambda: "stuck later" in sent())
    (router.state / "release").touch()
    wait_until(lambda: not router.healthy(router.starts("ltx")[-1]))
    clip("next")
    assert sent().count("stuck later") == 1 and len(router.starts("ltx")) == before + 1, (sent(), router.starts("ltx"))
    # A client that gets the steps as events, like the local page, gets the new runner's events after the first ones.
    with steps() as response:
        assert response.read() == b"data: first\n\ndata: last\n\n"
    clip("next")
    assert len(router.starts("ltx")) == before + 3, router.starts("ltx")
    # One that leaves while the old runner ends gets no new runner.
    warnings = router.log.read_text().count("got stuck")
    with steps():
        time.sleep(0.3)
    clip("next")
    assert router.log.read_text().count("got stuck") == warnings, router.log.read_text()
    assert "stopped during the answer" not in str(router.request("/v1/requests")), "a repeated clip is no failure"
    # If there can be no new runner, the last event says why.
    with steps() as response:
        (router.files / WEIGHTS["ltx"]).unlink()
        event = json.loads(response.read().removeprefix(b"data: "))
    assert event["type"] == "error" and event["error"]["message"] and event["error"]["hint"], event
    listed(router, event["error"]["message"])
    router.pull_fixture("ltx")
    clip("next")
    # `multimodal run` sends its request again, too.
    path, runs = router.catalog / "ltx.json", sent().count("stuck once")
    manifest = json.loads(path.read_text())
    manifest["precisions"]["q8_0"]["files"] = []
    path.write_text(json.dumps(manifest))
    # --threads: a run with the server's own settings would send the clip to the server.
    run = subprocess.run([str(router.cli), "run", "ltx", "stuck once", "-o", str(router.state / "a.mp4"), "--threads", "1"],
                         stderr=subprocess.PIPE, text=True, timeout=20, **router.start)
    assert "got stuck" in run.stderr and sent().count("stuck once") == runs + 2, run.stderr
    # Ctrl-C during a repeat ends the server as usual.
    with steps():
        time.sleep(0.3)
        router.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        assert router.process.wait(timeout=5) == 130
    print("A stuck runner was replaced once, also in a stream, and the queue went on; no repeat for other exits or a closed client")


def recover_load(router):
    first = speech(router)
    second = expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    assert healthy_within(router, first["port"]) and healthy_within(router, second["port"])
    started = time.monotonic()
    third = expect_ok(router.request(CLIPS, {"model": "ltx", "prompt": "flowers"}))
    elapsed = time.monotonic() - started
    attempts = router.starts("ltx")
    assert len(attempts) == 2 and attempts[-1] == third["port"], attempts
    assert not router.healthy(first["port"]) and not router.healthy(second["port"])
    assert healthy_within(router, third["port"]), third
    print(f"Cold load retried once and returned HTTP 200 in {elapsed:.3f} s after both idle runners stopped")


def listed(router, error, status=200):
    # The router lists a request after it has answered it, so the newest entry can still be the request before, with
    # the same error. A WebSocket (101) is listed when its session ends: the session before it can be listed after it.
    deadline = time.monotonic() + 6
    while True:
        entries = expect_ok(router.request("/v1/requests"))["data"]
        if any((entry.get("error"), entry["status"]) == (error, status) for entry in entries[:None if status == 101 else 1]):
            break
        assert time.monotonic() < deadline, entries[0]
        time.sleep(0.02)


def router_cli(router, *args, code=0, port=None):
    command = [str(router.cli), *args, "--port", str(port or router.port)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
    return result.stderr if code else result.stdout


def told_shared(router, model):
    path = router.state / f"device-{RUNNERS[model]}"
    return [json.loads(line)["shared"] for line in path.read_text().splitlines()] if path.exists() else []


def runner_options(router, model):
    [path] = (router.home / "runners").glob(f"*{model}-q8_0-*.json")
    return json.loads(path.read_text())["models"][0].get("options")


def changed_files(router):
    """A server compares the size and time of files that an engine does not check itself, as `run` does."""
    file = router.files / Mirror.asset
    ask = lambda: router.request(IMAGES, {"model": "flux", "prompt": "kite"})

    def told(check):
        expect_ok(ask())
        assert runner_options(router, "flux") == {"verify_sha256": check}, runner_options(router, "flux")
        expect_ok(router.request("/v1/models/unload", {"model": "flux"}))

    def write(data, later):
        before = file.stat().st_mtime_ns
        file.write_bytes(data)
        os.utime(file, ns=(before, before + later * 10**9))

    told(True)  # copied by hand: there is no record of a check, so the engine checks
    pull = subprocess.run([str(router.cli), "pull", "flux"], capture_output=True, text=True, timeout=15, env=router.start["env"])
    assert pull.returncode == 0, pull
    told(False)
    write(b"X" + Mirror.payload[1:], 1)  # damaged: the same size, another time
    error = expect_error(ask(), 503)
    assert "damaged file" in error["message"] and "multimodal pull flux" in error["hint"], error
    assert len(router.starts("flux")) == 2, "a runner was started on a damaged file"
    write(Mirror.payload, 2)  # whole again: checked once more, and recorded
    told(False)
    print("A server checks a changed file again before an engine that does not")


def h3_budget(router, expected):
    speech(router)
    assert runner_options(router, VOICE) is None, "a model without options got some"
    expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "kite"}))
    assert runner_options(router, "flux") == expected, runner_options(router, "flux")
    print("A --max-memory that the user gives is the budget of MiniMax-H3, and the limit of --offload auto")


def load_option(router):
    for body, options in (({"pack_weights": "on"}, {"offload": "auto", "pack_weights": "on"}), ({}, {"offload": "auto"})):
        expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "kite", **body}))
        assert runner_options(router, "flux") == options, runner_options(router, "flux")
        expect_ok(router.request("/v1/models/unload", {"model": "flux"}))
    expect_ok(router.request("/v1/generate", {"model": "flux", "prompt": "kite", "params": {"pack": "off"}}))
    assert runner_options(router, "flux") == {"offload": "auto", "pack_weights": "off"}
    print("A model is loaded as the request wants it that starts its runner")


def live_lanes(router, lanes):
    """The answer to a live session that asks for this `lanes`, when it is refused before the upgrade."""
    return router.send("GET", f"{ASR}/stream?model=whisper&lanes={lanes}", headers={
        "Upgrade": "websocket", "Connection": "Upgrade",
        "Sec-WebSocket-Key": "c2VydmUtdGVzdC1rZXkhIQ==", "Sec-WebSocket-Version": "13"})


def recording(router, lanes=None, *, model=b"whisper", weights=()):
    """A transcription upload with optional load settings."""
    field = lambda name, value: b'--serve-test\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (name, value)
    form = field(b"model", model) + (b"" if lanes is None else field(b"lanes", lanes))
    form += b"".join(field(b"weights", name.encode()) for name in weights)
    form += b'--serve-test\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n\r\nRIFF\r\n--serve-test--\r\n'
    return router.request(ASR, form, "multipart/form-data; boundary=serve-test")


def loaded_as(router, options, how):
    """The options of the transcription runner; then it is unloaded, so that the next request starts one."""
    assert runner_options(router, "whisper*") == options, (how, runner_options(router, "whisper*"))
    eventually(lambda: expect_ok(router.request("/v1/models/unload", {"model": "whisper"}))["unloaded"], "still in use")


def recording_weights(router):
    from runpy import run_path
    whisper_gguf = run_path(str(Path(__file__).parents[1] / "cli_frontend" / "routes.py"))["whisper_gguf"]
    addons = router.home / "addons"
    addons.mkdir(exist_ok=True)
    mine = addons / "mine.gguf"
    for name in (mine.name, "other.gguf", "wrong.bin", ".hidden.gguf"):
        (addons / name).write_bytes(whisper_gguf(ftype=7))
    (addons / "half.gguf").write_bytes(whisper_gguf(ftype=1))
    (addons / "moonshine.gguf").write_bytes(whisper_gguf(architecture=b"moonshine_streaming"))
    (addons / "reordered.gguf").write_bytes(whisper_gguf(architecture=b"moonshine_streaming", file_type=2, architecture_last=True))
    (router.files / WEIGHTS["whisper"]).unlink()
    starts = router.starts("whisper")
    model = b"whisper-turbo:q8_0"
    for name in ("", "missing.gguf", "wrong.bin", ".hidden.gguf", "./mine.gguf", "../addons/mine.gguf", r".\mine.gguf", str(mine)):
        expect_error(recording(router, model=model, weights=[name]), 400)
    assert "f16" in expect_error(recording(router, model=model, weights=["half.gguf"]), 400)["message"]
    for name in ("moonshine.gguf", "reordered.gguf"):
        assert "Whisper Turbo" in expect_error(recording(router, model=model, weights=[name]), 400)["hint"]
    expect_error(recording(router, model=model, weights=[mine.name, mine.name]), 400)
    expect_error(recording(router, model=b"other-asr:q8_0", weights=[mine.name]), 400)
    try:
        (addons / "link.gguf").symlink_to(mine)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:  # Windows without symlink privileges
            raise
    else:
        expect_error(recording(router, model=model, weights=["link.gguf"]), 400)
    assert router.starts("whisper") == starts

    def upload(*weights):
        reply = expect_ok(recording(router, model=model, weights=weights))
        form = reply["contents"]
        assert reply["multipart"] and "fake-asr" in form and "RIFF" in form, reply
        assert 'name="weights"' not in form and ".gguf" not in form, form
        eventually(lambda: not at_work(router, "whisper-turbo"), "transcription runner still busy")
        [loaded] = expect_ok(router.request("/v1/models/loaded"))["data"]
        assert loaded.get("weights") == next(iter(weights), None), loaded
        return reply["port"]

    first = upload(mine.name)
    assert upload(mine.name) == first
    second = upload("other.gguf")
    router.pull_fixture("whisper")
    default = upload()
    assert len({first, second, default}) == 3
    assert router.starts("whisper") == starts + [first, second, default]
    configs = [json.loads(p.read_text(encoding="utf-8"))["models"][0] for p in (router.home / "runners").glob("*.json")]
    packs = {Path(entry["pack"]): entry for entry in configs}
    assert set(packs) == {mine, addons / "other.gguf", router.files / WEIGHTS["whisper"]}, configs
    for path in (mine, addons / "other.gguf"):
        assert not {"revision", "quant", "dtype"} & packs[path].keys(), packs[path]


def recording_load_option(router):
    expect_ok(recording(router, b"3"))
    loaded_as(router, {"lanes": 3}, "upload")
    with ws_connect(router, f"{ASR}/stream?model=whisper&lanes=2") as (conn, stream):
        ws_frame(stream)
    loaded_as(router, {"lanes": 2}, "live stream")
    expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}, "params": {"lanes": 4}}))
    loaded_as(router, {"lanes": 4}, "generate")
    expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    loaded_as(router, None, "no setting")
    # The catalog's range holds on every route.
    for refused in (recording(router, b"9"), live_lanes(router, 9),
                    router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}, "params": {"lanes": 9}})):
        assert "out of range (1-8)" in expect_error(refused, 400)["message"], refused
    print("A transcription model is loaded as the request wants it that starts its runner")
    recording_weights(router)


def serve_set(router):
    expect_ok(recording(router))
    loaded_as(router, {"lanes": 5}, "serve --set")
    expect_ok(recording(router, b"3"))
    loaded_as(router, {"lanes": 3}, "the request wins")
    expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "kite"}))
    assert runner_options(router, "flux") == {"pack_weights": "on"}, runner_options(router, "flux")
    for setting, message in (("voice=lee", "no served model has the load setting 'voice'"),
                             ("lanes=9", "out of range (1-8)"), ("lanes=many", "must be an integer")):
        result = subprocess.run([str(router.cli), "serve", "--port", str(router.port), "--set", setting],
                                capture_output=True, text=True, timeout=20, **router.start)
        assert result.returncode == 1 and message in result.stderr, (setting, result)
    print("`serve --set` gives a model its load settings, and a request's own win")


def share_device_budget(router):
    speech(router)
    assert told_shared(router, VOICE) == [True], "a runner may hold more than --max-memory"
    print("A runner alone on its device hears that --max-memory leaves nothing beyond its estimate")


def share_device(router):
    told = lambda model: told_shared(router, model)
    speech(router)
    assert told(VOICE) == [], "a runner that is alone was told something"
    expect_ok(router.request("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}))
    assert told(VOICE) == [True], "a runner did not hear of the second model before it was loaded"
    assert told("whisper") == [True], "the second model did not hear that it shares the device"
    expect_ok(router.request("/v1/models/unload", {"model": "whisper"}))
    deadline = time.monotonic() + 20
    while told(VOICE) != [True, False] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert told(VOICE) == [True, False], told(VOICE)
    (router.state / f"device-hold-{RUNNERS[VOICE]}").touch()  # it takes a while to give its memory back
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(router.request, "/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}})
        deadline = time.monotonic() + 20
        while told(VOICE) != [True, False, True] and time.monotonic() < deadline:
            time.sleep(0.02)
        second = executor.submit(router.request, IMAGES, {"model": "flux", "prompt": "kite"})
        done, _ = wait([second], timeout=1)
        (router.state / "release").touch()
        assert not done, "a second model loaded while the first runner still held memory"
        expect_ok(first.result())
        expect_ok(second.result())
    print("Runners hear when they share their device and when they are alone on it again")


def ps_stop_zero(router):
    # With --keep-alive 0 the runner is being unloaded as the reply arrives, which must not read as busy.
    for _ in range(5):
        speech(router)
        output = router_cli(router, "stop", VOICE)
        assert output in (f"{VOICE} is not loaded.\n", f"Stopped {VOICE}:q8_0.\n"), output
    print("stop right after a --keep-alive 0 reply did not report a busy model")


def ps_stop_loading(router):
    hold = router.state / "hold-start"
    hold.touch()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(speech, router)
        try:
            deadline = time.monotonic() + 20
            while not router.starts(VOICE) and time.monotonic() < deadline:
                time.sleep(0.02)
            [model] = expect_ok(router.request("/v1/models/loaded"))["data"]
            assert model["state"] == "loading" and model["memory_gb"] > 0 and "expires_in" not in model, model
        finally:
            hold.unlink()
        pending.result(timeout=6)
    print("A model that is still loading is listed")


def port_taken(router):
    """While a runner loads its model, another program opens the port that the server chose for that runner."""
    asked = []

    class Stranger(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(f"{self.command} {self.path}")
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Length", "15")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        do_POST = do_GET

        def log_message(self, *_):
            pass

    class Taken(ThreadingHTTPServer):
        allow_reuse_address = False  # on Windows it would let the runner in too

    hold = router.state / "hold-start"
    hold.touch()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(router.request, SPEECH, {"model": VOICE, "input": "say hello"})
        try:
            deadline = time.monotonic() + 10
            while not router.starts(VOICE) and time.monotonic() < deadline:
                time.sleep(0.01)
            [port] = router.starts(VOICE)
            stranger = Taken(("127.0.0.1", port), Stranger)
            threading.Thread(target=stranger.serve_forever, daemon=True).start()
            time.sleep(0.5)
        finally:
            hold.unlink()
        answer = pending.result(timeout=30)
    stranger.shutdown()
    stranger.server_close()
    assert not asked, f"the program on the runner's port was sent {asked} and answered {answer}"
    assert router.starts(VOICE) == [port, expect_ok(answer)["port"]], (port, answer)
    print("The runner started again on another port, and the program on its first port was sent nothing")

    (router.state / "no-port").touch()
    failed = expect_error(router.request(CLIPS, {"model": "ltx", "prompt": "flowers"}), 503)
    assert "listen on 127.0.0.1:" in failed["message"] and len(router.starts("ltx")) == 3, (failed, router.starts("ltx"))
    print("After three ports the server gives up and says why")


def ready_signs(router):
    """Either of the two signs is enough: a full disk keeps no log, and runners up to 0.1.7 write only the log."""
    speak = lambda: router.request(SPEECH, {"model": VOICE, "input": "say hello"})
    paint = lambda: router.request(CLIPS, {"model": "ltx", "prompt": "flowers"})
    for missing, ask in (("no-ready-line", speak), ("no-ready-sign", paint)):
        (router.state / missing).touch()
        expect_ok(ask())
        (router.state / missing).unlink()
    print("A runner is ready with its log line alone, and without it")


def ps_other_server(router):
    replies = {
        "older multimodal serve": (404, {"error": {"code": "model_not_found", "message": "no model named 'loaded'"}}),
        "unexpected reply": (500, {"error": {"code": 7, "message": None}}),
        "unexpected reply ": (200, {"data": [1]}),
    }
    for expected, (status, payload) in replies.items():
        class Other(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Other)  # another connection must not use up its only answer
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            error = router_cli(router, "ps", code=1, port=server.server_address[1])
        finally:
            server.shutdown()
            thread.join(timeout=20)
            server.server_close()
        needle = "older than this command" if expected.startswith("older") else "unexpected reply"
        assert needle in error and "json.exception" not in error, error
    print("Replies from another or an older server are explained")


@contextmanager
def other_host(reply):
    """The port of a program that answers one `multimodal ps` with these pieces."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(8)

        def answer():
            asked = False
            while not asked:  # another test's late health probe can reach this port first
                conn, _ = listener.accept()
                with conn, suppress(OSError):  # the client left, or another one sent nothing
                    conn.settimeout(1)
                    asked = conn.recv(65536).startswith(b"GET /v1/models/loaded ")
                    if asked:
                        conn.settimeout(None)
                        for piece in reply:
                            conn.sendall(piece)

        thread = threading.Thread(target=answer)
        thread.start()
        try:
            yield listener.getsockname()[1]
        finally:
            thread.join(timeout=20)


def long_replies(router):
    # cpp-httplib read a reply's status line and a host's name with std::regex, which could use up a thread's stack.
    # main() gives the threads 2 MB, as in upload_headers.
    def ps(first_line, code=0):
        with other_host([first_line + b'\r\nContent-Length: 11\r\n\r\n{"data":[]}']) as port:
            return router_cli(router, "ps", code=code, port=port)

    for first_line in (b"HTTP/1.1 200 OK", b"HTTP/1.0 200", b"HTTP/1.1 200 ", b"HTTP/1.1 200 " + b"a" * 8177):
        assert ps(first_line) == "No models loaded.\n", first_line[:40]
    for first_line in (b"HTTP/1.1 200 " + b"a" * 64000, b"HTTP/1.1 200 " + b"a" * 8178, b"HTTP/2.0 200 OK", b"HTTP/1.1 20 OK",
                       b"HTTP/1.1 2000", b"200 OK"):
        assert "no multimodal server answers" in ps(first_line, code=1), first_line[:40]

    # The router's own downloads: neither reply ends it, and the next pull works.
    pull, mirror, whisper = "/v1/models/pull", router.mirror, "whisper:q8_0"
    mirror.flow.set()

    def download():
        (router.files / Mirror.asset).unlink(missing_ok=True)  # a file that is there is not asked for
        asked = len(mirror.ranges)
        assert router.send("POST", pull, {"model": whisper})[0] == 202
        deadline = time.monotonic() + 5
        while len(mirror.ranges) == asked and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(mirror.ranges) > asked, "the download did not ask the host"

    with events(router) as wait:
        for mirror.status, mirror.reason, mirror.location in ((200, "a" * 64000, None), (302, None, f"https://{'a' * 8000}/x")):
            download()
            time.sleep(0.5)
            assert router.process.poll() is None, "a reply ended the router"
            # Without OpenSSL, curl downloads: it takes the first reply and gives up on the second.
            if router.send("POST", pull + "/cancel", {"model": whisper})[0] == 202:
                wait(whisper, "cancelled")
        mirror.status, mirror.reason, mirror.location = 200, None, None
        download()
        wait(whisper, "done")
    print("A long status line or host name in another program's reply is an ordinary failure")


def endless_headers(router):
    # The client side of cpp-httplib had no limit here, and neither side had one for the lines after a chunked body.
    def sent(*start, piece):
        """How much of 32 MB `multimodal ps` takes before it gives up."""
        count = [0]

        def reply():
            yield from start
            for count[0] in range(1, 513):
                yield piece

        with other_host(reply()) as port:
            assert "no multimodal server answers" in router_cli(router, "ps", code=1, port=port)
        return count[0] * len(piece)

    interim, body = b"HTTP/1.1 100 Continue\r\n\r\n", b'Content-Length: 11\r\n\r\n{"data":[]}'
    with other_host([interim * 8 + b"HTTP/1.1 200 OK\r\n" + body]) as port:
        assert router_cli(router, "ps", port=port) == "No models loaded.\n"
    assert sent(piece=interim * 2048) < 24 << 20

    ok, chunked = b"HTTP/1.1 200 OK\r\n", b"Transfer-Encoding: chunked\r\n\r\n"
    lines = b"X-A: 1\r\n" * 8192
    for start, piece in (((b"HTTP/1.1 200 ",), b"a" * 65536), ((ok, b"X-A: "), b"a" * 65536), ((ok,), lines),
                         ((ok, chunked, b"b;"), b"a" * 65536), ((ok, chunked, b'b\r\n{"data":[]}\r\n0\r\n'), lines),
                         ((ok, chunked, b'b\r\n{"data":[]}\r\n0\r\nX-A: '), b"a" * 65536)):
        assert sent(*start, piece=piece) < 24 << 20, (start, piece[:8])  # the sockets hold a few MB of it
    headers = b"".join(b"X-%d: %s\r\n" % (n, b"a" * 1000) for n in range(200))
    body = chunked + b'b;note=1\r\n{"data":[]}\r\n0\r\nX-Last: 1\r\n\r\n'
    with other_host([ok + headers + body]) as port:
        assert router_cli(router, "ps", port=port) == "No models loaded.\n"

    # An upload in chunks to the router itself: a few lines after the body are read, and a long line or many are refused.
    say = json.dumps({"model": VOICE, "input": "hello"}).encode()
    for after, status in ((b"X-Last: 1\r\n", 200), (lines * 16, 400), (b"X-A: " + b"a" * 300000 + b"\r\n", 400)):
        with socket.create_connection(("127.0.0.1", router.port), timeout=20) as conn:
            conn.sendall(b"POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n%s%x\r\n%s\r\n0\r\n%s\r\n"
                         % (SPEECH.encode(), chunked, len(say), say, after))
            response = http.client.HTTPResponse(conn)
            response.begin()
            assert response.status == status, (status, response.status, response.read()[:300])
    # A body that ends just where the size limit does: the router answers once and closes the connection.
    with socket.create_connection(("127.0.0.1", router.port), timeout=20) as conn:
        head = b"POST /v1/models/unload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" + chunked
        size = (256 << 10) + (25 << 20) - len(head) - len(b"1900000\r\n\r\n0\r\n")
        conn.sendall(head + b"%x\r\n" % size + (b'{"model":"%s"' % VOICE.encode()).ljust(size - 1) + b"}\r\n0\r\n")
        answers = b""
        try:
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            while piece := conn.recv(65536):
                answers += piece
        except ConnectionError:
            pass  # closed before it was read
        assert answers.count(b"HTTP/1.1 ") < 2, answers[:300]
    assert router.healthy(router.port)
    print("Header lines without end are refused early, and long but ordinary ones are read")


def ps_stop(router):
    cli = lambda *args, **kwargs: router_cli(router, *args, **kwargs)
    loaded = lambda: expect_ok(router.request("/v1/models/loaded"))["data"]

    key = VOICE + ":q8_0"
    assert loaded() == [] and cli("ps") == "No models loaded.\n"
    first = speech(router)
    [model] = loaded()
    assert model["id"] == key and model["state"] == "idle", model
    assert model["memory_gb"] > 0 and 0 < model["expires_in"] <= 300, model
    # The fake runner holds a few megabytes, far below the estimate.
    assert 0 < model["ram_gb"] < 0.1 and "RAM IN USE" in cli("ps"), model
    assert key in cli("ps") and json.loads(cli("ps", "--json"))["data"][0]["id"] == key

    # A runner that is answering a request is reported and left running.
    with closing(router.stream("pcm")) as conn:
        response = conn.getresponse()
        assert response.status == 200 and response.read(5) == b"first", response.status
        try:
            assert loaded()[0]["state"] == "busy"
            assert "is answering a request" in cli("stop", VOICE, code=1)
        finally:
            (router.state / "release").touch()
        assert response.read() == b"last", "stop interrupted a request"

    # A model is idle as soon as a client has the whole answer, of a known length or in chunks.
    for _ in range(200):
        speech(router)
        assert loaded()[0]["state"] == "idle", "a finished request kept the model busy"
        with closing(router.stream("pcm")) as conn:
            assert conn.getresponse().read() == b"firstlast"
        assert loaded()[0]["state"] == "idle", "a finished stream kept the model busy"
    assert cli("stop", "test-voice:q8_0") == f"Stopped {key}.\n"  # an alias names the same model
    assert loaded() == [] and not router.healthy(first["port"]), "stop left the runner running"
    assert cli("stop", VOICE) == f"{VOICE} is not loaded.\n"
    assert "no model named" in cli("stop", "unknown", code=2)
    expect_error(router.request("/v1/models/unload", {"model": VOICE + ":bogus"}), 400)
    expect_error(router.request("/v1/models/unload", {}), 400)
    second = speech(router)
    assert router.starts(VOICE) == [first["port"], second["port"]], "the next request did not load the model again"

    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        result = subprocess.run([str(router.cli), "ps", "--port", str(unused.getsockname()[1])],
                                capture_output=True, text=True, timeout=20)
    assert result.returncode == 1 and "no multimodal server answers" in result.stderr, result
    print("Loaded models listed, a busy runner kept, idle runners stopped and loaded again")


def image_form(router):
    def form(*parts, path=EDITS):
        body = b"".join(
            b'--serve-test\r\nContent-Disposition: form-data; name="%s"%s\r\n\r\n%s\r\n'
            % (name.encode(), b'; filename="%s"' % filename.encode() if filename else b"", value)
            for name, value, filename in parts)
        return router.request(path, body + b"--serve-test--\r\n", "multipart/form-data; boundary=serve-test")

    encoded = lambda data: base64.b64encode(data).decode()
    fields = [("model", b"flux", None), ("prompt", b"42", None), ("n", b"1", None), ("size", b"auto", None)]
    first, second = ("image[]", b"\x89PNG one", "one.png"), ("image[]", b"\x89PNG two", "two.png")
    steps = expect_ok(form(*fields, first, ("stream", b"true", None)))
    assert steps["request"]["stream"] is True, steps
    one = expect_ok(form(*fields, ("image", first[1], 'one; \\"1\\", a=b.png')))
    assert one["route"] == EDITS and not one["multipart"], one
    assert one["request"] == {"model": "fake-image", "prompt": "42", "n": 1, "image": encoded(first[1])}, one
    two = expect_ok(form(*fields, first, second))
    assert two["request"]["image"] == [encoded(first[1]), encoded(second[1])], two
    assert "mask" in expect_error(form(*fields, first, ("mask", b"x", "mask.png")), 400)["message"]
    assert "UTF-8" in expect_error(form(("model", b"flux", None), ("prompt", b"\xff", None), first), 400)["message"]
    big = ("image", b"\x89PNG" + bytes(14 << 20), "big.png")
    assert len(expect_ok(form(*fields, big))["request"]["image"]) > 18 << 20
    assert expect_error(form(*fields, big, big), 413)["code"] == "request_too_large"
    expect_error(form(*fields, path=IMAGES), 415)
    # The body of a rejected upload is never read. The connection must still end cleanly, or the client loses the answer.
    with socket.create_connection(("127.0.0.1", router.port), timeout=4) as conn:
        conn.sendall(f"POST {IMAGES} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data\r\n"
                     "Content-Length: 65536\r\n\r\n".encode() + bytes(32768))
        time.sleep(0.1)
        conn.sendall(bytes(32768))
        answer = b"".join(iter(lambda: conn.recv(4096), b""))
        assert answer.startswith(b"HTTP/1.1 415") and b"unsupported_media_type" in answer, answer
    generated = expect_ok(router.request(IMAGES, {"model": "flux", "prompt": "kite", "size": "auto"}))
    assert generated["request"] == {"model": "fake-image", "prompt": "kite"}, generated
    print("Image edit uploads reach the runner as JSON")


def upload_pause(router):
    # The limit is 8 s here. Both pauses pass cpp-httplib's own 5 s, which used to end an upload with a bare 400.
    body = (b'--serve-test\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
            b'--serve-test\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            + bytes(65536) + b"\r\n--serve-test--\r\n")
    head = (f"POST {ASR} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary=serve-test\r\n"
            f"Content-Length: {len(body)}\r\n").encode()

    def answer(conn):
        response = http.client.HTTPResponse(conn)
        response.begin()
        return response.status, json.loads(response.read())

    connect = lambda: socket.create_connection(("127.0.0.1", router.port), timeout=10)
    with connect() as slow, connect() as gone, connect() as silent:
        for conn in (slow, gone):
            conn.sendall(head + b"\r\n" + body[:1000])
        silent.sendall(head)  # headers that never end keep the short limit
        time.sleep(6)
        slow.sendall(body[1000:])
        assert expect_ok(answer(slow))["multipart"]
        silent.settimeout(1)
        assert answer(silent)[0] == 400
        error = expect_error(answer(gone), 408)
        assert error["code"] == "upload_timeout" and "8 seconds" in error["message"], error
    print("An upload that paused was answered, and one that stopped was told why")


def upload_headers(router):
    # cpp-httplib before 0.37.0 read these headers with std::regex, which could use up a thread's stack
    # (CVE-2026-29076). main() gives the router's threads 2 MB, what glibc uses when the stack limit is "unlimited".
    def upload(disposition, boundary=b"serve-test"):
        body = (b'--%s\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
                b"--%s\r\nContent-Type: audio/wav\r\n%s\r\n\r\nRIFF sample\r\n--%s--\r\n"
                % (boundary, boundary, disposition, boundary))
        with socket.create_connection(("127.0.0.1", router.port), timeout=20) as conn:
            conn.sendall(b"POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n"
                         b"Content-Type: multipart/form-data; boundary=%s\r\n\r\n" % (ASR.encode(), len(body), boundary))
            time.sleep(0.1)  # the router then reads the whole body at once
            conn.sendall(body)
            response = http.client.HTTPResponse(conn)
            response.begin()
            return response.status, json.loads(response.read())

    def line(size, start=b"Content-Disposition: form-data; name=\"file\"; filename*=UTF-8''"):
        return start + b"a" * (size - len(start))

    for disposition, name in (
        (b'Content-Disposition: form-data; name="file"; filename="one two.wav"', "one two.wav"),
        (b"content-disposition:FORM-DATA;name=file;filename=plain.wav", "plain.wav"),
        (b"Content-Disposition: form-data; name=\"file\"; filename=\"x\"; filename*=utf-8''na%C3%AFve%20one.wav", "na\u00efve one.wav"),
        (line(8192), "a" * 8130),
    ):
        contents = expect_ok(upload(disposition))["contents"]
        assert f'name="file"; filename="{name}"' in contents and "\r\n\r\nRIFF sample\r\n" in contents, contents[:600]
    # A line may have 8192 characters, the first in a read or not, and a boundary 70 (RFC 2046).
    for size in (8193, 16000):
        assert expect_error(upload(line(size)), 400)["code"] == "invalid_request"
        assert expect_error(upload(line(size, b'Content-Disposition: form-data; name="file"; filename=')), 400)
    for charset in (b"ISO-8859-1''a", b"UTF-8''"):
        expect_error(upload(b'Content-Disposition: form-data; name="file"; filename*=' + charset), 400)
    # Inside quotes ';', '=' and ',' belong to the name. A quote reaches the runner, which takes no escapes, as %22.
    part = lambda filename: b'Content-Disposition: form-data; name="file"; filename=' + filename
    for filename, name in (
        (b'"talk; part 2.wav"', "talk; part 2.wav"),
        (b'"a=b, c=d;.wav"', "a=b, c=d;.wav"),
        (b'"say \\"hi\\"; now.wav"', "say %22hi%22; now.wav"),
        (b'"x\\"; name=\\"model" ; size=1', "x%22; name=%22model"),
        (b"a=b.wav", "a=b.wav"),
    ):
        contents = expect_ok(upload(part(filename)))["contents"]
        assert f'name="file"; filename="{name}"\r\n' in contents, contents[:600]
        assert contents.count('form-data; name="model"') == 1, contents[:600]
    for header in (
        part(b'"open; end.wav'), part(b'"open\\"'), part(b'"a"b.wav"'), part(b'a"b.wav'), part(b'"a\rb.wav"'),
        part(b'"a\nb.wav"'), part(b'"a\\\\b.wav"'), part(b"x; filename*=utf-8''a%0D%0AX-Smuggled:%201"),
        b'Content-Disposition: form-data; name="file; filename=other"',
        b'Content-Disposition: form-data; name="fi\\"le"',
    ):
        assert expect_error(upload(header), 400), header
    named = b'--serve-test\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n' \
            b'--serve-test\r\n' + part(b'"talk; \\"2\\".wav"') + b"\r\n\r\nRIFF\r\n--serve-test--\r\n"
    for path in (ASR, "/v1/audio/translations"):
        sent = expect_ok(router.request(path, named, "multipart/form-data; boundary=serve-test"))
        assert 'filename="talk; %22' '2%22.wav"' in sent["contents"], sent
    expect_ok(upload(line(100), b"b" * 70))
    assert expect_error(upload(line(100), b"b" * 71), 400)["code"] == "invalid_request"
    assert router.process.poll() is None and router.healthy(router.port)
    print("Upload headers are read in full, and one that is too long is refused")


def long_paths(router):
    # cpp-httplib matches a path with std::regex, which could use up a thread's stack. main() gives the threads 2 MB, as
    # in upload_headers. No model has so long a name, and no voice: 100 characters are allowed.
    for name in ("a" * 1000, "%C3%A9" * 500, "a" * 1100, "a" * 8000, "%C3%A9" * 1300):
        for method, path in (("GET", f"/v1/models/{name}"), ("DELETE", f"/v1/models/{name}"),
                             ("GET", f"/v1/audio/voices/{name}/audio"), ("DELETE", f"/v1/audio/voices/{name}"),
                             ("GET", f"/v1/audio/voices/{name}")):
            expect_error(router.send(method, path), 404)
    assert expect_ok(router.request("/v1/models/test-voice"))["id"] == VOICE
    assert expect_ok(router.request("/v1/models?note=" + "a" * 8000))["data"], "only the path is limited"
    print("A path with a very long name is an unknown one")


def deep_json(router):
    # The JSON library copies and writes a value with one call a level. 64 levels are read, as in the engines.
    def deep(levels, **fields):
        """These fields and "x", which holds arrays, as JSON of so many levels."""
        return json.dumps(fields)[:-1].encode() + b', "x": ' + b"[" * (levels - 1) + b"]" * (levels - 1) + b"}"

    brackets = r'a "quote\\" and ' + "[{" * 100  # in text they are no levels
    assert expect_ok(router.request(SPEECH, deep(64, model=VOICE, input=brackets)))["request"]["input"] == brackets
    # Broken JSON says so, even with the header sent; the hint is about the body, not the header.
    broken = expect_error(router.request(SPEECH, b'{"model":'), 400)
    assert broken["message"] == "the body is not valid JSON" and "Content-Type" not in broken["hint"], broken
    too_deep = expect_error(router.request(SPEECH, deep(65, model=VOICE, input="hi")), 400)
    assert too_deep["message"] == "the JSON body is nested too deeply" and too_deep["hint"] == "send at most 64 nested levels", too_deep
    for levels in (65, 200000):
        for path, fields in ((SPEECH, {"model": VOICE, "input": "hello"}), (IMAGES, {"model": "flux", "prompt": "kite"}),
                             ("/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}}),
                             ("/v1/models/unload", {"model": VOICE})):
            assert "JSON" in expect_error(router.request(path, deep(levels, **fields)), 400)["message"], (path, levels)
    # A form field that is no JSON is text, and the model refuses it.
    field = lambda name, value: b'--b\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (name, value)
    for levels, kind in ((64, list), (65, str)):
        form = field(b"model", b"flux") + field(b"prompt", b"kite") + field(b"boxes", b"[" * levels + b"]" * levels)
        sent = expect_ok(router.request(EDITS, form + b"--b--\r\n", "multipart/form-data; boundary=b"))["request"]["boxes"]
        assert isinstance(sent, kind), (levels, sent)
    for levels, kind in ((64, "speech.create"), (65, "error")):
        with ws_connect(router, f"{SPEECH}/stream") as (conn, stream):
            ws_frame(stream)
            ws_send(conn, 1, deep(levels, type="speech.create", input="hi", model=VOICE))
            assert ws_reply(stream)["type"] == kind, levels
    # A load setting in a form or a query is text that is read the same way.
    for levels in (65, 200000):
        assert "must be an integer" in expect_error(recording(router, b"[" * levels + b"]" * levels), 400)["message"], levels
    assert "must be an integer" in expect_error(live_lanes(router, "%5B" * 65 + "%5D" * 65), 400)["message"]
    print("JSON of more than 64 levels is refused like invalid JSON")


def client_gone(router):
    speech(router)
    conn = http.client.HTTPConnection("127.0.0.1", router.port, timeout=0.5)
    with closing(conn):
        conn.request("POST", SPEECH, json.dumps({"model": VOICE, "input": "slow"}),
                     {"Content-Type": "application/json"})
        try:
            conn.getresponse()
        except socket.timeout:
            pass
        else:
            raise AssertionError("the runner answered before the client left")
    try:
        deadline = time.monotonic() + 20
        while "status=499" not in router.log.read_text() and time.monotonic() < deadline:
            time.sleep(0.02)
        log = router.log.read_text()
    finally:
        (router.state / "release").touch()
    assert "status=499" in log and "status=503" not in log, log
    speech(router)
    print("A client that left before the reply was logged as 499, not as a runner failure")


def leave_while_loading(router, model, path, body):
    """Sends a request, and closes its connection while the model loads."""
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("POST", path, json.dumps({"model": model, **body}), {"Content-Type": "application/json"})
        eventually(lambda: router.starts(model), f"{model} was not started")


def client_gone_loading(router):
    """Clients that leave while their model loads: it stays loaded for the next request, and does no work for them."""
    hold = router.state / "hold-start"
    asked = ((VOICE, SPEECH, {"input": "unwanted"}, speech), ("flux", IMAGES, {"prompt": "unwanted", "stream": True}, picture))
    for count, (model, path, body, send) in enumerate(asked, 1):
        hold.touch()
        leave_while_loading(router, model, path, body)
        hold.unlink()
        eventually(lambda: router.log.read_text().count("status=499") == count, "the request goes on without its client")
        send(router)
        assert len(router.starts(model)) == 1, f"{model} was loaded again"
        sent = (router.state / f"request-{RUNNERS[model]}").read_text()
        assert "unwanted" not in sent, f"the runner still got the request: {sent}"
    # The next request may have to wait in the runner until a step that cannot be interrupted is over.
    entry = json.loads(next((router.home / "runners").glob("*flux*.json")).read_text())["models"][0]
    assert entry["queue_timeout_ms"] == 600_000, entry
    print("Models that were loading for clients that left stayed loaded, and got only the next requests")


def memory_gone_loading(router):
    """A load that nobody waits for any more ends when another model needs the memory."""
    hold = router.state / "hold-start"
    hold.touch()
    with ThreadPoolExecutor(1) as pool:
        leave_while_loading(router, VOICE, SPEECH, {"input": "unwanted"})
        wanted = pool.submit(picture, router)
        eventually(lambda: router.starts("flux"), "a picture waits for a model that nobody wants")
        hold.unlink()
        expect_ok(wanted.result())
    speech(router)
    assert len(router.starts(VOICE)) == 2, router.starts(VOICE)
    print("An unwanted load made room for another model")


def ws_frame(stream):
    head = stream.read(2)
    assert len(head) == 2, f"short WebSocket frame header {head!r}"
    assert head[0] & 0x80 and not head[1] & 0x80, f"unexpected test frame header {head!r}"
    size = head[1]
    if size >= 126:
        count = 2 if size == 126 else 8
        encoded = stream.read(count)
        assert len(encoded) == count, f"short WebSocket frame length {encoded!r}"
        size = int.from_bytes(encoded, "big")
        assert (126 if count == 2 else 65536) <= size < 2**63, f"invalid WebSocket frame length {size}"
    payload = stream.read(size)
    assert len(payload) == size, f"short WebSocket payload ({len(payload)} of {size} bytes)"
    return head[0] & 0x0F, payload


def ws_reply(stream):
    """The next message of a session, past the note that its model is busy: the session before it may not have left yet."""
    while True:
        opcode, payload = ws_frame(stream)
        assert opcode == 1, (opcode, payload)
        if (message := json.loads(payload)).get("type") != "session.waiting":
            return message


def ws_send(conn, opcode, payload):
    mask, size = b"test", len(payload)
    masked = bytes(byte ^ mask[i % len(mask)] for i, byte in enumerate(payload))
    head = bytes([0x80 | opcode, 0x80 | size]) if size < 126 else struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, size)
    conn.sendall(head + mask + masked)


@contextmanager
def ws_connect(router, target):
    key = base64.b64encode(b"serve-test-key!!").decode()
    accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
    with socket.create_connection(("127.0.0.1", router.port), timeout=4) as conn:
        conn.sendall((
            f"GET {target} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{router.port}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode())
        with conn.makefile("rb") as stream:
            status = stream.readline()
            assert status.startswith(b"HTTP/1.1 101 "), status
            headers = {}
            for line in iter(stream.readline, b"\r\n"):
                assert line, "WebSocket upgrade response ended before headers"
                name, value = line.split(b":", maxsplit=1)
                headers[name.lower()] = value.strip()
            assert headers.get(b"sec-websocket-accept") == accept, headers
            yield conn, stream
            ws_send(conn, 8, struct.pack("!H", 1000))
            assert ws_frame(stream)[0] == 8


def websocket_deferred(router):
    for marker, encoding, size in ((126, "!H", 126), (127, "!Q", 65536)):
        payload = b"x" * size
        assert ws_frame(io.BytesIO(bytes([0x81, marker]) + struct.pack(encoding, size) + payload)) == (1, payload)
    for target, model, message in (
        (f"{SPEECH}/stream", VOICE, {"type": "speech.create", "input": "test", "model": "test-voice"}),
        (f"{ASR}/stream", "whisper", {"type": "session.config", "session": {"model": "whisper"}}),
    ):
        with ws_connect(router, target) as (conn, stream):
            opcode, payload = ws_frame(stream)
            assert opcode == 1 and json.loads(payload)["type"] == "session.created", (opcode, payload)
            assert not router.starts(model), "WebSocket handshake started an unselected runner"
            ws_send(conn, 1, json.dumps(message).encode())
            message.get("session", message)["model"] = RUNNERS[model]
            echoed = ws_reply(stream)
            assert echoed == message, echoed
    with ws_connect(router, f"{ASR}/stream") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "session.config", "session": {"model": "nope"}}).encode())
        refused = json.loads(ws_frame(stream)[1])["error"]
        assert refused["code"] == "model_not_found", refused
    listed(router, refused["message"], 101)
    # A model that must be told the language gets the one of its catalog entry, as with a recording, unless one is named.
    for named, language in (({}, "hi"), ({"language": "bn"}, "bn")):
        with ws_connect(router, f"{ASR}/stream") as (conn, stream):
            ws_frame(stream)
            ws_send(conn, 1, json.dumps({"type": "session.config", "session": {"model": "indic-conformer-nemo-hi", **named}}).encode())
            session = ws_reply(stream)["session"]
            assert session == {"model": RUNNERS["whisper"], "language": language}, session
    # An OpenAI Realtime client names the model deep in its session settings, and its message goes on unchanged.
    update = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "transcription": {"model": "whisper"}}}}}
    for target, message in (("/v1/realtime?intent=transcription", update),
                            ("/v1/realtime?model=whisper", {"type": "input_audio_buffer.commit"})):
        with ws_connect(router, target) as (conn, stream):
            created = json.loads(ws_frame(stream)[1])
            assert (created["type"], created["session"]["type"]) == ("session.created", "transcription"), created
            ws_send(conn, 1, json.dumps(message).encode())
            assert ws_reply(stream) == message
    with ws_connect(router, "/v1/realtime") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "session.update", "session": {"type": "transcription"}}).encode())
        refused = json.loads(ws_frame(stream)[1])["error"]
        assert (refused["code"], refused["type"]) == ("invalid_websocket_model", "invalid_request_error"), refused
    print("WebSocket requests selected models from a speech request, a nested ASR session and a Realtime session")


@contextmanager
def talk(router, past_waiting=True, **session):
    """A live transcription. say() has the runner of a model answer with events, and hear() is what reaches the client,
    past the notice that the model is busy unless past_waiting is False."""
    with ws_connect(router, f"{ASR}/stream") as (conn, stream):
        ws_frame(stream)
        chosen = {"model": "nemotron-3.5-asr-streaming", "diarizer": "nemotron-3-diarization", "device": "cuda:0", **session}
        ws_send(conn, 1, json.dumps({"type": "session.config",
                                     "session": {key: value for key, value in chosen.items() if value is not None}}).encode())

        def say(model, *events):
            ws_send(conn, 1, json.dumps({"to": model, "say": events}).encode())

        def hear(opcode=1):
            while (frame := ws_frame(stream))[0] == 1 and past_waiting and json.loads(frame[1]).get("type") == "session.waiting":
                pass  # the session before this one may not have left the model yet
            return frame[0] == opcode and (json.loads(frame[1]) if opcode == 1 else frame[1])

        yield conn, say, hear


def live_speakers(router):
    """During a talk on a graphics card, a finished segment comes with the names of its speakers."""
    words, turns = RUNNERS["whisper"], "fake-speakers-nemotron-3-diarization"
    kind = "transcript.text."
    turn = lambda start, end, who, more="": {"type": kind + "segment" + more, "start": start, "end": end, "text": who, "speaker": who}
    known = lambda seconds: {"type": kind + "progress", "audio_end_ms": seconds * 1000}
    segment = lambda id, start, *said: {"type": kind + "segment", "id": str(id), "start": start, "end": start + len(said),
        "text": " " + " ".join(said), "words": [{"word": word, "start": start + i, "end": start + i + .9} for i, word in enumerate(said)]}
    named = lambda events: [(event["id"], event["start"], event["text"].strip(), event.get("speaker")) for event in events]
    with talk(router) as (conn, say, hear):
        assert hear()["session"] == {"model": words, "timestamp_granularities": ["word"]}
        for _ in range(4):  # a second each
            ws_send(conn, 2, bytes(64000))
        # The words come at once. A segment waits until every turn up to its end is known, and is cut where the speaker changes.
        say(turns, turn(0, .95, "speaker_0"), turn(1, 3, "speaker_1", ".partial"), known(3))
        say(words, segment(0, 0, "Ready?", "Yes.", "Sure."), segment(1, 3, "Fine."), {"type": kind + "delta", "delta": " So"})
        first = [hear() for _ in range(3)]
        assert {"type": kind + "delta", "delta": " So"} in first, first
        first = [event for event in first if "id" in event]
        assert named(first) == [("0", 0, "Ready?", "speaker_0"), ("1", 1, "Yes. Sure.", "speaker_1")], first
        assert all("words" not in event for event in first), first
        # What the diarization model heard is the sound that the client sent.
        say(turns, turn(3.2, "heard", "speaker_2", ".partial"), known(4))
        assert named([hear()]) == [("2", 3, "Fine.", "speaker_2")]
        # A ping gets one pong, and nothing waits for it.
        ws_send(conn, 9, b"still there?")
        assert hear(10) == b"still there?"
        conn.settimeout(2)
        say(words, {"type": kind + "delta", "delta": " Bye"})
        assert (more := hear()) == {"type": kind + "delta", "delta": " Bye"}, more
        # At the end the last event waits for the last turns, and has every segment.
        say(words, segment(2, 4, "Bye."), {"type": kind + "done", "text": "Ready? Yes. Sure. Fine. Bye.", "words": [], "segments": []}, "close")
        say(turns, turn(3.2, 5, "speaker_2"), {"type": kind + "done", "text": ""}, "close")
        assert named([hear()]) == [("3", 4, "Bye.", "speaker_2")]
        done = hear()
        assert (done["type"], [part["speaker"] for part in done["segments"]], "words" in done) == \
            (kind + "done", ["speaker_0", "speaker_1", "speaker_2", "speaker_2"], False), done
    # A diarization model that stops takes no words with it.
    with talk(router, timestamp_granularities=["word"]) as (conn, say, hear):
        hear()
        say(turns, turn(0, 1, "speaker_0", ".partial"), known(1))
        say(words, segment(0, 0, "Ready?"), segment(1, 1, "Yes."))
        first = hear()
        assert named([first]) == [("0", 0, "Ready?", "speaker_0")]
        assert first["words"] == [{"word": "Ready?", "start": 0, "end": .9, "speaker": "speaker_0"}], first
        say(turns, "close")
        assert (lost := hear())["type"] == "speakers.unavailable", lost
        assert named([hear()]) == [("1", 1, "Yes.", None)]
        # Nobody knows who speaks from here on.
        all_words = [*segment(0, 0, "Ready?")["words"], *segment(1, 1, "Yes.")["words"], *segment(2, 1800, "Fine.")["words"]]
        say(words, segment(2, 1800, "Fine."), {"type": kind + "done", "text": "Ready? Yes. Fine.",
                                             "words": all_words, "segments": []}, "close")
        assert named([hear()]) == [("2", 1800, "Fine.", None)]
        done = hear()
        assert [word.get("speaker") for word in done["words"]] == ["speaker_0", None, None], done
        assert [part.get("speaker") for part in done["segments"]] == ["speaker_0", None, None], done
    # A session that is cancelled does not say that a model stopped.
    with talk(router) as (conn, say, hear):
        hear()
        say(turns, {"type": "transcript.cancelled"}, "close")
        time.sleep(.3)
        say(words, {"type": "transcript.cancelled"}, "close")
        assert (last := hear()) == {"type": "transcript.cancelled"}, last
    # Where there are no names during a talk, one event says why, and the words come as before.
    for session, why in (({"device": "cpu"}, "need an NVIDIA or AMD graphics card"),
                         ({"model": "parakeet"}, "parakeet does not say who is speaking during a talk")):
        with talk(router, **session) as (conn, say, hear):
            lost = hear()
            assert lost["type"] == "speakers.unavailable" and why in lost["error"]["message"], lost
            assert hear()["session"] == {"model": words}
    for diarizer, code in (("whisper", "invalid_request"), ("nope", "model_not_found")):
        with talk(router, diarizer=diarizer) as (conn, say, hear):
            assert (refused := hear())["type"] == "error" and refused["error"]["code"] == code, refused
    print("Speakers named during a talk")


def live_turns(router, places):
    """Talks take turns with the model where the catalog says so. A session that has to wait hears that at once."""
    held = []

    def begin(connected):
        held.append(ExitStack())
        return held[-1].enter_context(connected)

    def spoken():
        return begin(talk(router, past_waiting=False, model="whisper", diarizer=None, device=None))[2]

    pings = []

    def realtime():
        conn, stream = begin(ws_connect(router, "/v1/realtime"))
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "transcription": {"model": "whisper"}}}}}).encode())
        pings.append((conn, stream))
        return lambda: json.loads(ws_frame(stream)[1])

    with ThreadPoolExecutor(1) as executor:
        for _ in range(places):
            assert "session" in spoken()()
        recording = executor.submit(router.request, "/v1/generate", {"model": "whisper", "inputs": {"audio": "UklGRg=="}})
        if places > 1:
            expect_ok(recording.result(timeout=10))  # it does not wait for the end of a talk
        else:  # a talk that got in line before it would be served first, and the last one holds the model
            deadline = time.monotonic() + 10
            while "test: model request queued" not in router.log.read_text(encoding="utf-8", errors="replace"):
                assert time.monotonic() < deadline, "the recording did not get in line"
                time.sleep(.01)
        for late in (spoken, realtime):
            started = time.monotonic()
            hear = late()
            waits = hear()
            assert waits["type"] == "session.waiting" and time.monotonic() - started < 2, waits
            assert ("event_id" in waits) == (late is realtime), waits
            if late is realtime:  # a client with a keepalive would give up on a session that answers no ping
                conn, stream = pings[-1]
                for word in (b"alive", b"still"):
                    ws_send(conn, 9, word)
                    assert (pong := ws_frame(stream)) == (10, word), pong
            held.pop(0).close()
            assert "session" in (goes_on := hear()), goes_on
        expect_ok(recording.result(timeout=10))
        for one in held:
            one.close()
    config = json.loads(next((router.home / "runners").glob("*whisper*.json")).read_text())["models"][0]
    assert "live_max_inflight" not in config and config.get("max_inflight", 16) > places, config
    # Only where talks share the model does an upload go to it in parts a talk can wait for.
    assert config.get("upload_part_s") == (300 if places > 1 else None), config
    print(f"{places} talks at once, and the next one heard that it waits")


def live_speakers_memory(router):
    """Without room for the diarization model beside the speech model, the talk begins at once, without names."""
    started = time.monotonic()
    with talk(router) as (conn, say, hear):
        lost = hear()
        assert lost["type"] == "speakers.unavailable" and lost["error"]["code"] == "memory_busy", lost
        assert "nemotron-3-diarization" in lost["error"]["message"] and time.monotonic() - started < 3, lost
        assert "session" in hear()
        # Another model waits for that memory, and its session hears so.
        late = ExitStack()
        _, _, heard = late.enter_context(talk(router, past_waiting=False, model="parakeet", diarizer=None))
        assert (waits := heard())["type"] == "session.waiting", waits
    assert "session" in (goes_on := heard()), goes_on
    late.close()


def websocket(router):
    with ws_connect(router, f"{SPEECH}/stream?model=test-voice") as (conn, stream):
        opcode, payload = ws_frame(stream)
        created = json.loads(payload)
        assert opcode == 1 and created["type"] == "session.created", (opcode, created)
        assert created["runner"] == RUNNERS[VOICE], created
        assert parse_qs(urlsplit(created["target"]).query)["model"] == [RUNNERS[VOICE]], created
        for opcode, payload in ((1, b"hello"), (2, b"\x00\x01\x02")):
            ws_send(conn, opcode, payload)
            assert ws_frame(stream) == (opcode, payload), (opcode, payload)
    print("WebSocket upgrade, model selection by query, and text/binary relay passed")


@contextmanager
def events(router):
    """GET /v1/events as a function that waits for a download to reach a state."""
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("GET", "/v1/events")
        response = conn.getresponse()
        assert response.status == 200 and response.headers["Content-Type"] == "text/event-stream", response.headers

        def wait(model, state, **fields):
            wanted = {"type": "pull", "model": model, "state": state, **fields}
            while True:
                line = response.readline()
                assert line, f"the event stream ended before {wanted}"
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    if wanted.items() <= event.items():
                        return event

        yield wait


def downloads(router):
    pull, cancel, mirror = "/v1/models/pull", "/v1/models/pull/cancel", router.mirror
    voice, whisper = f"{VOICE}:q8_0", "whisper:q8_0"
    weights = router.files / Mirror.asset
    partial = weights.with_name(weights.name + ".part")
    pulled = lambda: {model["id"] for model in expect_ok(router.request("/v1/models"))["data"] if model["pulled"]}
    size = len(Mirror.payload)
    # The models that say a part of them is on this computer. Both of this test's models are made of the same file.
    partly = lambda: {model["id"]: p["partial_bytes"] for model in expect_ok(router.request("/v1/models"))["data"]
                      for p in model["precisions"] if "partial_bytes" in p}

    # Refused before anything starts: other pages, and anything that is not a catalog name.
    port = {"Origin": "http://127.0.0.1:3000"}
    for headers in (port, {"Origin": "http://localhost:%d" % router.port}, {"Sec-Fetch-Site": "same-site"},
                    {"Sec-Fetch-Site": "cross-site"}):
        for method, path, body in (("POST", pull, {"model": voice}), ("POST", cancel, {"model": voice}),
                                   ("DELETE", f"/v1/models/{voice}", None), ("GET", "/v1/events", None)):
            error = expect_error(router.send(method, path, body, headers), 403)
            assert error["code"] == "forbidden_origin_or_host", (headers, path, error)
    for name in ("unknown", "https://example.invalid/model.gguf", "../../layout-version.txt", f"{voice}/../x"):
        assert router.send("POST", pull, {"model": name})[0] in (400, 404), name
    expect_error(router.send("DELETE", "/v1/models/..%2F..%2Flayout-version.txt"), 404)
    expect_error(router.send("POST", pull, {"model": f"{VOICE}:q1"}), 400)
    assert not mirror.ranges, "a refused pull reached the network"

    with events(router) as wait:
        # This server's own page may start a download. A second request joins it, and another model waits its turn.
        own = {"Origin": f"http://127.0.0.1:{router.port}", "Sec-Fetch-Site": "same-origin"}
        status, started = router.send("POST", pull, {"model": VOICE}, own)
        assert status == 202 and started == {"type": "pull", "model": voice, "attempt": 1, "state": "queued", "done": 0, "total": size}, started
        wait(voice, "downloading", done=19, total=size)
        assert router.send("POST", pull, {"model": voice})[1]["state"] == "downloading"
        assert router.send("POST", pull, {"model": whisper})[1]["state"] == "queued"
        assert expect_error(router.send("DELETE", f"/v1/models/{voice}"), 409)["code"] == "model_downloading"
        # A page opened now sees both at once.
        with events(router) as late:
            late(voice, "downloading", done=19)
            late(whisper, "queued")
        status, stopped = router.send("POST", cancel, {"model": whisper})
        assert status == 202 and stopped["state"] == "cancelled", stopped

        # Cancelling a transfer that receives nothing does not wait for the network timeout, and keeps the part.
        start = time.monotonic()
        assert router.send("POST", cancel, {"model": voice})[1]["state"] == "cancelling"
        wait(voice, "cancelled")
        assert time.monotonic() - start < 3 and partial.read_bytes() == Mirror.payload[:19]
        assert len(mirror.ranges) == 1, mirror.ranges
        assert partly() == {VOICE: 19}, "what one model's stopped download left was not its own"
        assert expect_error(router.send("POST", cancel, {"model": voice}), 404)["code"] == "download_not_found"

        resumed = [router.send("POST", pull, {"model": voice})[1] for _ in range(2)]
        assert resumed[0]["done"] == 19 and [job["attempt"] for job in resumed] == [2, 2], resumed
        assert partly() == {VOICE: 19}, "a running download says what it has"
        mirror.flow.set()
        wait(voice, "done", done=size, total=size)
        assert mirror.ranges == [None, "bytes=19-"] and weights.read_bytes() == Mirror.payload
        assert VOICE in pulled() and partly() == {}

        # Files that were verified count at once: they are not read again, so a change that keeps size and time goes unseen.
        stamp = weights.stat()
        weights.write_bytes(Mirror.payload[::-1])
        os.utime(weights, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        router.send("POST", pull, {"model": voice})
        wait(voice, "done", attempt=3, done=size, total=size)
        assert len(mirror.ranges) == 2, mirror.ranges

        # A file that was cut off since then is not given to an engine, also after a download that failed.
        # Another download makes it whole.
        os.truncate(weights, size // 2)
        for status, state, attempt in ((404, "failed", 4), (200, "done", 5)):
            error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "hello"}), 503)
            assert error["message"] == f"{voice} is incomplete" and f"run multimodal pull {voice}" in error["hint"], error
            assert VOICE not in pulled()
            mirror.status = status
            router.send("POST", pull, {"model": voice})
            wait(voice, state, attempt=attempt)
        assert weights.read_bytes() == Mirror.payload and VOICE in pulled()

        # A loaded model is not deleted. Unloaded, it is, and the next request says it is not pulled.
        speech(router)
        assert expect_error(router.send("DELETE", f"/v1/models/{voice}"), 409)["code"] == "model_loaded"
        expect_ok(router.request("/v1/models/unload", {"model": voice}))
        # A name from an older release stands for this precision, and the record kept under it goes too.
        record = weights.parent / ".refs" / f"{VOICE}-old--q8_0.json"
        record.write_text(json.dumps([Mirror.asset]), encoding="utf-8")
        deleted = expect_ok(router.send("DELETE", f"/v1/models/{VOICE}-old", headers=own))
        assert deleted == {"id": voice, "object": "model", "deleted": True, "removed_files": 1}, deleted
        assert not weights.exists() and not record.exists() and VOICE not in pulled()
        assert expect_error(router.request(SPEECH, {"model": VOICE, "input": "hello"}), 503)["code"] == "model_not_pulled"

        mirror.status = 404
        router.send("POST", pull, {"model": whisper})
        failed = wait(whisper, "failed")
        assert "HTTP 404" in failed["error"]["message"]
        # The same failure again is still reported.
        router.send("POST", pull, {"model": whisper})
        wait(whisper, "failed", attempt=failed["attempt"] + 1)
        assert router.log.read_text().count(f"pull  model={voice}  state=done") == 3

        # A stopped download is deleted under its own model, and its record goes with it.
        mirror.status = 200
        mirror.flow.clear()
        router.send("POST", pull, {"model": voice})
        wait(voice, "downloading", done=19)
        router.send("POST", cancel, {"model": voice})
        wait(voice, "cancelled")
        assert partly() == {VOICE: 19}
        expect_ok(router.send("DELETE", f"/v1/models/{voice}", headers=own))
        assert partly() == {} and not partial.exists() and not list((weights.parent / ".refs").glob("*.unfinished"))

        # Stopping the server ends a stalled download and the open event streams.
        router.send("POST", pull, {"model": voice})
        wait(voice, "downloading", done=19)
        router.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        assert router.process.wait(timeout=4) == 130


def refused_size(router, path, size):
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.putrequest("POST", path)
        conn.putheader("Content-Length", str(size))
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 413, response.status
        return json.loads(response.read())["error"]["message"]


def downloads_network(router):
    assert "25 MiB" in refused_size(router, ASR, 30_000_000)
    # Nor does one of the others choose the threads that every model runs with.
    for refused in (router.request(SPEECH, {"model": VOICE, "input": "hi", "threads": 1}), router.request(f"/v1/models/{VOICE}/threads")):
        assert expect_error(refused, 403)["code"] == "management_disabled", refused
    for method, path, body in (("POST", "/v1/models/pull", {"model": VOICE}), ("GET", "/v1/events", None),
                               ("GET", "/v1/system", None), ("GET", "/v1/requests", None),
                               ("POST", "/v1/models/pull/cancel", {"model": VOICE}), ("DELETE", f"/v1/models/{VOICE}", None),
                               ("DELETE", "/v1/audio/voices/anna", None), ("GET", "/v1/audio/voices/anna", None),
                               ("GET", "/v1/audio/voices/anna/audio", None)):
        assert expect_error(router.send(method, path, body), 403)["code"] == "management_disabled", path
    form = router.request("/v1/audio/voices", b'--v\r\nContent-Disposition: form-data; name="name"\r\n\r\nanna\r\n--v--\r\n',
                          "multipart/form-data; boundary=v")
    assert expect_error(form, 403)["code"] == "management_disabled", form
    (router.home / "voices").mkdir()
    (router.home / "voices" / "anna.wav").write_bytes(b"RIFF")
    assert {"id": "anna", "name": "anna", "saved": True} not in expect_ok(router.request("/v1/audio/voices"))["voices"]
    assert "reference_audio_b64" not in expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", "voice": "anna"}))["request"]
    assert (router.files / WEIGHTS[VOICE]).exists()
    assert get(router, "/")[0] == 404 and "open " not in router.log.read_text()


def saved_voices(router):
    def save(name, audio, **fields):
        body = b"".join(b'--v\r\nContent-Disposition: form-data; name="%s"%s\r\n\r\n%s\r\n' % (field.encode(), extra, value)
                        for field, extra, value in [("name", b"", name.encode())] +
                        [(field, b"", value.encode()) for field, value in fields.items()] +
                        [("audio_sample", b'; filename="a.wav"', audio)])
        return router.request("/v1/audio/voices", body + b"--v--\r\n", "multipart/form-data; boundary=v")

    def wav(seconds, more=b""):
        data = bytes(range(250)) * (seconds * 128)
        head = struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", 36 + len(data), b"WAVEfmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(data))
        return head[:36] + more + head[36:] + data

    folder, sound = router.home / "voices", wav(2)
    voice = expect_ok(save("Anna María", sound, text="What Anna says.\n"))
    assert voice["id"] == voice["name"] == "Anna María" and voice["object"] == "audio.voice", voice
    assert sorted(file.name for file in folder.iterdir()) == ["Anna María.txt", "Anna María.wav"]
    listed = {"id": "Anna María", "name": "Anna María", "saved": True}
    for path in ("/v1/audio/voices", f"/v1/audio/voices?model={VOICE}"):
        assert expect_ok(router.request(path))["voices"][-1] == listed, path
    assert expect_ok(router.request("/v1/audio/voices?model=whisper")) == {"voices": []}
    status, headers, body = get(router, "/v1/audio/voices/Anna%20Mar%C3%ADa/audio")
    assert (status, headers["Content-Type"], body) == (200, "audio/wav", sound)
    one = expect_ok(router.request("/v1/audio/voices/Anna%20Mar%C3%ADa"))
    assert one == {"id": "Anna María", "object": "audio.voice", "name": "Anna María", "text": "What Anna says."}, one
    expect_error(router.request("/v1/audio/voices/nobody"), 404)
    for named in ({"Origin": "chrome-extension://abc"}, {"Host": "host.docker.internal"}, {"Origin": "http://localhost:3000"}):
        expect_error(router.send("GET", "/v1/audio/voices/Anna%20Mar%C3%ADa", None, named), 403)

    # The name stands for the recording and its words, on both routes, and what the request says itself comes first.
    by_hand = {"reference_audio_b64": base64.b64encode(sound).decode(), "reference_text": "What Anna says."}
    for name in ("Anna María", {"id": "Anna María"}):
        sent = expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", "voice": name}))["request"]
        assert "voice" not in sent and {key: sent[key] for key in by_hand} == by_hand, sent
    sent = expect_ok(router.request("/v1/generate", {"model": VOICE, "prompt": "hello", "params": {"voice": "Anna María"}}))["request"]
    assert "voice" not in sent and {key: sent[key] for key in by_hand} == by_hand, sent

    # A page named with --allow-origin neither sees saved voices nor speaks with them. A page of this computer does.
    local = {"Origin": "http://localhost:3000"}
    ask = {"model": VOICE, "input": "hello", "voice": "Anna María"}
    for named in ({"Origin": "chrome-extension://abc"}, {"Host": "host.docker.internal"}):
        for path, body in ((SPEECH, ask),
                           ("/v1/generate", {"model": VOICE, "prompt": "hello", "params": {"voice": "Anna María"}})):
            status, payload = router.send("POST", path, body, named)
            assert status >= 400 or "reference_audio_b64" not in payload["request"], (path, status, payload)
            assert base64.b64encode(sound).decode() not in json.dumps(payload), (path, payload)
        for path in ("/v1/audio/voices", f"/v1/audio/voices?model={VOICE}"):
            assert listed not in expect_ok(router.send("GET", path, None, named))["voices"], (named, path)
    expect_error(router.send("GET", "/v1/audio/voices/Anna%20Mar%C3%ADa/audio", None, {"Host": "host.docker.internal"}), 403)
    assert "reference_audio_b64" in expect_ok(router.send("POST", SPEECH, ask, local))["request"]
    for path in ("/v1/audio/voices", f"/v1/audio/voices?model={VOICE}"):
        assert listed in expect_ok(router.send("GET", path, None, local))["voices"], path
    for path, body in ((SPEECH, {"input": "hello", "voice": "Anna María", "reference_audio_b64": "UklGRg=="}),
                       ("/v1/generate", {"prompt": "hello", "params": {"voice": "Anna María"}, "inputs": {"ref_audio": "UklGRg=="}})):
        sent = expect_ok(router.request(path, {"model": VOICE, **body}))["request"]
        assert sent["reference_audio_b64"] == "UklGRg==" and not {"reference_text", "voice"} & set(sent), sent
    own = expect_ok(router.request("/v1/generate", {"model": VOICE, "prompt": "hello", "params": {"voice": "Anna María", "ref_text": "mine"}}))
    assert own["request"]["reference_text"] == "mine" and own["request"]["reference_audio_b64"] == by_hand["reference_audio_b64"], own
    assert expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", "voice": {"id": 5}}))["request"]["voice"] == {"id": 5}
    assert expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", "voice": "lee"}))["request"]["voice"] == "lee"

    # Of a model that copies voices with one precision only, a request that names none gets that one. What it cannot copy
    # is refused before it loads.
    running = lambda: {m["id"] for m in expect_ok(router.request("/v1/models/loaded"))["data"] if m["id"].startswith("picky")}
    def copy(model, **fields):
        status, payload = router.request(SPEECH, {"model": model, "input": "hello", **fields})
        generic = {"voice": fields.get("voice"), "ref_text": fields.get("reference_text")}
        inputs = {"ref_audio": fields["reference_audio_b64"]} if "reference_audio_b64" in fields else {}
        same = router.request("/v1/generate", {"model": model, "prompt": "hello", "inputs": inputs,
                                               "params": {key: value for key, value in generic.items() if value}})
        assert same[0] == status and (status != 200 or same[1]["request"].get("reference_audio_b64") ==
                                      payload["request"].get("reference_audio_b64")), (payload, same)
        assert status == 200 or same[1]["error"]["message"] == payload["error"]["message"], (payload, same)
        return status, payload
    said = lambda seconds: base64.b64encode(wav(seconds)).decode()
    for model, fields, error, hint in (
        ("picky", {"reference_audio_b64": said(31), "reference_text": "Hi."},
         "the recording is 31.0 seconds long, and Picky copies 1 to 30 seconds", "5 to 30 seconds"),
        ("picky", {"reference_audio_b64": said(0), "reference_text": "Hi."}, "the recording is 0.0 seconds long", "5 to 30"),
        ("picky", {"reference_audio_b64": said(2)}, "Picky needs the words spoken in the recording", "reference_text"),
        ("picky", {"reference_audio_b64": said(2), "reference_text": " \n"}, "Picky needs the words", "reference_text"),
        ("picky", {"reference_audio_b64": "UklGRg==", "reference_text": "Hi."}, "not a WAV file that Picky can read", "16-bit PCM WAV"),
        ("picky:fast", {"reference_audio_b64": said(2), "reference_text": "Hi."}, "picky:fast does not copy a voice", "use picky:q8_0"),
        ("picky:fast", {"voice": "Anna María"}, "picky:fast does not copy a voice", "use picky:q8_0")):
        refused = expect_error(copy(model, **fields), 400)
        assert error in refused["message"] and hint in refused["hint"], refused
    assert running() == set(), "a refused recording loaded a model"
    sent = expect_ok(copy("picky", voice="Anna María"))["request"]
    assert {key: sent[key] for key in by_hand} == by_hand and running() == {"picky:q8_0"}, (sent, running())
    expect_ok(copy("picky", reference_audio_b64=said(30), reference_text="Hi."))
    assert running() == {"picky:q8_0"}
    assert expect_ok(copy("picky", voice="lee"))["request"]["voice"] == "lee" and "picky:fast" in running()

    # A voice without words needs no text file.
    (folder / "copied.wav").write_bytes(sound)
    sent = expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", "voice": "copied"}))["request"]
    assert sent["reference_audio_b64"] == by_hand["reference_audio_b64"] and "reference_text" not in sent, sent
    assert expect_ok(router.request("/v1/audio/voices/copied"))["text"] == ""
    (folder / "copied.txt").write_bytes(b"caf\xe9")  # words that are not UTF-8 are not handed out changed
    assert expect_error(router.request("/v1/audio/voices/copied"), 500)["code"] == "invalid_voice"
    (folder / "copied.txt").unlink()

    # The page sends the words as a file part, which keeps their line breaks.
    expect_ok(router.request("/v1/audio/voices", b'--v\r\nContent-Disposition: form-data; name="name"\r\n\r\npart\r\n'
                             b'--v\r\nContent-Disposition: form-data; name="text"; filename="blob"\r\n\r\nOne.\nTwo.\r\n'
                             b'--v\r\nContent-Disposition: form-data; name="audio_sample"; filename="a.wav"\r\n\r\n' + sound +
                             b"\r\n--v--\r\n", "multipart/form-data; boundary=v"))
    assert expect_ok(router.request("/v1/audio/voices/part"))["text"] == "One.\nTwo."
    expect_ok(router.send("DELETE", "/v1/audio/voices/part"))

    assert expect_error(save("Anna María", sound), 409)["code"] == "voice_exists"
    for name in ("", "..", "../anna", "a/b", "a\\b", ".hidden", "lee", "x" * 101, "a\x00b", "con", "Lpt1.old"):
        expect_error(save(name, sound), 400)
    for audio in (b"", wav(61), wav(0)):
        expect_error(save("other", audio), 400)
    expect_error(router.request("/v1/audio/voices", b'--v\r\nContent-Disposition: form-data; name="name"\r\n\r\nother\r\n'
                                b'--v\r\nContent-Disposition: form-data; name="text"\r\n\r\n\xff\r\n--v\r\n'
                                b'Content-Disposition: form-data; name="audio_sample"; filename="a.wav"\r\n\r\n' + sound + b"\r\n--v--\r\n",
                                "multipart/form-data; boundary=v"), 400)
    assert len(list(folder.iterdir())) == 3 and not (router.home / "anna.wav").exists()
    for path in ("/v1/audio/voices/nobody", "/v1/audio/voices/..%2Fanna"):
        expect_error(router.send("DELETE", path), 404)
    assert expect_ok(router.send("DELETE", "/v1/audio/voices/Anna%20Mar%C3%ADa"))["deleted"] is True
    assert [file.name for file in folder.iterdir()] == ["copied.wav"]

    # Notes beside the sound do not count as sound, and are not kept.
    expect_ok(save("noted", wav(59, b"LIST" + struct.pack("<I", 1 << 18) + bytes(1 << 18))))
    assert (folder / "noted.wav").read_bytes() == wav(59)
    # Of several saves of one name, one wins, and its recording keeps its own words.
    for _ in range(5):
        with ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(lambda n: save("race", wav(n), text=str(n))[0], range(1, 9)))
        assert sorted(replies) == [200] + [409] * 7, replies
        assert (folder / "race.wav").read_bytes() == wav(int((folder / "race.txt").read_text())), replies
        expect_ok(router.send("DELETE", "/v1/audio/voices/race"))


def get(router, path):
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.headers, response.read()


INVITES = "https://api.kittenml.com/v1/waitlist"  # no test sends anything there

# nvidia-smi for one card, which has little memory free once the file `held` is there.
HELD_SMI = """import os, sys
from pathlib import Path
state = Path(os.environ["MM_SERVE_TEST_STATE"])
held = (state / "held").exists()
with (state / "queries").open("a") as log:
    print(sys.argv[1], file=log)
card = {"uuid": "GPU-one", "name": "GPU, small [8 GB]", "memory.total": "8192", "memory.free": "100" if held else "8000",
        "compute_cap": "8.9"}
print(", ".join(card[field] for field in sys.argv[1].split("=", 1)[1].split(",")))
"""


# nvidia-smi for two unlike cards, which it lists by slot.
STAND_IN_SMI = """import os, sys
from pathlib import Path
with (Path(os.environ["MM_SERVE_TEST_STATE"]) / "queries").open("a") as log:
    print(sys.argv[1], file=log)
cards = [{"uuid": "GPU-slow", "name": "Small GPU", "memory.total": "8192", "memory.free": "8000", "compute_cap": "8.6"},
         {"uuid": "GPU-fast", "name": "Big GPU", "memory.total": "24564", "memory.free": "24000", "compute_cap": "8.9"}]
for card in cards:
    card["memory.total"] = os.environ.get("MM_SERVE_TEST_CARD_MIB", card["memory.total"])
    print(", ".join(card[field] for field in sys.argv[1].split("=", 1)[1].split(",")))
"""


FAILING_SMI = "raise SystemExit(9)\n"

# nvidia-smi that does not answer until the file `awake` is there, and then lists one card.
LATE_SMI = """import os, sys, time
from pathlib import Path
state = Path(os.environ["MM_SERVE_TEST_STATE"])
with (state / "queries").open("a") as log:
    print(sys.argv[1], file=log)
if not (state / "awake").exists():
    time.sleep(30)
card = {"uuid": "GPU-late", "name": "Late GPU", "memory.total": "24564", "memory.free": "24000", "compute_cap": "8.9"}
print(", ".join(card[field] for field in sys.argv[1].split("=", 1)[1].split(",")))
"""


def devices_late(router):
    """A nvidia-smi that does not answer in time has not said that there is no GPU: it is asked again."""
    def seen():
        listed = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
        cards = [d["id"] for d in expect_ok(router.request("/v1/system"))["devices"]]
        return cards, [p["id"] for p in listed["precisions"] if p["available"]]

    assert seen() == (["cpu"], ["q8_0"])
    asked = (router.state / "queries").read_text()
    assert seen() == (["cpu"], ["q8_0"]) and (router.state / "queries").read_text() == asked, "waited for it again"
    (router.state / "awake").touch()
    deadline = time.monotonic() + 25
    while (found := seen()) != (["cuda:0", "cpu"], ["q8_0", "ternary"]):
        assert time.monotonic() < deadline, found
        time.sleep(0.5)
    # Each device now has a different default pack. The picker and both speech routes use that same choice.
    def voices(selector):
        return [v["id"] for v in expect_ok(router.request("/v1/audio/voices?model=" + selector))["voices"]]

    assert voices(VOICE) == voices("test-voice:ternary") == ["Bruno", "Willow"]
    assert [v["id"] for v in expect_ok(router.request("/v1/audio/voices"))["voices"]] == ["Bruno", "Otis", "Willow"]  # of both packs
    assert voices(VOICE + "&device=cpu") == voices(VOICE + "-old") == voices(VOICE + ":q8_0") == ["Bruno", "Otis"]
    for voice in ("bruno", "BRUNO", "DEFAULT", {"id": "bruno"}, "alloy", "Otis", "otis"):
        sent = expect_ok(router.request(SPEECH, {"model": VOICE + ":q8_0", "input": "hello", "voice": voice}))["request"]
        assert sent["voice"] == voice, sent
    expect_error(router.request("/v1/generate", {
        "model": VOICE + ":q8_0", "prompt": "hello", "params": {"voice": "bruno"},
    }), 400)
    expect_error(router.request(SPEECH, {"model": VOICE + ":ternary", "input": "hello", "voice": "bruno"}), 400)
    for route, fields in (("/v1/generate", {"prompt": "hello", "params": {"voice": "Willow"}}),
                          (SPEECH, {"input": "hello", "voice": "Willow"})):
        expect_error(router.request(route, {"model": VOICE + ":q8_0", **fields}), 400)
        sent = expect_ok(router.request(route, {"model": VOICE + ":ternary", **fields}))["request"]
        assert sent["voice"] == "Willow", sent
    expect_error(router.request("/v1/generate", {
        "model": VOICE + ":ternary", "prompt": "hey", "params": {"voice": "unknown", "stream": True},
    }), 400)
    print("The card was found once nvidia-smi answered, without a restart")


def devices(router):
    models = lambda query="": {model["id"]: model for model in expect_ok(router.request("/v1/models" + query))["data"]}
    listing = models()
    assert listing[VOICE]["device"] == "cuda:0" and listing[VOICE]["devices"] == ["cuda:0", "cuda:1", "cpu"], listing[VOICE]
    assert models("?device=auto") == listing
    assert listing["whisper"]["devices"] == ["cpu"], "a device that has no precision of the model was offered"
    assert listing["flux"]["devices"] == [], "a device without an installed runner was offered"
    assert [p["available"] for p in listing[VOICE]["precisions"] if p["id"] == "newer"] == [False], listing[VOICE]
    refused = expect_error(router.request("/v1/models/pull", {"model": VOICE + ":newer"}), 400)
    assert "requires CUDA compute capability 9.0+" in refused["message"], refused
    for query in ("", "?device=cpu", "?device=cuda:0"):
        assert not any(p["available"] for p in models(query)["flux"]["precisions"]), query
    assert models("?device=cpu")[VOICE]["device"] == "cpu"
    assert not any(p["available"] for p in models("?device=cuda:1")["whisper"]["precisions"])
    changes = {p["id"]: p.get("changes_video", False) for p in models("?device=cuda:0")["ltx"]["precisions"]}
    assert changes == {"q8_0": False, "card": sys.platform == "linux"}, changes
    system = expect_ok(router.request("/v1/system"))
    offered = system["devices"]
    assert [d["id"] for d in offered] == ["cuda:0", "cuda:1", "cpu"] and "memory_gb" not in offered[2], offered
    # cuda:N is the card that CUDA calls N, whichever slot nvidia-smi lists it in.
    assert [(d["name"], d["memory_gb"]) for d in offered[:2]] == [("Big GPU", 25.76), ("Small GPU", 8.59)], offered
    assert system["device"]["name"] == "Big GPU", system

    say = lambda **more: expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hello", **more}))
    gpu, cpu = say(), say(device="cpu")
    assert gpu["port"] != cpu["port"] and "device" not in cpu["request"], (gpu, cpu)
    # Both stay loaded. Naming the card that the server goes to by itself is the same copy.
    assert {say(device=named)["port"] for named in ("cuda:0", "cuda", "auto")} == {say()["port"]} == {gpu["port"]}
    assert say(device="cpu")["port"] == cpu["port"]
    second = say(device="cuda:1")
    assert second["port"] not in (gpu["port"], cpu["port"]), second
    assert (router.state / f"visible-{RUNNERS[VOICE]}").read_text().split() == ["GPU-slow"], "the runner saw other GPUs"
    key = VOICE + ":q8_0"
    loaded = expect_ok(router.request("/v1/models/loaded"))["data"]
    assert sorted((m["id"], m["device"]) for m in loaded) == [(key, "cpu"), (key, "cuda:0"), (key, "cuda:1")], loaded
    assert all(m["memory_gb"] > 0 for m in loaded) and "DEVICE" in router_cli(router, "ps")

    generated = expect_ok(router.request("/v1/generate", {"model": VOICE, "prompt": "hello", "device": "cpu"}))
    assert generated["port"] == cpu["port"] and "device" not in generated["request"], generated
    form = b"".join(b'--t\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % field
                    for field in ((b"model", b"whisper"), (b"device", b"cpu")))
    form += b'--t\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nRIFF\r\n--t--\r\n'
    heard = expect_ok(router.request(ASR, form, "multipart/form-data; boundary=t"))
    assert 'name="device"' not in heard["contents"], heard
    with ws_connect(router, f"{SPEECH}/stream") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "speech.create", "model": VOICE, "device": "cpu"}).encode())
        assert ws_reply(stream) == {"type": "speech.create", "model": RUNNERS[VOICE]}
    with ws_connect(router, f"{SPEECH}/stream?model=test-voice&device=cpu") as (conn, stream):
        assert "device" not in ws_reply(stream)["target"]
    assert len(router.starts(VOICE)) == 3, "a request loaded another copy"

    for unknown in ("cuda:7", "rocm:0", "iphone", "gpu", 1):
        refused = expect_error(router.request(SPEECH, {"model": VOICE, "input": "hi", "device": unknown}), 400)
        assert refused["code"] == "invalid_request", (unknown, refused)
    expect_error(router.request("/v1/generate", {"model": "whisper", "prompt": "hi", "device": "cuda:0",
                                                 "inputs": {"audio": "UklGRg=="}}), 400)
    status, payload = router.send("DELETE", "/v1/models/" + key)
    assert status == 409 and payload["error"]["code"] == "model_loaded", (status, payload)
    # A request that names a device unloads only the copy there.
    one = router.request("/v1/models/unload", {"model": key, "device": "cuda:1"})
    assert expect_ok(one) == {"unloaded": [key], "busy": []}, one
    places = lambda: sorted(m["device"] for m in expect_ok(router.request("/v1/models/loaded"))["data"] if m["id"] == key)
    assert places() == ["cpu", "cuda:0"], places()
    # A device is named as in a request that runs the model: "cuda" is the first card, and no other word passes.
    for unknown in ("cuda:7", "rocm:0", "gpu", 1):
        refused = expect_error(router.request("/v1/models/unload", {"model": key, "device": unknown}), 400)
        assert refused["code"] == "invalid_request", (unknown, refused)
    assert places() == ["cpu", "cuda:0"], places()
    assert expect_ok(router.request("/v1/models/unload", {"model": key, "device": "cuda"})) == {"unloaded": [key], "busy": []}
    assert places() == ["cpu"], places()
    assert expect_ok(router.request("/v1/models/unload", {"model": VOICE})) == {"unloaded": [key], "busy": []}
    assert [m["id"] for m in expect_ok(router.request("/v1/models/loaded"))["data"]] == ["whisper:q8_0"]
    assert router.send("DELETE", "/v1/models/" + key)[0] == 200
    print("A model ran on the GPU, the processor and a second GPU without a restart")


def devices_hidden(router):
    """CUDA_VISIBLE_DEVICES hides the only card, which nvidia-smi still lists: the processor is used, and that is said."""
    why = f'no graphics card is visible with CUDA_VISIBLE_DEVICES="{router.start["env"]["CUDA_VISIBLE_DEVICES"]}"'
    model = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
    assert model["device"] == "cpu" and model["devices"] == ["cpu"], model
    system = expect_ok(router.request("/v1/system"))
    assert system["device"]["id"] == "cpu" and [d["id"] for d in system["devices"]] == ["cpu"], system
    assert router.log.read_text().count(why) == 1, router.log.read_text()
    expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hi"}))
    assert [m["device"] for m in expect_ok(router.request("/v1/models/loaded"))["data"]] == ["cpu"]
    for asked in ("cuda", "cuda:0"):
        assert expect_error(router.request(SPEECH, {"model": VOICE, "input": "hi", "device": asked}), 400)["message"] == why
    for command in (["run", VOICE, "hi"], ["serve", "--port", "1"]):
        refused = subprocess.run([str(router.cli), *command, "--device", "cuda"], capture_output=True, text=True, timeout=15,
                                 env=router.start["env"])
        assert refused.returncode == 2 and f"error: {why}\n" in refused.stderr, refused


def devices_listed(router):
    """With a list, cuda:N is the N-th card of that list, for the server as for the model's runner."""
    system = expect_ok(router.request("/v1/system"))
    cards = [(d["id"], d["name"], d["memory_gb"]) for d in system["devices"][:-1]]
    assert cards == [("cuda:0", "Small GPU", 8.59), ("cuda:1", "Big GPU", 25.76)], system
    assert system["device"]["name"] == "Small GPU", system
    for device, sees in (("cuda:0", "1,0"), ("cuda:1", "GPU-fast")):
        expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hi", "device": device}))
        assert (router.state / f"visible-{RUNNERS[VOICE]}").read_text().split()[-1] == sees, (device, sees)


def devices_asked(router, *cards):
    """Each start of nvidia-smi takes time: the server that starts has asked once, for all cards and all that it needs."""
    asked = (router.state / "queries").read_text().splitlines()
    assert len(asked) == 1, asked
    system = expect_ok(router.request("/v1/system"))
    assert [(d["name"], d["memory_gb"]) for d in system["devices"][:-1]] == list(cards), system
    assert (router.state / "queries").read_text().splitlines() == asked, "asked again for what cannot change"


def devices_held(router, held, name, refused):
    """A server started with --device `held` offers and loads that device only."""
    model = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
    assert model["device"] == held and model["devices"] == [held], model
    system = expect_ok(router.request("/v1/system"))
    assert [d["id"] for d in system["devices"]] == [held] and name in (None, system["devices"][0]["name"]), system
    ports = {expect_ok(router.request(SPEECH, {"model": VOICE, "input": "hi", **more}))["port"]
             for more in ({}, {"device": held}, {"device": "auto"})}
    assert len(ports) == 1, ports
    for device in refused:
        error = expect_error(router.request(SPEECH, {"model": VOICE, "input": "hi", "device": device}), 400)
        assert error["code"] == "invalid_request", error
    assert len(router.starts(VOICE)) == 1, "a request loaded onto another device"
    print(f"--device {held} held")


def page(router):
    parts = {"/": "text/html", "/ui/style.css": "text/css", "/ui/app.js": "text/javascript",
             "/ui/transcribe.js": "text/javascript", "/ui/voices.js": "text/javascript", "/ui/pictures.js": "text/javascript", "/ui/library.js": "text/javascript", "/ui/cast.js": "text/javascript", "/ui/design.js": "text/javascript", "/ui/music.js": "text/javascript", "/ui/upscale.js": "text/javascript", "/ui/stream.js": "text/javascript", "/ui/i18n.js": "text/javascript", "/ui/cloud.js": "text/javascript", "/ui/mic.js": "text/javascript",
             "/ui/figtree.woff2": "font/woff2", "/ui/kitten.svg": "image/svg+xml"}
    parts["/ui/textfile.js"] = "text/javascript"
    parts["/ui/dictate.js"] = "text/javascript"
    for path, kind in parts.items():
        status, headers, body = get(router, path)
        charset = "; charset=utf-8" if kind.startswith("text/") else ""
        assert status == 200 and headers["Content-Type"] == kind + charset, (path, status, headers)
        source = Path(__file__).parents[2] / "tools/multimodal/ui" / ("index.html" if path == "/" else Path(path).name)
        assert body == source.read_bytes(), path
        assert "default-src 'self'" in headers["Content-Security-Policy"] and headers["X-Content-Type-Options"] == "nosniff"
        assert "media-src 'self' data: blob:;" in headers["Content-Security-Policy"], headers
        # The invite form for Cloud may reach one address, when the user sends it.
        assert f"connect-src 'self' ws://127.0.0.1:* ws://localhost:* {INVITES};" in headers["Content-Security-Policy"], headers
        # The page works offline: it loads nothing from another host. The SVG namespace is a name, not an address.
        assert not re.search(rb"https?://", body.replace(b"http://www.w3.org/2000/svg", b"")), path
        assert path == "/" or path.encode() in get(router, "/")[2] + get(router, "/ui/transcribe.js")[2], path
    assert f"open     http://127.0.0.1:{router.port}" in router.log.read_text()

    # What the page needs to offer a model before it is downloaded.
    models = {model["id"]: model for model in expect_ok(router.request("/v1/models"))["data"]}
    # The page compares these with what a model needs.
    system = expect_ok(router.request("/v1/system"))
    assert "cloud" not in system, system
    assert system["device"]["id"] == ("metal" if sys.platform == "darwin" and os.uname().machine == "arm64" else "cpu") and system["device"]["name"], system
    # The GPU of a Mac can use a part of its memory.
    assert (0 < system["device"].get("memory_gb", 0) <= system["ram_gb"]) == (system["device"]["id"] == "metal"), system
    assert system["ram_gb"] > .1 and system["disk_free_gb"] >= 0 and system["models_gb"] >= 0, system
    assert {model["device"] for model in models.values()} == {"cpu"}, models
    voice = models[VOICE]
    assert voice["default_precision"] == "q8_0" and voice["license"] == "MIT" and voice["gated"] is False, voice
    precision, = voice["precisions"]
    streamed, = models["ltx"]["precisions"]
    assert (streamed["memory_gb"], streamed["minimum_memory_gb"]) == (1, .5) and "minimum_memory_gb" not in precision, models
    assert precision["id"] == "q8_0" and precision["available"] and precision["download_bytes"] > precision["missing_bytes"] == 0, precision

    # Some packages lack a runner: its model is not offered, and nothing is downloaded for it. One added later counts.
    runner, aside = router.state / "runners" / RUNNERS["ltx"], router.state / "aside"
    runner.rename(aside)
    offered = {model["id"]: model["precisions"][0]["available"] for model in expect_ok(router.request("/v1/models"))["data"]}
    assert offered == {VOICE: True, "whisper": True, "ltx": False, "flux": True}, offered
    refusal = f"ltx:q8_0 cannot run here: this installation has no {RUNNERS['ltx']} runner"
    assert expect_error(router.send("POST", "/v1/models/pull", {"model": "ltx"}), 400)["message"] == refusal
    env = dict(os.environ, MULTIMODAL_HOME=str(router.home), MULTIMODAL_CATALOG_DIR=str(router.catalog),
               MULTIMODAL_RUNNER_DIR=str(router.state / "runners"),
               HF_ENDPOINT="http://127.0.0.1:1")  # a download would fail with another error
    for args, code, said in ((["pull", "ltx"], 2, refusal), (["run", "ltx", "a kite"], 2, refusal),
                             (["list", "--all"], 0, "other platforms")):
        result = subprocess.run([str(router.cli), *args], env=env, capture_output=True, text=True, timeout=20)
        assert result.returncode == code and said in result.stdout + result.stderr, (args, result)
    aside.rename(runner)
    assert all(model["precisions"][0]["available"] for model in expect_ok(router.request("/v1/models"))["data"])

    # The event stream says which models are loaded, first at once and then on every change.
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:
        conn.request("GET", "/v1/events")
        stream = conn.getresponse()
        event = lambda: json.loads(next(line for line in iter(stream.readline, b"") if line.startswith(b"data: "))[6:])
        assert event() == {"type": "loaded", "models": []}
        speech(router)
        while not ((models := event()["models"]) and models[0]["state"] == "idle"):
            pass
        assert models[0]["id"] == VOICE + ":q8_0" and models[0]["ram_gb"] > 0 and "expires_in" not in models[0], models

    # Where a browser is installed, the page's script must run to its end: its last step opens the event stream, and
    # that asks for the models a second time.
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser:
        asked = lambda: router.log.read_text().count("GET /v1/models  ")
        before = asked()
        with tempfile.TemporaryDirectory(prefix="mm-page-", ignore_cleanup_errors=True) as profile:
            tab = subprocess.Popen([browser, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--no-first-run",
                                    f"--user-data-dir={profile}", "--remote-debugging-port=0", f"http://127.0.0.1:{router.port}/"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 60  # a shared build machine can take 20 s to start the browser
                while asked() < before + 2:
                    assert time.monotonic() < deadline, "the page's script did not run to its end"
                    time.sleep(0.1)
            finally:
                tab.kill()
                tab.wait()


def default_budget(router):
    """Without --max-memory: 24 GB, or what this computer has when that is less. Its cards count together, and a Mac counts
    the part of its memory that its GPU can use."""
    system = expect_ok(router.request("/v1/system"))
    cards = sum(device.get("memory_gb", 0) for device in system["devices"])
    mac = system["device"]["id"] == "metal"
    assert not mac or .6 * system["ram_gb"] < cards < .8 * system["ram_gb"] or sys.platform == "darwin", system
    want = min(24, cards if mac else max(system["ram_gb"], cards))
    step = 10 ** (math.floor(math.log10(want)) - 1)  # the banner shows two digits
    said = float(re.search(r"runner memory (\S+) GB", router.log.read_text()).group(1))
    assert abs(said - round(want / step) * step) < 1e-6, (said, system)


def page_off(router):
    assert get(router, "/")[0] == get(router, "/ui/app.js")[0] == 404
    expect_ok(router.request("/v1/models"))
    assert "open " not in router.log.read_text()


@contextmanager
def in_browser(browser, url):
    """The page in a headless browser. Yields a function that waits until an expression of JavaScript is truthy there,
    and returns it (Chrome DevTools Protocol)."""
    with tempfile.TemporaryDirectory(prefix="mm-page-", ignore_cleanup_errors=True) as profile:
        tab = subprocess.Popen([browser, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--no-first-run",
                                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",  # a microphone
                                f"--user-data-dir={profile}", "--remote-debugging-port=0", url],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 60  # a shared build machine can take 20 s to start the browser
            pages = []
            while not pages:
                assert time.monotonic() < deadline, "the browser did not open the page"
                time.sleep(0.1)
                try:
                    port = int((Path(profile) / "DevToolsActivePort").read_text().split()[0])
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
                        conn.request("GET", "/json/list")
                        pages = [t for t in json.loads(conn.getresponse().read()) if t["url"] == url]
                except (OSError, IndexError, ValueError):
                    pass
            with ws_connect(SimpleNamespace(port=port), urlsplit(pages[0]["webSocketDebuggerUrl"]).path) as (conn, stream):
                ids = itertools.count(1)

                def send(method, params):
                    ws_send(conn, 1, json.dumps({"id": next(ids), "method": method, "params": params}).encode())
                    return json.loads(ws_frame(stream)[1])

                def until(expression):
                    end = time.monotonic() + 30
                    while True:
                        result = send("Runtime.evaluate", {"expression": expression, "returnByValue": True}).get("result", {})  # none while a page reloads
                        value = result.get("result", {}).get("value")
                        if value and "exceptionDetails" not in result:
                            return value
                        assert time.monotonic() < end, (expression, result, until("document.body.innerText"))
                        time.sleep(0.1)

                def press(text):  # keys, as a person types them, also "\b" and "\t"
                    for key in text:
                        name = {"\b": "Backspace", "\t": "Tab"}.get(key)
                        stroke = {"key": name, "windowsVirtualKeyCode": ord(key)} if name else {"key": key, "text": key}
                        for kind in ("keyDown", "keyUp"):
                            send("Input.dispatchKeyEvent", {"type": kind, **stroke})

                until.send = send  # for what a script cannot do, such as a finger on the screen
                until.press = press
                yield until
        finally:
            tab.kill()
            tab.wait()


@contextmanager
def in_firefox(browser, url):
    """The same as in_browser(), as far as waiting and typing go (WebDriver BiDi)."""
    with tempfile.TemporaryDirectory(prefix="mm-page-", ignore_cleanup_errors=True) as profile:
        log = Path(profile) / "firefox.log"
        with log.open("w") as out:
            tab = subprocess.Popen([browser, "--headless", "--no-remote", "--profile", profile, "--remote-debugging-port=0", url],
                                   stdout=out, stderr=out, env={**os.environ, "HOME": profile})
        try:
            deadline = time.monotonic() + 60
            while not (ready := re.search(r"BiDi listening on ws://127\.0\.0\.1:(\d+)", log.read_text(errors="replace"))):
                assert time.monotonic() < deadline and tab.poll() is None, log.read_text(errors="replace")
                time.sleep(0.1)
            with ws_connect(SimpleNamespace(port=int(ready[1])), "/session") as (conn, stream):
                conn.settimeout(60)  # it answers once its window is there
                ids = itertools.count(1)

                def send(method, params):
                    ws_send(conn, 1, json.dumps({"id": next(ids), "method": method, "params": params}).encode())
                    return json.loads(ws_frame(stream)[1])

                send("session.new", {"capabilities": {}})
                pages = []
                while not pages:
                    assert time.monotonic() < deadline, "the browser did not open the page"
                    time.sleep(0.1)
                    pages = [p["context"] for p in send("browsingContext.getTree", {})["result"]["contexts"] if p["url"] == url]

                def until(expression):
                    end = time.monotonic() + 30
                    while True:
                        reply = send("script.evaluate", {"expression": f"JSON.stringify({expression})", "target": {"context": pages[0]}, "awaitPromise": False})
                        value = json.loads(reply.get("result", {}).get("result", {}).get("value") or "null")
                        if value:
                            return value
                        assert time.monotonic() < end, (expression, reply, until("document.body.innerText"))
                        time.sleep(0.1)

                def press(text):
                    keys = [{"type": kind, "value": {"\b": "\ue003", "\t": "\ue004"}.get(key, key)} for key in text for kind in ("keyDown", "keyUp")]
                    reply = send("input.performActions", {"context": pages[0], "actions": [{"type": "key", "id": "keys", "actions": keys}]})
                    assert reply["type"] == "success", reply

                until.press = press
                yield until
        finally:
            tab.kill()
            tab.wait()


def short_sound():
    sound = b"\x00\x10" * 2400
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(sound), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(sound)) + sound


class Cloud(BaseHTTPRequestHandler):
    """Stands in for KittenML Cloud and remembers who asked."""
    seen = []
    status = {"state": "ready", "deployed": False, "free_until": None}
    models = [VOICE, "flux"]
    broken = False  # every request then fails, as a model can

    def log_message(self, *args):
        pass

    def answer(self, status, body=b"", kind="application/json"):
        self.send_response(status)
        for name, value in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
                            ("Content-Type", kind), ("Content-Length", str(len(body)))):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.seen.append(("OPTIONS", self.path, None))
        self.answer(204)

    def do_GET(self):
        self.seen.append(("GET", self.path, self.headers.get("Authorization")))
        self.answer(200, json.dumps({"data": [{"id": model} for model in self.models]} if self.path == "/v1/models" else
                                    self.status).encode())

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.seen.append(("POST", self.path, self.headers.get("Authorization")))
        if self.status["state"] == "starting":
            return self.answer(503, json.dumps({"error": {"code": "starting", "message": "Cloud is starting."}}).encode())
        if self.broken:
            error = {"code": "media_generation_failed", "message": "No."}
            if self.path.startswith("/v1/images"):  # a picture fails in its stream, which offers Retry
                return self.answer(200, f"data: {json.dumps({'type': 'error', 'error': error})}\n\n".encode(), "text/event-stream")
            return self.answer(400, json.dumps({"error": error}).encode())
        if self.path == "/v1/audio/speech":
            return self.answer(200, short_sound(), "audio/wav")
        picture = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        event = {"type": "image_generation.completed", "b64_json": picture}
        self.answer(200, f"data: {json.dumps(event)}\n\n".encode(), "text/event-stream")


def page_engine_stops(router):
    """When the engine ends while it works, the page says so and keeps the text, and the next request starts the engine again."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    (router.state / "release").touch()

    def generate(until, text):
        until(f"""(document.querySelector('#text').value = {json.dumps(text)},
                   document.querySelector('#text').dispatchEvent(new Event('input', {{bubbles: true}})), true)""")
        until("(button => button && !button.disabled && (button.click(), true))(document.querySelector('#go[data-act=speak]'))")

    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        until("!!document.querySelector('#go[data-act=speak]')")
        loads = 1
        # An answer that never begins, one that breaks off, and an engine without memory.
        stops, full = "stopped while it worked", "ran out of memory"
        for text, streamed, said in (("stuck otherwise", False, stops), ("sse-die", True, stops), ("sse-die", False, stops),
                                     ("drain", False, stops), ("sse-drain", True, stops),
                                     ("die", False, full), ("sse-full", True, full), ("sse-full", False, full), ("metal", True, full)):
            until(f"(import('/ui/app.js').then(({{S}}) => {{ S.speech.stream = {json.dumps(streamed)}; S.speech.problem = null; window.ready = {loads}; }}), window.ready === {loads})")
            generate(until, text)
            until(f"""document.querySelector('.problem')?.textContent.includes('The engine {said}. The next request starts it again.') &&
                      document.querySelector('.problem').textContent.includes('Unload idle models') === {json.dumps(said == full)} &&
                      document.querySelector('#text').value === {json.dumps(text)}""")
            generate(until, f"hello {loads}")
            loads += 1
            eventually(lambda: f"hello {loads - 1}" in (router.state / f"request-{RUNNERS[VOICE]}").read_text(), "the next request did not run", 20)
            assert len(router.starts(VOICE)) == loads, (text, router.starts(VOICE))
            until("!document.querySelector('.problem')")

        # An engine that goes on keeps its own words.
        generate(until, "memory")
        until("""document.querySelector('.problem')?.textContent.includes('decode failed: out of memory') &&
                 !document.querySelector('.problem').textContent.includes('starts it again')""")
        generate(until, "hello after that")
        until("!document.querySelector('.problem')")
        assert len(router.starts(VOICE)) == loads, router.starts(VOICE)

        # A picture comes as a stream of steps.
        until("location.hash = 'images'")
        until("""(go => go && !go.disabled && (document.querySelector('#text').value = 'sse-die', go.click(), true))(document.querySelector('#go[data-act=create]'))""")
        until("""document.querySelector('.problem')?.textContent.includes('The engine stopped while it worked. The next request starts it again.') &&
                 document.querySelector('#text').value === 'sse-die'""")


def media_actions_below_prompt(until):
    """Measure the rendered layout. The primary action stays with the editor, even when it opens setup."""
    until("""(() => {
        const rect = selector => document.querySelector(selector).getBoundingClientRect();
        const model = rect('#left #bar #c-model'), settings = rect('#media-jump'), stage = rect('#stage');
        const text = rect('#text'), go = rect('#left #bar #go'), cloud = rect('#left #bar #cloud-invite');
        const row = document.querySelector('#bar');
        return stage.bottom <= text.top && rect(innerWidth > 860 ? '#stage .sample-line' : '#stage [data-fold]').height &&
            model.top >= text.bottom && model.top <= text.bottom + 16 &&
            (innerWidth > 860 || settings.height && settings.top === model.top && settings.left >= model.right) &&
            (model.right <= cloud.left || model.bottom <= cloud.top) &&
            go.top === cloud.top && cloud.right <= go.left &&
            [model, cloud, go].every(r => r.height && r.top >= text.bottom &&
                r.left >= text.left - 1 && r.right <= text.right + 1) &&
            row.scrollWidth <= row.clientWidth + 1;
    })()""")


def hold_device_change(until):
    # Hold only the user's device request, leaving event-stream refreshes alone.
    until("""(window.finishSwitch = null, window.fetch = (real => (path, options) => {
             if (!options?.signal || !String(path).startsWith('/v1/models')) return real(path, options);
             window.fetch = real;
             return new Promise(resolve => {
               window.finishSwitch = ok => resolve(ok ? real(path) : Response.json({}, {status: 503}));
             });
             })(window.fetch), document.querySelector('#run-target').click(), true)""")


def page_missing_runner(router):
    """Missing engines with and without cached weights. Generate explains setup without submitting the prompt."""
    models = {m["id"]: m for m in expect_ok(router.request("/v1/models"))["data"]}
    assert models[VOICE]["pulled"] and not models["flux"]["pulled"], models
    for name in (VOICE, "flux", "ltx"):
        p, = models[name]["precisions"]
        assert not p["available"] and p["missing_runner"] is True, p
    assert all("missing_runner" not in p for p in models["whisper"]["precisions"]), models["whisper"]
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser:
        with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
            until("document.querySelector('#alert')?.textContent.includes('Engine not installed')")
            until("!document.querySelector('#go')")
            until("document.querySelector('#run-target').textContent === 'CPU'")
            until("(document.querySelector('#run-target').click(), true)")
            until("""!!document.querySelector('#menu [data-hardware=""]:disabled') &&
                     !document.querySelector('#menu [data-hardware]:enabled')""")
            until.send("Emulation.setDeviceMetricsOverride", {"width": 320, "height": 844, "deviceScaleFactor": 1, "mobile": True})
            for page, name, output in (("images", "flux", "image.png"), ("video", "ltx", "video.mp4")):
                until(f"location.hash = '{page}'")
                until(f"""innerWidth === 320 && !!document.querySelector('#go[data-how-model="{name}"][aria-haspopup=dialog][aria-describedby=media-setup]') &&
                         document.querySelector('#media-setup')?.innerText.includes('Engine not installed') &&
                         !!document.querySelector('#stage [data-use-prompt]')""")
                until("""document.querySelectorAll('#bar .get').length === 1 &&
                         document.querySelector('#go').innerText.trim() === 'Generate'""")
                media_actions_below_prompt(until)
                until("(document.querySelector('#stage [data-use-prompt]').click(), true)")
                prompt = until("document.querySelector('#text').value")
                until("(document.querySelector('#go').click(), true)")
                until(f"""document.querySelector('#how-model').open && document.querySelector('#how-body').innerText.includes('press Generate') &&
                         document.querySelector('#how-body').innerText.includes('-o {output}')""")
                until("""document.querySelector('#how-body .how-state').textContent.includes('missing the engine') &&
                         document.querySelector('#how-body .how-install')?.textContent.includes('docs/install.md') &&
                         document.querySelector('main > header').scrollWidth <= innerWidth + 1 &&
                         document.querySelector('#run-target').textContent === 'CPU'""")
                until("(document.querySelector('[data-how-close]').click(), true)")
                assert until("document.querySelector('#text').value") == prompt
                until("!!document.querySelector('#stage .sample-line')")
            # Exercise the same video dock with other catalog states, keeping the server unchanged.
            until("""(import('/ui/app.js').then(({S, drawDock}) => {
                const model = S.models.get('ltx');
                window.mediaFixture = (precision, cached = false) => {
                    S.models.set('ltx', precision ? {...model, devices: [], pulled_precisions: cached ? ['q8_0'] : [],
                        precisions: [{id: 'q8_0', available: true, ...precision}]} : model);
                    drawDock();
                };
            }), true)""")
            until("typeof window.mediaFixture === 'function'")
            for precision, cached, reason in (({"available": False}, False, "Not for this device"),
                                              ({"needs_conversion": True, "prepared": False}, False, "Model conversion required"),
                                              ({"needs_conversion": True, "prepared": False}, True, "Not set up for Processor")):
                until(f"(mediaFixture({json.dumps(precision)}, {json.dumps(cached)}), true)")
                until(f"""document.querySelector('#media-setup')?.innerText.includes('ltx · {reason}') &&
                         document.querySelector('#go[data-how-model=ltx]')?.innerText.trim() === 'Generate'""")
                until("(document.querySelector('#go').click(), true)")
                until("document.querySelector('#how-model').open && document.querySelector('#how-heading').textContent.includes('ltx')")
                until("(document.querySelector('[data-how-close]').click(), true)")
            until("(mediaFixture({download_bytes: 14e9, missing_bytes: 12e9}), true)")
            until("""(bar => bar.scrollWidth <= bar.clientWidth + 1 && bar.querySelectorAll('.get').length === 1 &&
                     bar.querySelector('#go[data-act=pull-go]')?.innerText.trim() === 'Download ltx, 12.0 GB and generate')(document.querySelector('#bar'))""")
            until("""(field => (field.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', bubbles:true})),
                     field.value = ' ', field.dispatchEvent(new Event('input', {bubbles:true})), true))(document.querySelector('#text'))""")
            until("document.querySelector('#go')?.innerText.trim() === 'Download ltx, 12.0 GB'")
            until("(mediaFixture(), true)")
            until.send("Emulation.clearDeviceMetricsOverride", {})
            until("""(document.querySelector('#text').dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', bubbles:true})), true)""")
            until("document.querySelector('#how-model').open === matchMedia('(pointer:fine)').matches")
            until("(document.querySelector('#how-model[open] [data-how-close]')?.click(), true)")
            assert until("""JSON.stringify(performance.getEntriesByType('resource').map(e => new URL(e.name).pathname)
                         .filter(path => ['/v1/generate', '/v1/models/pull'].includes(path)))""") == "[]"
            until("location.hash = 'models'")
            cached = until(f"""document.querySelector('#rows [data-ask="{VOICE}:q8_0"]')?.closest("li").textContent""")
            assert "Engine not installed" in cached and "Use" not in cached, cached
            other = until("""[...document.querySelectorAll("#rows li")].find(row =>
                row.querySelector("b")?.textContent === "flux")?.textContent""")
            assert "Engine not installed" in other and "Download" not in other, other
            # Ctrl+K opens the matching entry even if this package cannot run it.
            until("""document.dispatchEvent(new KeyboardEvent("keydown", {key: "k", ctrlKey: true, bubbles:true})),
                     !!document.querySelector('#go-to')""")
            until("""(field => (field.value = 'flux t2i', field.dispatchEvent(new Event('input',{bubbles:true})),
                     !!document.querySelector('#places button')))(document.querySelector('#go-to'))""")
            until("""(document.querySelector('#places button').click(), true)""")
            until("""document.activeElement.id === 'model-row-flux' && document.activeElement.textContent.includes('Engine not installed')""")


def page_unavailable_pack(router):
    """The files match the config but this device cannot run the model."""
    voice = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
    assert voice["pulled_precisions"] == ["q8_0"], voice
    p, = voice["precisions"]
    assert p["id"] == "q8_0" and not p["available"] and not p["prepared"], voice
    assert "missing_runner" not in p, p  # a GPU-only model cannot run on this CPU even with the engine
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser:
        with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
            row = f"""document.querySelector('#rows [data-ask="{VOICE}:q8_0"]')?.closest("li")"""
            text = until(f"{row}?.textContent")
            assert "Not for this device" in text and "Use" not in text and "multimodal pull" not in text, text


def page_text_encoder(router):
    """A model's other text encoder is a choice of its own: the page downloads what it needs, and names it in the request."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    small = router.files / "Z-Image-Turbo-GGUF/z-image-turbo-text-encoder-q4_k.gguf"
    small.unlink()
    choose = lambda name: f"""(list => list && (list.value = "{name}", list.dispatchEvent(new Event("change", {{bubbles: true}})), true))(document.querySelector("#e-flux"))"""
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        until("document.querySelector('#e-flux')?.value === 'bf16' && !!document.querySelector('#go[data-act=create]')")
        until(choose("q4_k"))
        until("!!document.querySelector('#go[data-act=pull-go]')")
        until("(location.hash = 'models', true)")  # what is here can still be deleted
        until("!!document.querySelector('#rows [data-pull=\"flux:q8_0+q4_k\"]') && !!document.querySelector('#rows [data-ask=\"flux:q8_0\"]')")
        until("(location.hash = 'images', true)")
        until(choose("bf16"))
        until("!!document.querySelector('#go[data-act=create]')")
        small.write_bytes(b"fake GGUF")
        until("(window.old = true, location.reload(), true)")
        until("!window.old && document.querySelector('#e-flux')?.value === 'bf16'")
        until(choose("q4_k"))
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        until("""(box => (box.value = "a kite", box.dispatchEvent(new Event("input", {bubbles: true})), document.querySelector('#go[data-act=create]').click(), true))(document.querySelector("#text"))""")
        sent = json.loads(until("window.sent"))
        assert (sent["model"], sent["text_encoder"]) == ("flux:q8_0", "q4_k"), sent


def page_video_change(router):
    """A video to change goes out with the request or not at all: where only the processor can run the model, the page
    says that it cannot be used, and on the card it is back with its times."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser or sys.platform != "linux":
        return print("no browser here, or no video to change: the page was not opened")
    box = lambda name, *parts: struct.pack(">I4s", 8 + sum(map(len, parts)), name) + b"".join(parts)
    numbers = lambda *all: struct.pack(f">{len(all)}I", *all)
    # 60 frames of H.265 at 30 a second, which this browser cannot decode: the page reads the length from the file.
    tables = lambda frames: box(b"stbl", box(b"stsd", numbers(0, 1, 86), b"hvc1"), box(b"stsz", numbers(0, 0, frames)))
    clip = lambda frames: box(b"ftyp", b"isom") + box(b"moov", box(b"mvhd", numbers(0, 0, 0, 30, frames)), box(
        b"trak", box(b"tkhd", numbers(0, 0, 0, 1, 0, frames, *[0] * 13, 1920 << 16, 1080 << 16)),
        box(b"mdia", box(b"mdhd", numbers(0, 0, 0, 30, frames)), box(b"minf", box(b"vmhd", numbers(0)), tables(frames)))))
    drop = lambda frames: f"""(data => (data.items.add(new File([Uint8Array.from(atob("{base64.b64encode(clip(frames)).decode()}"), c => c.charCodeAt(0))],
        "my clip.mp4", {{type: "video/mp4"}})), document.querySelector("#create").dispatchEvent(new DragEvent("drop", {{bubbles: true, cancelable: true, dataTransfer: data}})), true))(new DataTransfer())"""
    change = lambda field, value: f"""(el => el && (el.value = "{value}", el.value === "{value}") && (["input", "change"].forEach(type =>
        el.dispatchEvent(new Event(type, {{bubbles: true}}))), true))(document.querySelector('{field}'))"""
    generate = """(box => (box.value = "a kite", box.dispatchEvent(new Event("input", {bubbles: true})), document.querySelector('#go[data-act=create]').click(), true))(document.querySelector("#text"))"""
    place, times = "!!document.querySelector('#refs [data-ref=video]')", "[...document.querySelectorAll('#voices input[type=number][data-param^=retake]')].map(x => x.value).join()"
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#video") as until:
        until(place)
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        until(change("#fields [data-precision=ltx]", "q8_0"))
        until("!" + place)  # only the processor runs this one
        until(change("#fields [data-precision=ltx]", "card"))
        until(place)
        until(drop(90))
        until("document.querySelector('#alert').textContent.includes('last 2.4 seconds')")
        until(drop(60))
        until(f"{times} === '0,2'")
        until("document.querySelector('#text').placeholder.startsWith('For example: A red sailboat')")
        until(change("#f-retake_start_time", "0.7"))
        until(change("#f-retake_end_time", "1.6"))
        until(change("#fields [data-run-on=ltx]", "cpu"))
        until("document.querySelector('#refs .shot.off') && document.querySelector('#refs').textContent.includes('my clip.mp4 cannot be used')")
        assert until(f"[{times}]") == [""], "the times of a video that is not used are still shown"
        until("document.querySelector('#text').placeholder === 'Describe the scene and how it moves'")
        until(generate)
        until("document.querySelector('#alert').textContent.includes('my clip.mp4 cannot be used')")
        assert until("[window.sent ?? null]") == [None], "a request went out without the video"
        until(change("#fields [data-run-on=ltx]", ""))
        until(f"{times} === '0.7,1.6' && !document.querySelector('#refs .shot.off')")
        until("(document.querySelector('#f-retake_audio').click(), true)")
        until("(document.querySelector('#f-retake_keep_source').click(), true)")
        until(generate)
        sent = json.loads(until("window.sent"))
        assert base64.b64decode(sent["inputs"]["video"]) == clip(60), sent["inputs"].keys()
        assert (sent["model"], sent["params"]["retake_start_time"], sent["params"]["retake_end_time"]) == ("ltx:card", .7, 1.6), sent
        assert (sent["params"].get("retake_video"), sent["params"]["retake_audio"], sent["params"]["retake_keep_source"]) == (None, False, False), sent


def page_precision(router):
    """Every screen offers the precisions beside the model, with what each downloads and whether it fits. The warning
    switches to the one that it names, and the Download button follows. It all stays on a narrow phone."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#speech") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 360, "height": 800, "deviceScaleFactor": 1, "mobile": True})
        for screen, model in (("speech", VOICE), ("transcribe", "whisper"), ("images", "flux"), ("video", "ltx")):
            list_, download = f"document.querySelector('#p-{model}')", "document.querySelector('#go[data-act=pull-go]')?.textContent"
            until(f"(location.hash = '{screen}', {list_}?.dataset.precision === '{model}')")
            small, usual = sorted(until(f"[...{list_}.options].map(x => x.textContent)"))
            assert re.fullmatch(r"q8_0, [\d.]+ [GM]B, too large", usual) and re.fullmatch(r"q4_k, 1 MB, fits", small), (usual, small)
            assert "1 MB" not in until(download)
            assert until("document.querySelector('#use-precision')?.textContent") == "Use q4_k"
            until("(document.querySelector('#use-precision').click(), true)")
            until(f"{list_}.value === 'q4_k' && document.activeElement.id === 'c-model' && !document.querySelector('#use-precision')")
            assert "1 MB" in until(download)
            assert until(f"(box => box.left >= 0 && box.right <= 360)({list_}.getBoundingClientRect()) && document.documentElement.scrollWidth <= 360"), screen
            until(f"(list => (list.value = 'q8_0', list.dispatchEvent(new Event('change', {{bubbles: true}})), true))({list_})")
            until(f"!!document.querySelector('#use-precision') && !{download}.includes('1 MB')")


def saved_picture(**made):
    """A PNG of one point as the page saves it, with the model, the prompt and the settings that made it."""
    chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 2, 0, 0, 0)) + chunk(b"iTXt", b"multimodal\0\0\0\0\0" + json.dumps(made).encode())
            + chunk(b"IDAT", zlib.compress(b"\0\xff\0\0")) + chunk(b"IEND", b""))


def page_media_settings(router):
    """A picture or video setting that cannot act now is greyed out and says what it needs, and the request leaves it out."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")

    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        def pick(model):
            until("(button => button && (button.click(), true))(document.querySelector('#c-model'))")
            until(f"""(button => button && (button.click(), true))(document.querySelector('#menu [data-pick="{model}"]'))""")
            until(f"JSON.stringify(localStorage).includes('{model}') && !!document.querySelector('#f-seed')")

        def fill(name, text):
            until(f"""(el => el && !el.disabled && (el.focus(), el.value = {json.dumps(text)},
                      ["input", "change"].forEach(type => el.dispatchEvent(new Event(type, {{bubbles: true}}))), true))(document.querySelector("#f-{name}"))""")

        def waits(**reasons):  # greyed out with these words; "" is a setting that can act
            for name, reason in reasons.items():
                until(f"""(el => el && el.disabled === {json.dumps(bool(reason))} && Number(getComputedStyle(el.closest("label")).opacity) {"<" if reason else "==="} 1 &&
                          (document.querySelector("#needs-{name}")?.textContent ?? "") === {json.dumps(reason)} &&
                          el.getAttribute("aria-describedby") === {json.dumps(f"needs-{name}" if reason else None)})(document.querySelector("#f-{name}"))""")

        def ask():
            until("""(box => (window.sent = null, box.value = "a kite", box.dispatchEvent(new Event("input", {bubbles: true})),
                      document.querySelector("#go[data-act=create]").click(), true))(document.querySelector("#text"))""")
            return json.loads(until("window.sent"))["params"]

        def add(count, model="z-image-turbo", **settings):
            made = base64.b64encode(saved_picture(model=model, prompt="a teapot", settings={"seed": 7, "steps": 5, **settings})).decode()
            until(f"""((input, bytes) => input && (Array.from({{length: {count}}}, (_, i) => bytes.items.add(new File([Uint8Array.from(atob("{made}"), c => c.charCodeAt(0))], i + ".png", {{type: "image/png"}}))),
                      input.files = bytes.files, input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(document.querySelector("#refs [data-ref=image]"), new DataTransfer())""")

        until("!!document.querySelector('#f-seed')")
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        until("(document.querySelector('#settings').open = true)")
        pick("qwen-image-2.1-turbo")
        waits(guidance_scale="Needs text under Leave out.", negative_prompt="", output_resolution="Needs a picture.")
        fill("negative_prompt", "text")
        waits(guidance_scale="")
        until("!document.querySelector('#f-negative_prompt').disabled && document.querySelector('#needs-negative_prompt').textContent === 'Needs Guidance above 1.'")
        assert "negative_prompt" not in ask()
        fill("guidance_scale", "4")
        waits(guidance_scale="", negative_prompt="")
        assert until("document.activeElement.id") == "f-guidance_scale"
        params = ask()
        assert (params["negative_prompt"], params["guidance_scale"]) == ("text", 4), params
        width = until("document.querySelector('#f-width').value")
        fill("width", "")
        until(f"document.querySelector('#f-width').value === '{width}'")
        waits(output_resolution="Needs a picture.")  # it is no second way to choose the size
        assert until("['width', 'height', 'output_resolution'].map(name => document.querySelector('#f-' + name).max)") == ["1024"] * 3  # on this processor
        until("(button => button && (button.click(), true))(document.querySelector('#s-Wide'))")
        until("document.querySelector('#s-Wide').ariaPressed === 'true'")
        assert until("Math.max(...[...document.querySelectorAll('#size option')].flatMap(size => size.value.split(' x ').map(Number)))") == 1024

        def sides(shown):  # the fields show this size, and it is the one that is sent
            until(f"['width', 'height'].map(name => document.querySelector('#f-' + name).value).join(' x ') === '{shown}'")
            params = ask()
            assert f"{params['width']} x {params['height']}" == shown, (params, shown)

        def larger():  # the settings of a picture that an NVIDIA card made: the size waits for such a card
            add(1, "qwen-image-2.1-turbo", width=1536, height=1536)
            until("(button => button && (button.click(), true))(document.querySelector('#use-settings-0'))")
            until("!document.querySelector('#refs img, #refs .chip') && document.querySelector('#f-steps')?.value === '5'")
            sides(f"{width} x {width}")

        larger()
        fill("width", "768")  # one side typed: the other is the one that its field shows
        sides(f"768 x {width}")
        fill("height", "640")
        sides("768 x 640")
        larger()
        fill("height", "640")
        sides(f"{width} x 640")
        until("(square => (square.focus(), square.click(), true))(document.querySelector('#s-Square'))")  # and a shape afterwards sets both
        until("document.querySelector('#s-Square').ariaPressed === 'true'")
        size = until("['width', 'height'].map(name => document.querySelector('#f-' + name).value).join(' x ')")
        assert len(set(size.split(" x "))) == 1, size
        sides(size)
        fill("width", "1536")  # above the limit here: the nearest that fits
        sides(f"1024 x {size.split(' x ')[1]}")
        pick("z-image-turbo")
        waits(strength="Needs a picture.", **dict.fromkeys(("negative_prompt", "cfg_normalization", "cfg_truncation"), "Needs Guidance above 0."))
        fill("guidance_scale", "2")
        waits(negative_prompt="", cfg_normalization="", cfg_truncation="")
        pick("flux-2-klein-4b")
        waits(strength="Needs a mask.")
        add(12)
        until("document.querySelectorAll('#refs img').length === 10 && document.body.innerText.includes('This model takes up to 10 pictures.')")
        until("(document.querySelector('#use-settings-1').click(), true)")  # the picture beside the button leaves
        until("(names => names.length === 9 && names[0] === '0.png' && names[1] === '2.png')([...document.querySelectorAll('#refs img')].map(image => image.alt))")
        pick("flux-2-klein-4b")
        until("(button => !button || void button.click())(document.querySelector('#refs [data-unref]'))")
        until("(box => (box.value = '', box.dispatchEvent(new Event('input', {bubbles: true}))))(document.querySelector('#text'))")
        add(1)  # a picture that was made here is one to work from, also with an empty box
        until("document.querySelectorAll('#refs img').length === 1 && document.querySelector('#text').value === ''")
        waits(strength="Needs a mask.")
        until("(document.querySelector('#use-settings-0').click(), true)")
        until("document.querySelector('#text').value === 'a teapot' && document.querySelector('#f-steps')?.value === '5' && !document.querySelector('#refs img, #refs .chip')")
        waits(strength="Needs a picture.")  # its model
        add(1)
        waits(strength="")
        until("(document.querySelector('#refs [data-unref]').click(), true)")
        pick("ideogram-4.6-dev")
        waits(snapback="Needs a picture.")
        assert until("document.querySelector('#f-std').value") == "2.25"
        until("location.hash = 'video'")
        pick("ltx-2.5-dev")
        waits(strength="Needs a first or last frame.", audio_start_time="Needs a sound.", negative="")
        fill("guidance", "1")
        waits(negative="Needs Guidance above 1.")
        fill("guidance", "0.5")
        waits(negative="")
        fill("guidance", "1")
        assert not {"strength", "audio_start_time", "negative"} & set(ask())

        def drag(frames, shown):  # Length: any the model makes, in seconds
            until(f"""(el => (el.value = {frames}, ["input", "change"].forEach(type => el.dispatchEvent(new Event(type, {{bubbles: true}}))),
                      el.parentNode.querySelector("output").textContent === "{shown}" && el.getAttribute("aria-valuetext") === "{shown}"))(document.querySelector("#frames"))""")

        assert until("document.querySelector('#frames').max") == "465"  # of 768 x 448: 160 million pixels in all
        drag(95, "4.0 seconds")
        assert ask()["frames"] == 97
        fill("fps", "12")
        until("document.querySelector('#frames').parentNode.innerText.includes('8.1 seconds')")
        fill("fps", "")
        until("document.querySelector('#frames').parentNode.innerText.includes('4.0 seconds')")
        pick("wan2.2-ti2v-5b")
        drag(100, "4.2 seconds")
        assert ask()["frames"] == 101
        for side in ("width", "height"):
            fill(side, "640")
        until("document.querySelector('#frames').max === '389'")  # one frame and steps of 4; steps of 8 would end at 385
        note = "An H.264 video of this width can be up to {} high."
        waits(height="")
        for width, height, fits in ((4096, 4096, 2304), (3072, 4096, 3072), (2304, 4096, 4096)):
            fill("width", str(width))
            fill("height", str(height))
            until(f"document.querySelector('#f-height').value === '{fits}' && !document.querySelector('#f-height').disabled")
            until(f"(document.querySelector('#needs-height')?.textContent ?? '') === '{note.format(fits) if fits < 4096 else ''}'")
            params = ask()
            assert (params["width"], params["height"]) == (width, fits), params
        fill("width", "4096")  # the height that was there gives way
        until("document.querySelector('#f-height').value === '2304' && document.querySelector('#size').value === '4096 x 2304'")


def page_boxes(router):
    """Things with a place in the picture: add, name, move and delete them, and the request holds the engine's boxes."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")

    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        def type_in(box, text):
            until(f"""(el => el && (el.focus(), el.value = {json.dumps(text)}, el.dispatchEvent(new Event("input", {{bubbles: true}})), true))(document.querySelector("#{box}"))""")

        until("!!document.querySelector('#f-seed')")
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        until("(document.querySelector('#settings').open = true)")
        until("(button => button && (button.click(), true))(document.querySelector('#c-model'))")
        until("""(button => button && (button.click(), true))(document.querySelector('#menu [data-pick="flux-3-image-klein"]'))""")
        for name in ("red kite", '<b>"tree"</b>', ""):
            until("(button => button && (button.click(), true))(document.querySelector('#box-add'))")
            row = until("document.activeElement.id")
            assert row.startswith("box-") and until("!document.querySelector('.places b')"), row
            type_in(row, name)
        assert until("[...document.querySelectorAll('[id]')].every((el, i, all) => all.findIndex(other => other.id === el.id) === i)")
        def side(name, percent, shown=None):  # by the word that a person reads; the field then shows what is sent
            until(f"""(label => (label.lastElementChild.value = {json.dumps(percent)}, ["input", "change"].forEach(type => label.lastElementChild.dispatchEvent(new Event(type, {{bubbles: true}}))), true))
                ([...document.querySelectorAll(".place:has(#box-0) label")].find(label => label.firstChild.textContent === "{name}"))""")
            assert until(f"""[...document.querySelectorAll(".place:has(#box-0) label")].find(label => label.firstChild.textContent === "{name}").lastElementChild.value""") == (shown or percent)

        def generate():
            until("""(box => (box.value = "a field", box.dispatchEvent(new Event("input", {bubbles: true})), document.querySelector("#go[data-act=create]").click(), true))(document.querySelector("#text"))""")

        for name, percent in (("Left", "10"), ("Top", "20"), ("Right", "40"), ("Bottom", "50")):
            side(name, percent)
        side("Right", "140", "100")
        side("Right", "", "100")
        side("Right", "10")
        assert until("document.querySelector('#box-1').value") == '<b>"tree"</b>'
        until("""document.querySelector('.place').ariaLabel === 'red kite' && document.querySelector('.place button').ariaLabel === 'Remove red kite'""")
        until("""(button => (button.click(), document.activeElement.id === "box-add"))(document.querySelector('[data-act="box-delete"][data-row="1"]'))""")
        until("document.querySelectorAll('.place').length === 2 && document.querySelector('#box-0').value === 'red kite'")
        generate()  # Right is where Left is
        until("document.activeElement.id === 'box-0-3' && document.body.innerText.includes('Red kite needs a width and a height.')")
        until("document.querySelector('.place:has(#box-0-3) + .beside')?.textContent.includes('needs a width and a height.')")
        side("Right", "40")
        until("!document.querySelector('.beside')")
        generate()  # and one has no words
        until("document.activeElement.id === 'box-1' && document.body.innerText.includes('One thing in the list has no words.') && !window.sent")
        until("""(button => (button.click(), true))(document.querySelector('[data-act="box-delete"][data-row="1"]'))""")
        generate()
        assert json.loads(until("window.sent"))["params"]["boxes"] == [{"bbox": [.2, .1, .5, .4], "desc": "red kite"}]


def page_draw(router):
    """Things are drawn on the picture, moved and resized there, with a mouse, a finger and a pen; the fields and the request follow."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")

    made = base64.b64encode(saved_picture(model="flux-3-image-klein", prompt="follow", settings={"seed": 7})).decode()
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        def drag(*spots, by="mouse", between=None, end="touchEnd"):  # percent of the picture, from the left and the top
            left, top, width, height = json.loads(until("""(el => el && (el.scrollIntoView({block: "center"}), (r => JSON.stringify([r.left, r.top, r.width, r.height]))(el.getBoundingClientRect())))(document.querySelector("#draw"))"""))
            spots = [(left + x * width / 100, top + y * height / 100) for x, y in spots]
            for n, (x, y) in enumerate([*spots, spots[-1]]):
                kind = 0 if n == 0 else 2 if n == len(spots) else 1
                if n == len(spots) and between:
                    between()
                if by == "finger":
                    until.send("Input.dispatchTouchEvent", {"type": ("touchStart", "touchMove", end)[kind], "touchPoints": [] if kind == 2 else [{"x": x, "y": y}]})
                else:
                    until.send("Input.dispatchMouseEvent", {"type": ("mousePressed", "mouseMoved", "mouseReleased")[kind], "x": x, "y": y, "pointerType": by,
                                                            "button": "left", "buttons": 0 if kind == 2 else 1, "clickCount": 1})

        def sides(i, *percent):  # left, top, right and bottom, in the fields and on the picture
            until(f"""(want => [1, 0, 3, 2].every((side, n) => Math.abs(document.querySelector("#box-{i}-" + side)?.value - want[n]) <= 1) &&
                      ((mark, all) => [mark.left - all.left, mark.top - all.top, mark.right - all.left, mark.bottom - all.top].every((at, n) => Math.abs(100 * at / (n % 2 ? all.height : all.width) - want[n]) <= 1))
                      (document.querySelector('#draw [data-mark="{i}"]').getBoundingClientRect(), document.querySelector("#draw").getBoundingClientRect()))({json.dumps(percent)})""")

        def generate(words):
            until(f"""(box => (box.value = {json.dumps(words)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), document.querySelector("#go[data-act=create]").click(), true))(document.querySelector("#text"))""")

        until("!!document.querySelector('#f-seed') && (document.querySelector('#settings').open = true)")
        until("(button => button && (button.click(), true))(document.querySelector('#c-model'))")
        until("""(button => button && (button.click(), true))(document.querySelector('#menu [data-pick="flux-3-image-klein"]'))""")
        until("(button => button && (button.click(), true))(document.querySelector('#s-Wide'))")
        shaped = lambda: until("""(({width, height}) => Math.abs(width / height - document.querySelector("#f-width").value / document.querySelector("#f-height").value) < .02)(document.querySelector("#draw").getBoundingClientRect())""")
        assert until("String(!!document.querySelector('#box-add') && !document.querySelector('#draw'))") == "true", "a picture to draw on without a thing"
        until("(button => (button.click(), document.activeElement.id === 'box-0'))(document.querySelector('#box-add'))")
        until.press("red kite")
        shaped()
        for width in ("256", "672"):
            until(f"""(el => (el.value = "{width}", ["input", "change"].forEach(type => el.dispatchEvent(new Event(type, {{bubbles: true}}))), true))(document.querySelector("#f-width"))""")
            shaped()
        until("document.querySelector('#draw [data-mark=\"0\"] span').textContent === 'red kite'")
        sides(0, 25, 25, 75, 75)
        drag((5, 5), (10, 10), (20, 20))  # beside it, a new one
        until("document.activeElement.id === 'box-1'")
        sides(1, 5, 5, 20, 20)
        until("""(button => (button.click(), true))(document.querySelector('[data-act="box-delete"][data-row="1"]'))""")
        drag((74.5, 74), (54.5, 64))
        drag((40, 45), (25, 40))
        sides(0, 10, 20, 40, 60)
        drag((50, 50), (50.2, 50.2))  # no drag, so nothing new
        until("document.querySelectorAll('.place').length === 1 && document.querySelectorAll('#draw [data-mark]').length === 1")
        drag((25, 40), (45, 50))
        sides(0, 30, 30, 60, 70)
        drag((45, 50), (200, 50))  # as far as the edge
        sides(0, 70, 30, 100, 70)
        drag((99.5, 69), (89.5, 89))  # its corner
        sides(0, 70, 30, 90, 90)

        # A picture that is ready in the middle of a drag draws the settings anew, and the drag goes on.
        generate("follow")
        def ready():
            (router.state / "events").write_text(json.dumps({"b64_json": made}) + "\n")
            until("!!document.querySelector('#stage img')")
            until("(window.old = document.querySelector('#draw'), true)")
        until("!!document.querySelector('#stage [role=status]') && (window.before = document.querySelector('#draw'), true)")
        drag((80, 60), (60, 60), (30, 50), between=ready)
        assert until("String(window.before !== window.old)") == "true", "the settings were not drawn anew"
        sides(0, 20, 20, 40, 80)

        until.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        until.send("Emulation.setTouchEmulationEnabled", {"enabled": True})
        # A swipe up or down beside the things scrolls the page; one to the side draws.
        top = "Math.round(document.querySelector('#draw').getBoundingClientRect().top)"
        until(f"(document.activeElement.blur(), document.querySelector('#draw').scrollIntoView({{block: 'center'}}), window.from = {top}, true)")
        drag((8, 95), (8, 60), (9, 20), (9, -40), (9, -80), by="finger")
        until(f"window.from - {top} > 60")
        until(f"window.last === (window.last = {top})")  # it glides on for a moment
        assert until("String([document.querySelectorAll('#draw [data-mark]').length, document.querySelectorAll('.place').length, document.activeElement.tagName])") == "1,1,BODY"
        drag((60, 10), (80, 30), (90, 50), by="finger")
        until("document.activeElement.id === 'box-1'")
        sides(1, 60, 10, 90, 50)
        until.press("cow")
        drag((75, 30), (75, 60), by="finger")
        sides(1, 60, 40, 90, 80)
        drag((75, 60), (20, 20), by="finger", end="touchCancel")  # the system took the finger away
        sides(1, 60, 40, 90, 80)
        drag((75, 60), (70, 60), by="pen")
        sides(1, 55, 40, 85, 80)
        drag((70, 60), (-10, -10), by="finger")
        drag((29.5, 39), (110, 110), by="finger")
        sides(1, 0, 0, 100, 100)
        # The side menu and the note lie over the things.
        over = """(name => { const all = document.querySelector("#draw").getBoundingClientRect(), one = document.querySelector(name).getBoundingClientRect();
            const [x, y] = [(Math.max(all.left, one.left) + Math.min(all.right, one.right)) / 2, (Math.max(all.top, one.top) + Math.min(all.bottom, one.bottom)) / 2];
            return x > one.left && x < one.right && y > one.top && y < one.bottom && !!document.elementFromPoint(x, y)?.closest(name); })"""
        until("(document.querySelector('#draw').scrollIntoView({block: 'center'}), document.querySelector('#side').click(), true)")
        until(over + "('#sidebar')")
        until("(document.querySelector('#close-side').click(), true)")
        until("""(note => (note.textContent = "Copied", note.style.top = document.querySelector("#draw").getBoundingClientRect().top + 40 + "px", note.style.bottom = "auto", true))(document.querySelector("#note"))""")
        until(over + "('#note')")
        until("""(note => (note.textContent = "", note.removeAttribute("style"), true))(document.querySelector("#note"))""")
        drag((30, 40), by="pen")  # a tap goes to its words, also when it lies on a larger thing
        until("document.activeElement.id === 'box-0'")
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        generate("a field")
        boxes = json.loads(until("window.sent"))["params"]["boxes"]
        assert [box["desc"] for box in boxes] == ["red kite", "cow"], boxes
        assert all(abs(side - want) <= .011 for box, sides in zip(boxes, ([.2, .2, .8, .4], [0, 0, 1, 1])) for side, want in zip(box["bbox"], sides)), boxes


def page_steps(router):
    """What a picture waits for: the load, then the prompt, then each step from its start, with a clock that runs."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")

    def says(words):  # and again a second later, with another time
        shown = until(f"""(text => /^{words}, \\d+:\\d\\d$/.test(text) && text)(document.querySelector("#stage [role=status]")?.textContent ?? "")""")
        until(f"""(text => /^{words}, \\d+:\\d\\d$/.test(text) && text !== {json.dumps(shown)})(document.querySelector("#stage [role=status]").textContent)""")

    def event(**fields):  # a whole line at once
        with (router.state / "events").open("a") as events:
            events.write(json.dumps(fields) + "\n")

    made = base64.b64encode(saved_picture(model="z-image-turbo", prompt="follow", settings={"seed": 7})).decode()
    (router.state / "hold-start").touch()
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        until("!!document.querySelector('#f-seed') && (button => button && (button.click(), true))(document.querySelector('#c-model'))")
        until("""(button => button && (button.click(), true))(document.querySelector('#menu [data-pick="z-image-turbo"]'))""")
        for load in (True, False):
            until("""(box => !!document.querySelector("#go[data-act=create]") && (box.value = "follow", box.dispatchEvent(new Event("input", {bubbles: true})),
                      document.querySelector("#go[data-act=create]").click(), true))(document.querySelector("#text"))""")
            if load:
                says("Loading the model")
                (router.state / "hold-start").unlink()
            says("Reading the prompt")
            for step in range(3):
                event(step=step, steps=2)
                says(("Step 1 of 2", "Step 2 of 2", "Finishing")[step])
            event(b64_json=made)
            until("!!document.querySelector('#stage img')")
            (router.state / "events").unlink()


def page_same_request(router):
    """The page and the command that it shows send the same request, for every picture and video model: as it opens, with
    every number emptied, with a square picture and defaults of other hardware, and with every setting changed and every file."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")

    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    square = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 64, 64, 8, 2, 0, 0, 0))
              + chunk(b"IDAT", zlib.compress((b"\0" + b"\x40\x80\xc0" * 64) * 64)) + chunk(b"IEND", b""))
    folder = router.state / "commands"
    folder.mkdir()
    for name in ("image-1.png", "end_image-1.png", "mask-1.png"):
        (folder / name).write_bytes(square)
    (folder / "sound.wav").write_bytes(short_sound())
    (router.state / "events").write_text(json.dumps({"b64_json": base64.b64encode(square).decode()}) + "\n")
    # The runner may still be writing the last line: what has no line end yet is not a request.
    bodies = lambda: [json.loads(line) for line in (router.state / "bodies").read_text().split("\n")[:-1]] if (router.state / "bodies").exists() else []

    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        click = lambda selector: until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def put(name, value=None):  # a setting; without a value it becomes another one than it is
            until(f"""(el => !el || el.disabled || ((value => {{
                      if (el.type === "checkbox") return el.click();
                      if (el.tagName === "SELECT") el.selectedIndex = (el.selectedIndex + 1) % el.length;
                      else if (el.type === "text") el.value = el.id === "f-sigmas" ? "1, 0.5" : "text";
                      else el.value = value ?? Number(el.min || 0) + 2 * (Number(el.step) || 1);
                      ["input", "change"].forEach(type => el.dispatchEvent(new Event(type, {{bubbles: true}})));
                  }})({json.dumps(value)}), true))(document.querySelector("#{name if name == "frames" else f"f-{name}"}"))""")

        def add(role):
            data, name, kind = (short_sound(), "sound.wav", "audio/wav") if role == "audio" else (square, "kite.png", "image/png")
            until(f"""((input, files) => input && !input.disabled && (files.items.add(new File([Uint8Array.from(atob("{base64.b64encode(data).decode()}"), c => c.charCodeAt(0))], "{name}", {{type: "{kind}"}})),
                      input.files = files.files, input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(document.querySelector("#refs [data-ref={role}]"), new DataTransfer())""")
            until(f"!!document.querySelector('#refs [data-unref^={role}]')")

        until("!!document.querySelector('#f-seed') && (document.querySelector('#settings').open = true)")
        for model in (*PREVIEW_MODELS, "ideogram-4.6-dev", "minimax-h3-image", *PREVIEW_VIDEOS):
            manifest = json.loads((router.catalog / f"{model}.json").read_text(encoding="utf-8"))
            params = manifest["params"]
            if model == PREVIEW_VIDEOS[0]:
                until("(location.hash = 'video', !!document.querySelector('#f-frames, #frames'))")
            until("(button => !button || void button.click())(document.querySelector('#refs [data-unref]'))")
            click("#c-model")
            click(f'#menu [data-pick="{model}"]')
            until(f"JSON.stringify(localStorage).includes('{model}') && !!document.querySelector('#f-seed')")

            def meant(body):  # without how the answer comes, and without what the engine does anyway
                files = {input.get("server", role) for role, input in manifest["inputs"].items() if role != "prompt"}
                out = {key: value if key not in files else len(value) if isinstance(value, list) else 1
                       for key, value in body.items() if key not in ("stream", "response_format")}
                for param in params.values():
                    usual = {**param, **param.get("$backend", {}).get("cpu", {})}.get("default")
                    if param["server"] not in ("width", "height") and out.get(param["server"]) == usual:
                        out.pop(param["server"], None)
                return out

            for step in ("as it opens", "emptied", "a picture", "changed"):
                if step == "a picture":
                    add("image")
                for role in ("end_image", "mask", "audio") if step == "changed" else ():
                    if role in manifest["inputs"]:
                        add(role)
                for name, param in params.items():
                    number = param["type"] in ("int", "float")
                    if step == "changed" and name == "boxes":
                        click("#box-add")
                        until("""(el => el && (el.value = 'a “red” kite', el.dispatchEvent(new Event("input", {bubbles: true})), true))(document.querySelector("#box-0"))""")
                    elif step == "changed":
                        put(name)
                    elif step == "emptied" and number and name != "frames":
                        put(name, "")
                    elif step == "a picture" and any("default" in own for own in param.get("$backend", {}).values()):
                        put(name, param["default"])
                    elif step == "a picture" and name == "output_resolution":
                        put(name, 512)
                before = len(bodies())
                until("""(box => (box.value = "follow", box.dispatchEvent(new Event("input", {bubbles: true})), document.querySelector("#go[data-act=create]:enabled")?.click(), true))(document.querySelector("#text"))""")
                deadline = time.monotonic() + 20
                while len(bodies()) == before and time.monotonic() < deadline:
                    time.sleep(.02)
                assert len(bodies()) == before + 1, (model, step, until("document.body.innerText"))
                click('#stage [data-tool="code"], [data-tool="code"]')
                command = until("document.querySelector('#menu .cmd pre')?.textContent")
                click('[data-tool="code"]')
                if step == "changed" and "boxes" in params:  # another thing now is none of the picture that is made
                    click("#box-add")
                    click('[data-tool="code"]')
                    assert until("document.querySelector('#menu .cmd pre')?.textContent") == command
                    click('[data-tool="code"]')
                    until("document.querySelectorAll('.place').length === 2")
                    click('[data-tool="edit"]')
                    until("document.querySelectorAll('.place').length === 1")
                done = subprocess.run(["bash", "-c", 'multimodal() { "$CLI" "$@"; }\n' + command], cwd=folder, capture_output=True, text=True,
                                      timeout=30, env={**router.start["env"], "CLI": str(router.cli)})
                assert len(bodies()) == before + 2, (model, step, command, done.stderr)
                page, terminal = map(meant, bodies()[-2:])
                assert page == terminal, (model, step, command, {key: (page.get(key), terminal.get(key)) for key in {**page, **terminal} if page.get(key) != terminal.get(key)})
                print(model, step, command)


def page_typing(router):
    """A picture that gets ready while a person types leaves the field alone: its text, its cursor and its selection."""
    made = base64.b64encode(saved_picture(model="flux-3-image-klein", prompt="follow", settings={"seed": 7})).decode()
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    for name, opened, browser in (("Chromium", in_browser, chrome), ("Firefox", in_firefox, shutil.which("firefox"))):
        if not browser:
            print(f"no browser here: the page was not opened in {name}")
            continue
        with opened(browser, f"http://127.0.0.1:{router.port}/#images") as until:
            def meanwhile(typed, then, wanted, field, select=None):  # a picture gets ready between the two
                until("""(box => (box.value = "follow", box.dispatchEvent(new Event("input", {bubbles: true})),
                          document.querySelector("#go[data-act=create]").click(), true))(document.querySelector("#text"))""")
                until("!!document.querySelector('#stage [role=status]')")
                until(f"(el => (el.focus(), el.select(), document.activeElement === el))(document.querySelector('{field}'))")
                until.press(typed)
                if select:
                    until(f"(document.activeElement.setSelectionRange({select[0]}, {select[1]}), true)")
                with (router.state / "events").open("a") as events:
                    events.write(json.dumps({"b64_json": made}) + "\n")
                until("!document.querySelector('#stage [role=status]') && !!document.querySelector('#stage img')")
                (router.state / "events").unlink()
                until.press(then)
                assert (value := until(f"document.querySelector('{field}').value")) == wanted, (name, field, value)

            until("!!document.querySelector('#f-seed') && (button => button && (button.click(), true))(document.querySelector('#c-model'))")
            until("""(button => button && (button.click(), true))(document.querySelector('#menu [data-pick="flux-3-image-klein"]'))""")
            until("document.querySelector('#settings').open = true")
            until("(button => button && (button.click(), true))(document.querySelector('#box-add'))")
            until("document.activeElement.id === 'box-0'")
            until.press("a tree")
            meanwhile("half a na", "me", "half a name", "#box-0")
            meanwhile("half a name", "whole", "whole a name", "#box-0", select=(0, 4))
            meanwhile("1", "2", "12", "#f-steps")
            meanwhile("50", "0\t", "100", "#f-steps")  # on leaving it moves to the most that the model takes
            meanwhile("5", "12\t", "512", "#f-width")  # 5 alone would move to the least that it takes
            meanwhile("3", "5\t", "35", "#box-0-1")
            meanwhile("140", "\t", "100", "#box-0-3")
            meanwhile("\b", "30\t", "30", "#box-0-1")  # an emptied field stays empty until something is typed


def page_prepared(router):
    """Keep the other device's pack in the inventory without offering to run it here."""
    def check(prepared):
        voice = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
        assert voice["pulled_precisions"] == ["q8_0"], voice
        assert voice["precisions"][0]["prepared"] is prepared, voice
        browser = shutil.which("google-chrome") or shutil.which("chromium")
        if browser:
            with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
                if prepared:
                    until("document.querySelector('#go')?.dataset.act === 'speak'")
                else:
                    until(f"document.querySelector('#alert')?.textContent.includes('multimodal pull {VOICE}:q8_0 --device cpu')")
                    until("!document.querySelector('#go')")
                until("location.hash = 'models'")
                row = f"""document.querySelector('#rows [data-ask="{VOICE}:q8_0"]')?.closest("li")"""
                text = until(f"{row}?.textContent")
                assert ("Use" in text) is prepared, text
                assert (f"multimodal pull {VOICE}:q8_0 --device cpu" in text) is not prepared, text

    pack = router.home / "converted" / VOICE / "q8_0" / "gpu.bin"
    pack.rename(pack.with_suffix(".away"))  # not converted anywhere: the list still has it, and the page says what to run
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser:
        with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
            until(f"document.querySelector('#alert')?.textContent.includes('multimodal pull {VOICE}:q8_0 --device cpu')")
            until("location.hash = 'models'")
            until(f"""(row => row?.querySelector('.picks').textContent.includes('needs conversion') &&
                     row.querySelector('.acts').textContent.includes('multimodal pull {VOICE}:q8_0 --device cpu'))(document.querySelector('#model-row-{VOICE}'))""")
    pack.with_suffix(".away").rename(pack)
    check(False)
    (router.home / "converted" / VOICE / "q8_0" / "cpu.bin").write_bytes(b"weights")
    check(True)


def earlier_pack(router):
    """A pack converted before its model's files were published runs, counts as downloaded and can be deleted."""
    def listed():
        voice = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
        entry = next(p for p in voice["precisions"] if p["id"] == "q8_0")
        return voice["pulled_precisions"], entry, (voice["default_precision"], voice["precision"])
    pulled, entry, taken = listed()
    assert taken == ("f32", "q8_0"), taken  # the model's name alone means it too
    assert pulled == ["q8_0"] and entry["missing_bytes"] == 0 < entry["download_bytes"], entry
    assert "needs_conversion" not in entry, entry
    speech(router)
    config = json.loads(next((router.home / "runners").glob(f"*{VOICE}*.json")).read_text())["models"][0]
    pack = router.home / "converted" / VOICE / "q8_0"
    assert Path(config["pack"]) == pack / "earlier.bin", config
    expect_ok(router.request("/v1/models/unload", {"model": VOICE}))
    expect_ok(router.send("DELETE", f"/v1/models/{VOICE}:q8_0"))
    pulled, entry, taken = listed()
    assert not pack.exists() and pulled == [] and taken == ("f32", "f32") and entry["missing_bytes"] == entry["download_bytes"], entry


def page_two_downloads(router):
    """A download goes on in sight, with its Cancel, when another precision of the model is chosen."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        until("""!!document.querySelector('#p-whisper option[value="q8_0"]:checked')""")
        click('#model-row-whisper [data-pull="whisper:q8_0"]')
        until("""document.querySelector('#model-row-whisper [data-cancel="whisper:q8_0"]') && document.querySelector('#models h2').innerText.toLowerCase() === 'downloading'""")
        until("(field => (field.value = 'whole', field.dispatchEvent(new Event('change', {bubbles: true})), true))(document.querySelector('#p-whisper'))")
        until("""document.querySelector('#p-whisper').value === 'whole' && !!document.querySelector('#model-row-whisper [data-pull="whisper:whole"]')""")
        assert until("document.querySelector('#model-row-whisper').closest('ul').previousElementSibling.innerText.toLowerCase()") == "downloading"
        assert until("document.querySelector('#model-row-whisper .load').innerText").startswith("q8_0")
        click('#model-row-whisper [data-cancel="whisper:q8_0"]')
        until("!document.querySelector('#model-row-whisper .load')")


def page_time(router):
    """The time of a recording stays inside its box on a narrow phone, also beside a long explanation and from right to left."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/?lang=ar#transcribe") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 360, "height": 740, "deviceScaleFactor": 1, "mobile": True})
        until("!document.querySelector('#recorder').hidden")
        until("""import('/ui/i18n.js').then(({t}) => {
            document.querySelector('#mic-help').textContent = t('Allow access if asked. Wait for Listening before you speak.');
            document.querySelector('#transcribe-time').textContent = '12:34';
            window.asked = true;
          }), true""")
        until("window.asked")
        short = until("(time => 1 + time.scrollWidth - time.clientWidth)(Object.assign(document.querySelector('#transcribe-time'), {style: 'display:block'}))")
        assert short == 1, f"{short - 1} px of the time are outside its place"


def page_player(router):
    """On the Models page the player is there while a sound plays or waits in the middle, and it can be closed."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def show(page):
            until(f"location.hash = '{page}'")
            until(f"document.querySelector('#models').hidden === {str(page != 'models').lower()}")

        shown = "document.querySelector('body > #player:not([hidden])')"
        until("!!document.querySelector('#go[data-act=speak]')")
        until("""(ask => (window.sound = new Uint8Array(44 + 640000), sound.set(%s), window.fetch = async (url, options) => /generate|speech/.test(url) && options?.method === "POST"
            ? new Response(sound, {headers: {"content-type": "audio/wav"}}) : ask(url, options), true))(window.fetch)""" % list(silence(20)[:44]))
        until("(stream => (stream.checked && stream.click(), !stream.checked))(document.querySelector('#stream'))")
        until("(box => (box.value = 'Twenty seconds.', box.dispatchEvent(new Event('input', {bubbles: true})), true))(document.querySelector('#text'))")
        click("#go[data-act=speak]")
        until("document.querySelector('#go[data-act=speak]') && !!document.querySelector('#tool-bin')")
        show("models")
        until(f"!{shown}")
        show("create")
        until.send("Runtime.evaluate", {"expression": "document.querySelector('#tool-play').click()", "userGesture": True})  # a browser starts no sound by itself
        until("!document.querySelector('#player time').textContent.startsWith('0:00 ')")
        show("models")
        until(f"!!{shown}")
        assert until("document.querySelectorAll('#player .tools button').length") == 1
        click("#tool-play")
        until("document.querySelector('#tool-play').getAttribute('aria-label') === 'Play'")
        assert until(f"!!{shown}"), "a sound that waits in the middle has lost its player"
        until.send("Emulation.setDeviceMetricsOverride", {"width": 740, "height": 360, "deviceScaleFactor": 1, "mobile": True})
        assert until(f"{shown}.offsetHeight") < 72, "the player takes more than one row of a low screen"
        click("#tool-close")
        until(f"!{shown}")
        show("create")
        until("document.querySelector('#player time').textContent.startsWith('0:00 ')")


def page_upscaling(router):
    """Upscaling has no screen of its own: every picture and video result has an Upscale button, and Upscale a file takes
    your own on Images and Video. Earlier results stay, and a link to the old screen lands on Images."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    picture = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#upscale") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && !el.hidden && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def shows(page, tiles):
            until(f"location.hash === '#{page}' && document.querySelector('.head h1').textContent === '{page.split('/')[0].title()}'")
            until(f"document.querySelectorAll('#tiles li').length === {tiles} && !document.querySelector('#tiles progress')")
            upscaling = page.endswith("/upscale")
            until(f"document.querySelector('#text').hidden === {str(upscaling).lower()} && document.querySelector('#upscale-add').hidden === {str(upscaling).lower()}")
            assert until(f"document.querySelector('#upscale-back').hidden === {str(not upscaling).lower()}")

        def add(*files):
            added = "".join(f"data.items.add(new File([atob({json.dumps(picture)})], {json.dumps(name)}, {{type: {json.dumps(kind)}}})), " for name, kind in files)
            until(f"""(input => input && (data => ({added}input.files = data.files,
                      input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector("#upscale-files"))""")

        def files():
            return until("[...document.querySelectorAll('#refs [data-unref]')].map(button => button.getAttribute('aria-label'))")

        shows("images/upscale", 0)
        assert until("!document.querySelector('#at-upscale, #to-upscale') && !!document.querySelector('#refs input[data-ref=image]')")
        until(f"""(ask => (window.sent = [], window.fetch = async (url, options) => /\\/upscale$/.test(url) && options?.method === "POST"
            ? (sent.push(url), new Response('data: {{"b64_json": "{picture}"}}\\n\\n', {{headers: {{"content-type": "text/event-stream"}}}})) : ask(url, options), true))(window.fetch)""")
        click("#upscale-back")
        shows("images", 0)
        add(("photo.png", "image/png"), ("clip.mp4", "video/mp4"))
        shows("images/upscale", 0)
        assert files() == ["Remove photo.png", "Remove clip.mp4"]
        click("#go[data-act=create]")
        shows("images/upscale", 2)  # both stay where they were asked for
        assert until("sent") == ["/v1/images/upscale", "/v1/videos/upscale"]

        click("#upscale-back")
        shows("images", 2)
        click("#tiles li:has([title='photo.png']) button")
        click("#tool-code")
        until("document.body.innerText.includes('multimodal run real-esrgan-x4plus:q8_0 photo.png -o photo_out.png')")
        click("#tool-code")
        click("#tool-upscale")  # a result goes in as the file to upscale
        shows("images/upscale", 2)
        until("document.querySelectorAll('#refs [data-unref]').length === 1")
        assert files() == ["Remove photo.png"]
        click("#upscale-back")
        shows("images", 2)
        click("#tool-edit")  # Change the settings brings its own file back
        shows("images/upscale", 2)
        assert files() == ["Remove photo.png"]
        click("#tool-again")
        shows("images/upscale", 3)

        until("location.hash = 'video'")
        shows("video", 0)
        add(("own.mp4", "video/mp4"))
        shows("video/upscale", 0)
        until("document.querySelectorAll('#refs [data-unref]').length === 1")
        assert files() == ["Remove own.mp4"]  # what waited on the other screen is not sent along
        click("#go[data-act=create]")
        shows("video/upscale", 1)
        assert until("!!document.querySelector('#tool-upscale')")

        # Results of an earlier version say no screen: pictures show on Images, videos on Video.
        until("""(indexedDB.open("multimodal", 1).onsuccess = ({target}) => { const takes = target.result.transaction("takes", "readwrite").objectStore("takes");
            takes.getAll().onsuccess = ({target}) => { for (const {screen, ...take} of target.result) takes.put(take); };
            takes.transaction.oncomplete = () => window.aged = true; }, true)""")
        until("window.aged")
        until("(window.old = true, location.hash = 'images', location.reload(), true)")
        until("!window.old")
        shows("images", 2)
        until("location.hash = 'video'")
        shows("video", 2)

        # Of several files, one that fails keeps its tile, and the message names it.
        until("location.hash = 'images'")
        shows("images", 2)
        until(f"""(window.real = window.fetch, window.sent = 0, window.fetch = async (url, options) => /\\/upscale$/.test(url) && options?.method === "POST"
            ? ++sent === 1 ? Response.json({{error: {{message: "Expected a PNG or JPEG file", hint: ""}}}}, {{status: 400}})
            : new Response('data: {{"b64_json": "{picture}"}}\\n\\n', {{headers: {{"content-type": "text/event-stream"}}}}) : real(url, options), true)""")
        add(("broken.png", "image/png"), ("good.png", "image/png"))
        shows("images/upscale", 2)
        click("#go[data-act=create]")
        shows("images/upscale", 4)
        until("document.querySelector('#alert .problem')?.textContent.includes('Expected a PNG or JPEG file: broken.png')")
        click('#tiles button[aria-label="broken.png, failed"]')
        until("document.querySelector('#stage').innerText.includes('Expected a PNG or JPEG file') && document.querySelector('#stage').innerText.includes('broken.png')")

        # A model that was deleted in a terminal: the refused request brings the download back, and no command.
        until("(window.fetch = real, true)")
        manifest = json.loads((router.catalog / "real-esrgan-x4plus.json").read_text())
        weights = {router.files / file: (router.files / file).read_bytes() for file in manifest["precisions"]["q8_0"]["files"]}
        for file in weights:
            file.unlink()
        add(("late.png", "image/png"))
        click("#go[data-act=create]")
        until("!!document.querySelector('#go[data-act=pull-go]') && document.querySelector('#alert').innerText.includes('Download that model again first.')")
        shows("images/upscale", 4)  # it is not the file that failed
        assert "multimodal pull" not in until("document.body.innerText")
        # Another tab says that it deleted a model, and this one looks again.
        for file, data in weights.items():
            file.write_bytes(data)
        until("(window.other = new BroadcastChannel('deleted-results'), other.onmessage = ({data}) => { window.told = data; }, other.postMessage('models'), true)")
        until("!!document.querySelector('#go[data-act=create]')")
        until("location.hash = 'models'")
        click('[data-ask="real-esrgan-x4plus:q8_0"]')
        click('[data-delete="real-esrgan-x4plus:q8_0"]')
        until("window.told === 'models'")


def page_deleted(router):
    """A result that another tab deleted leaves the list, when that tab says so and when nothing is found behind it."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        rows = "document.querySelectorAll('#takes li').length"
        until("!!document.querySelector('#go[data-act=speak]')")
        until("""(ask => (window.sound = new Uint8Array(%s), window.fetch = async (url, options) => /generate|speech/.test(url) && options?.method === "POST"
            ? new Response(sound, {headers: {"content-type": "audio/wav"}}) : ask(url, options), true))(window.fetch)""" % list(short_sound()))
        until("(stream => (stream.checked && stream.click(), !stream.checked))(document.querySelector('#stream'))")
        for n in (1, 2, 3):
            until(f"(box => (box.value = 'Number {n}.', box.dispatchEvent(new Event('input', {{bubbles: true}})), true))(document.querySelector('#text'))")
            click("#go[data-act=speak]")
            until(f"{rows} === {n} && document.querySelector('#go[data-act=speak]') && !!document.querySelector('#tool-bin')")
        until("(window.other = new BroadcastChannel('deleted-results'), other.onmessage = ({data}) => { window.told = data; }, true)")
        newest = until("document.querySelector('#takes li').id.slice(2)")
        click("#tool-bin")
        click('#player [data-tool="delete"]')
        assert until("window.told?.join()") == newest
        until(f"{rows} === 2")
        until("(other.postMessage([Number(document.querySelector('#takes li').id.slice(2))]), true)")
        until(f"{rows} === 1 && document.querySelector('#takes').textContent.includes('Number 1.')")
        until("""(open => (open.onsuccess = () => {
            const change = open.result.transaction(["takes", "sounds"], "readwrite");
            for (const name of ["takes", "sounds"]) change.objectStore(name).clear();
            change.oncomplete = () => { window.emptied = true; };
          }, true))(indexedDB.open("multimodal", 1))""")
        until("window.emptied")
        click("#takes li .round")
        until("document.querySelector('#note').textContent === 'This sound is no longer in the browser.'")
        until(f"{rows} === 0")


def page_errors(router):
    """What went wrong is said where it happened, until that page is left or the server answers again."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        until("!!document.querySelector('#models [data-ask]')")
        until("""(ask => (window.fetch = async (url, options) => {
            if (options?.method === "DELETE") return new Response(JSON.stringify({error: {code: "busy", message: "It still speaks.", hint: ""}}), {status: 409});
            if (options?.method === "POST" && /generate|speech/.test(url)) throw new TypeError("Failed to fetch");
            return ask(url, options);
          }, true))(window.fetch)""")
        click('#models [data-ask^="kokoro:"]')
        click('#models [data-delete^="kokoro:"]')
        until("document.querySelector('#model-row-kokoro .problem')?.textContent === 'It still speaks.'")
        until("location.hash = 'create'")
        until("document.querySelector('#go[data-act=speak]') && document.querySelector('#c-model').innerText.includes('Kokoro')")
        assert until("String(document.querySelector('#alert').textContent) + '.'") == ".", "a refusal of the Models page is on Speech"
        until("location.hash = 'models'")
        until("document.querySelector('#model-row-kokoro') && !document.querySelector('#models .problem')")

        until("location.hash = 'create'")
        speak = lambda: (until("(box => (box.value = 'Hello.', box.dispatchEvent(new Event('input', {bubbles: true})), true))(document.querySelector('#text'))"),
                         click("#go[data-act=speak]"), until("document.querySelector('#alert').textContent.includes('The server is not answering.')"))
        speak()
        until("document.dispatchEvent(new Event('visibilitychange'))")  # the page listens to the server anew
        until("!document.querySelector('#alert').textContent")
        speak()
        until("location.hash = 'images'")
        until("location.hash = 'create'")
        until("document.querySelector('#go[data-act=speak]') && !document.querySelector('#alert').textContent")


def page_offline(router):
    """Without internet the page says so while a download is tried again, and the download goes on by itself."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    port = router.mirror.server_port
    router.mirror.shutdown()
    router.mirror.server_close()
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#transcribe") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 360, "height": 740, "deviceScaleFactor": 1, "mobile": True})
        until("(el => el && (el.click(), true))(document.querySelector('#go[data-act=\"pull-go\"]'))")
        until("document.querySelector('#bar .load span')?.textContent === 'No connection, trying again'")
        until("document.querySelector('#bar .load button').getBoundingClientRect().right <= document.querySelector('#bar').getBoundingClientRect().right")
        router.mirror = Mirror(router.release, port)
        until("document.querySelector('#bar .load span')?.textContent.includes(' of ')")
        router.mirror.flow.set()
        until("document.querySelector('#mic-help').textContent.startsWith('Click the mic')")


def page_reload(router):
    """A reload during a job puts its text back in the box, with those that waited and what was typed since."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def write(text, act=""):
            until(f"""(box => (box.value = {json.dumps(text)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), true))(document.querySelector("#text"))""")
            if act:
                until(f"(el => el && (el.click(), true))(document.querySelector('#go[data-act={act}], #queue-speech'))")
                # The text stays in the box, and the next one replaces it.
                until(f"document.querySelector('#text').value === {json.dumps(text)}")

        until("!!document.querySelector('#go[data-act=speak]')")
        # The answers never come.
        until("""(ask => (window.fetch = (url, options) => options?.method === "POST" && /generate|speech|generations/.test(url) ? new Promise(() => {}) : ask(url, options), true))(window.fetch)""")
        write("One.\nTwo.", "speak")
        write("Three.", "speak")
        write("Not sent yet.")

        def enter(held=False):
            until(f"""(document.querySelector('#text').dispatchEvent(new KeyboardEvent('keydown',
                      {{key: 'Enter', repeat: {json.dumps(held)}, bubbles: true}})), true)""")

        # A headless browser may have no fine pointer, and without one Enter starts a line.
        until("""(real => (window.matchMedia = query => query === "(pointer:fine)" ? {matches: true} : real(query), true))(window.matchMedia.bind(window))""")
        # A held Enter asks for nothing more.
        enter(held=True)
        assert until("String(document.querySelectorAll('#speech-queue li').length)") == "1"
        until("location.hash = 'images'")
        until("!!document.querySelector('#go[data-act=create]')")
        write("A red kite", "create")
        write("A blue tent", "create")
        enter()  # the same again, while it runs
        time.sleep(0.5)
        assert until("String(document.querySelectorAll('#tiles > *').length)") == "2"
        until("(location.reload(), true)")
        until("performance.navigation.type === 1 && document.querySelector('#text')?.value === 'A red kite\\n\\nA blue tent'")
        until("location.hash = 'create'")
        until("document.querySelector('#text').value === 'One.\\nTwo.\\n\\nThree.\\n\\nNot sent yet.'")

        # Words that fail after others were typed stay on the page, with what went wrong.
        until("location.hash = 'images'")
        until("!!document.querySelector('#go[data-act=create]')")
        until("""(ask => (window.fail = [], window.fetch = (url, options) => options?.method === "POST" && /generat/.test(url)
                   ? new Promise((_, no) => fail.push(no)) : ask(url, options), true))(window.fetch)""")
        write("A green boat", "create")
        until("fail.length === 1")
        until("""(box => (box.value = "Next words", box.dispatchEvent(new Event("input", {bubbles: true})), true))(document.querySelector("#text"))""")
        until("(fail[0](Error('it broke')), true)")
        until("document.querySelector('#stage [data-tool=retry]') && document.querySelector('#stage').innerText.includes('A green boat')")
        assert until("document.querySelector('#text').value") == "Next words"


def page_quiet(router):
    """Loading the page asks nothing of anyone but its own server, with a Cloud address set or not. With one set the page
    offers Cloud, and calls it only once a key is saved or, with a key from before, once the user opens it."""
    address = os.environ["MM_SERVE_TEST_CLOUD"]
    headers = get(router, "/")[1]
    allowed = "connect-src 'self' ws://127.0.0.1:* ws://localhost:*" + (f" {address}" if address else "") + f" {INVITES};"
    assert allowed in headers["Content-Security-Policy"], headers
    system = expect_ok(router.request("/v1/system"))
    assert system.get("cloud") == (address or None) and system["waitlist"] == INVITES, system
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    loaded = """!window.old && !!document.querySelector("#c-model") &&
                performance.getEntriesByType("resource").some(entry => entry.name.endsWith("/v1/system"))"""
    elsewhere = """JSON.stringify(performance.getEntriesByType("resource")
                   .map(entry => new URL(entry.name).origin).filter(origin => origin !== location.origin))"""
    menu = """(document.querySelector("#menu:popover-open") || document.querySelector("#c-model").click(),
               !!document.querySelector("#menu:popover-open [data-pick]"))"""
    with in_browser(browser, f"http://127.0.0.1:{router.port}/") as until:
        def quiet():
            until(loaded)
            time.sleep(1)  # a late request would come by now
            assert until(elsewhere) == "[]" and not Cloud.seen, (until(elsewhere), Cloud.seen)
            if address:
                until("!document.querySelector('#cloud-invite')")
            else:
                until("""!!document.querySelector('#bar button#cloud-invite[type="button"][aria-label="Request Cloud access"]')""")
            until(menu)
            until("""(button => button && (r => document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)
                     ?.closest('button') === button)(button.getBoundingClientRect()))(document.querySelector('#menu [data-act=more-models]'))""")
            offered = until("""String(document.querySelectorAll('#menu [data-act="cloud-open"]').length)""")
            assert offered == ("1" if address else "0") and not Cloud.seen, (offered, Cloud.seen)

        def asked(count):
            deadline = time.monotonic() + 30
            while sum(method == "GET" for method, _, _ in Cloud.seen) < count:
                assert time.monotonic() < deadline, Cloud.seen
                time.sleep(0.1)
            calls = sorted((path, key) for method, path, key in Cloud.seen if method == "GET")
            assert calls == [("/v1/models", "Bearer sk_test"), ("/v1/status", "Bearer sk_test")], calls

        quiet()
        if not address:
            # A delayed device response must not submit the current speech draft.
            hold_device_change(until)
            until("""(document.querySelector('#text').value = 'draft while switching',
                     document.querySelector('#menu [data-hardware=cpu]').click(), true)""")
            until("""!!window.finishSwitch && !!document.querySelector('#go[data-act=speak]:disabled')""")
            until("""(document.querySelector('#go').click(),
                     document.querySelector('#text').dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', bubbles:true})),
                     location.hash = 'models', true)""")
            until("!document.querySelector('#models').hidden")
            until("""(finishSwitch(true), true)""")
            until("""!document.querySelector('#go').disabled""")
            until("""location.hash = 'create', !!document.querySelector('#create:not([hidden]) #go[data-act=speak]')""")
            until("""(document.querySelector('#run-target').click(), true)""")
            until("""document.querySelector('#text').value === 'draft while switching' &&
                     !!document.querySelector('#menu [data-hardware=""][aria-pressed=true]')""")
            assert not router.starts(VOICE)

            # A ready microphone stays on this page and uses the same markup before and
            # after either outcome. A temporary disable must not persist in the cached button.
            until("location.hash = 'transcribe', !!document.querySelector('#mic-action #go[data-act=record]:enabled')")
            for device, success in (("cpu", True), ("", False)):
                hold_device_change(until)
                until(f"""(document.querySelector('#menu [data-hardware="{device}"]').click(), true)""")
                until("""!!window.finishSwitch && !!document.querySelector('#mic-action [data-act=record]:disabled')""")
                until(f"(finishSwitch({json.dumps(success)}), true)")
                until("""location.hash === '#transcribe' && !!document.querySelector('#mic-action #go[data-act=record]:enabled') &&
                         document.querySelector('#fields [data-run-on]')?.value === 'cpu'""")
            return
        until("""(document.querySelector('#menu [data-act="cloud-open"]').click(), true)""")
        until("""!!document.querySelector("#cloud-key")""")
        assert not Cloud.seen, Cloud.seen  # opened, with no key yet
        until("""(document.querySelector("#cloud-key").value = "sk_test",
                  document.querySelector("#cloud-form [type=submit]").click(), true)""")
        asked(2)
        until("""!!document.querySelector("#cloud-deploy")""")
        # With the key saved, the next visit is as quiet, until the user opens Cloud.
        Cloud.seen.clear()
        until("""(window.old = true, setTimeout(() => location.reload()), true)""")
        time.sleep(1)
        quiet()
        until("""(document.querySelector('#menu [data-act="cloud-open"]').click(), true)""")
        asked(2)


def page_phone(router):
    """On a phone: what goes wrong with a voice shows inside the voice sheet, the hint points at the voice button, and a
    tap on the dimmed page beside the open sidebar presses nothing under it."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        until.send("Emulation.setTouchEmulationEnabled", {"enabled": True})

        def tap(selector):
            x, y = json.loads(until(f"""(el => el && (el.scrollIntoView({{block: "center"}}), JSON.stringify((r =>
                [r.x + r.width / 2, r.y + r.height / 2])(el.getBoundingClientRect()))))(document.querySelector({json.dumps(selector)}))"""))
            until.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
            until.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
            time.sleep(0.5)
            return x

        until("document.querySelector('#go[data-act=speak]') && (document.querySelector('#go').click(), true)")
        hint = until("document.querySelector('#alert .problem')?.textContent")
        assert "Choose a voice" in hint and "under the text" not in hint, hint
        tap("#c-voice")
        until("""(input => input && (files => (files.items.add(new File(["not a sound"], "bad.wav")), input.files = files.files,
                 input.dispatchEvent(new Event("change", {bubbles: true})), true))(new DataTransfer()))(document.querySelector("#ref"))""")
        until("document.querySelector('#alert').textContent.includes('could not be read')")
        assert until("""String(!!document.querySelector("#voice-sheet .problem")?.textContent.includes("could not be read"))""") == "true", \
            "the error is behind the voice sheet"
        until("(document.querySelector('#voice-sheet').hidePopover(), true)")
        opened = "String(document.body.classList.contains('side'))"
        searching = "String(!!document.querySelector('#go-to'))"  # what the button under the dimmed page opens
        tap("#side")
        assert until(opened) == "true"
        # Mobile WebKit does not send a click to the old body pseudo-element.
        until('document.elementFromPoint(370, 500).matches("button[aria-controls=sidebar]")')
        assert tap("#search") > 270, "the sidebar covers the button"
        assert until(opened) == "false" and until(searching) == "false", "the tap went through the dimmed page"
        tap("#search")  # with the sidebar shut, the same tap does press it
        until("!!document.querySelector('#go-to')")
        # The media settings are below the preview on phones. Both shortcuts move focus too.
        until.send("Emulation.setDeviceMetricsOverride", {"width": 320, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        until("location.hash = 'images'")
        until("""innerWidth === 320 && document.querySelector('#media-jump')?.innerText.trim() === 'Settings' &&
                 !!document.querySelector('#media-options #size')""")
        until("""document.querySelectorAll('#bar .get').length === 1 &&
                 document.querySelector('#bar #go[data-act=create]')?.innerText.trim() === 'Generate'""")
        media_actions_below_prompt(until)
        tap("#media-jump")
        until("document.activeElement.id === 'media-options'")
        tap("#media-return")
        until("document.activeElement.id === 'media-jump'")
        until("location.hash = 'video'")
        until("""!!document.querySelector('#frames') && document.querySelectorAll('#bar .get').length === 1 &&
                 document.querySelector('#bar #go[data-act=create]')?.innerText.trim() === 'Generate'""")
        media_actions_below_prompt(until)
        # The example is folded here, and opens when it is asked for.
        until("!document.querySelector('#stage .sample-line').getBoundingClientRect().height")
        tap("#stage [data-fold]")
        until("document.querySelector('#stage .sample-line').getBoundingClientRect().height > 0")
        tap("#stage [data-fold]")
        until.send("Emulation.setTouchEmulationEnabled", {"enabled": False})
        until.send("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        for page, kind in (("images", "image"), ("video", "video")):
            until(f"location.hash = '{page}'")
            until(f"""innerWidth === 1440 && !!document.querySelector('.studio[data-kind={kind}] #go[data-act=create]')""")
            media_actions_below_prompt(until)
            until("(document.querySelector('#text').focus(), true)")
            assert until("!document.querySelector('#bar [data-precision]')")  # the precision is in Settings
            for target in ("dictate", "c-model", "cloud-invite", "go"):
                for event in ("keyDown", "keyUp"):
                    until.send("Input.dispatchKeyEvent", {"type": event, "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9})
                until(f"document.activeElement.id === '{target}'")


def page_cloud_stop(router):
    """Nothing goes to Cloud that the user no longer asks of it: not what waited for a download, and after "Run on this
    computer" or "Remove key" neither what runs nor what waits."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    Cloud.status["deployed"], Cloud.models = True, [VOICE, "flux", "flux-2-klein-4b", "whisper"]
    sent = lambda: [(path, key) for method, path, key in Cloud.seen if method == "POST"]
    wrong = []
    with in_browser(browser, f"http://127.0.0.1:{router.port}/") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def write(text, button):
            until(f"""(box => (box.value = {json.dumps(text)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), true))(document.querySelector("#text"))""")
            click(button)

        def show(page):
            until(f"(location.hash = {json.dumps(page)}, document.querySelector('.head').checkVisibility() && !!document.querySelector('#c-model'))")
            time.sleep(0.5)

        def cloud(model):
            click("#c-model")
            click(f'#menu [data-pick="{model}"][data-cloud]')
            time.sleep(0.5)

        def wait(done, what):
            deadline = time.monotonic() + 20
            while not done():
                assert time.monotonic() < deadline, (what, Cloud.seen, until("document.body.innerText"))
                time.sleep(0.1)

        # A file that waits for a download, and a download that was asked for with its text. Both models then move to Cloud.
        show("transcribe")
        until("""(input => input && (files => (files.items.add(new File(["sound"], "trip.wav")), input.files = files.files,
                 input.dispatchEvent(new Event("change", {bubbles: true})), true))(new DataTransfer()))(document.querySelector("#file"))""")
        until("document.querySelector('#drop-file').textContent.includes('starts when')")
        show("create")
        write("for this computer, after the download", '#go[data-act="pull-go"]')
        click("#c-model")
        click('#menu [data-act="cloud-open"]')
        until("""(key => key && (key.value = "sk_test", document.querySelector("#cloud-form [type=submit]").click(), true))(document.querySelector("#cloud-key"))""")
        until("!!document.querySelector('#cloud-forget') && !!document.querySelector('#c-model .tag')")
        show("transcribe")
        cloud("whisper")
        if until("String(document.querySelector('#drop-file').textContent.includes('Cloud is ready'))") == "true":
            wrong.append("a file that waited for a download now waits to go to Cloud")
        show("create")
        router.mirror.flow.set()
        wait(lambda: {m["id"]: m for m in expect_ok(router.request("/v1/models"))["data"]}[VOICE]["pulled"], "the download did not end")
        time.sleep(2)
        if sent():
            wrong.append(("the end of a download sent its text to Cloud", sent()))

        # The model name and the destination must fit beside each other even on a phone.
        for width in (390, 320):
            until.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": 844, "deviceScaleFactor": 1, "mobile": True})
            until(f"innerWidth === {width} && !!document.querySelector('#c-model .tag')")
            fits = until("""String([...document.querySelectorAll('#c-model span, #c-model .tag')].every(
                el => el.clientWidth > 0 && el.scrollWidth <= el.clientWidth + 1 && el.scrollHeight <= el.clientHeight + 1))""")
            assert fits == "true", f"clipped model or destination at {width}px"
        until.send("Emulation.clearDeviceMetricsOverride", {})

        def queue_up():  # while Cloud starts, one request of each kind waits and another waits behind it
            Cloud.status["state"] = "starting"
            Cloud.seen.clear()
            show("create")
            cloud(VOICE)
            write("speech that waits", '#go[data-act="speak"]')
            wait(sent, "speech was not sent")
            write("speech behind it", "#queue-speech")
            show("images")
            # Returning before a picture starts must restore the local preview control, even without a result to redraw it.
            cloud("flux-2-klein-4b")
            assert until("String(!!document.querySelector('#image-preview'))") == "false"
            click("#cloud-here")
            assert until("String(!!document.querySelector('#image-preview'))") == "true"
            cloud("flux")
            write("a picture that waits", '#go[data-act="create"]')
            time.sleep(0.5)
            write("a picture behind it", '#go[data-act="create"]')
            wait(lambda: any("images" in path for path, _ in sent()), "the picture was not sent")

        def then_ready(what):  # the next look at Cloud finds it ready, and whatever still waits would go now
            Cloud.seen.clear()
            Cloud.status["state"] = "ready"
            time.sleep(8)
            if sent():
                wrong.append((what, sent()))

        queue_up()
        click("#cloud-here")
        show("create")
        click("#cloud-here")
        then_ready("after Run on this computer")

        # One picture made in Cloud, to ask for again afterwards.
        show("images")
        cloud("flux")
        write("a lamp", '#go[data-act="create"]')
        until("!!document.querySelector('#stage > button img')")
        queue_up()
        click("#cloud-forget")
        then_ready("after Remove key")
        click('#tiles button[title="a lamp"]')
        Cloud.seen.clear()
        click('#player [data-tool="again"]')
        time.sleep(2)
        if sent():
            wrong.append(("Make another, with no key", sent()))
    assert not wrong, wrong


def page_destination(router):
    """Where a job goes is settled when the user starts it. A recording started for Cloud is not sent once the model runs
    on this computer again, and files dropped for this computer stay here when the model moves to Cloud under them. A
    Cloud result that is run again takes its screen back to Cloud."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    Cloud.status["deployed"], Cloud.models = True, ["whisper", "flux", VOICE]
    sent = lambda: [path for method, path, _ in Cloud.seen if method == "POST"]
    here = lambda: router.log.read_text().count("POST /v1/audio/transcriptions")
    wrong = []
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#transcribe") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def pick(cloud, model="whisper"):
            click("#c-model")
            click(f'#menu [data-pick="{model}"]' + ("[data-cloud]" if cloud else ":not([data-cloud])"))
            time.sleep(0.5)

        def write(text, button):
            until(f"""(box => (box.value = {json.dumps(text)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), true))(document.querySelector("#text"))""")
            click(button)

        def goes(button, what):  # pressed on this screen, which shows "Runs here", the result still goes to Cloud
            Cloud.seen.clear()
            click(button)
            deadline = time.monotonic() + 8
            while not sent() and time.monotonic() < deadline:
                time.sleep(0.1)
            if not sent():
                wrong.append(f"{what} of a Cloud result was not sent")

        click("#c-model")
        click('#menu [data-act="cloud-open"]')
        until("""(key => key && (key.value = "sk_test", document.querySelector("#cloud-form [type=submit]").click(), true))(document.querySelector("#cloud-key"))""")
        until("!!document.querySelector('#cloud-forget') && !!document.querySelector('#c-model .tag')")

        pick(cloud=True)
        click('#go[data-act="record"]')
        until("!!document.querySelector('#go[data-act=stop]')")
        time.sleep(1.5)
        click("#to-models")
        until("document.querySelector('#recording')?.offsetWidth > 0")
        click("#recording")
        until("document.querySelector('#go[data-act=stop]')?.offsetWidth > 0 && document.querySelector('#recording').hidden")
        assert not sent(), "leaving Transcribe sent the recording"
        pick(cloud=False)
        click('#go[data-act="stop"]')
        time.sleep(4)
        if sent():
            wrong.append(("a recording went to Cloud after the model was back on this computer", sent()))
        elif "not sent to Cloud" not in until("document.querySelector('main').innerText"):
            wrong.append("the recording does not say that it was not sent")

        Cloud.seen.clear()
        before = here()
        until(f"""(input => input && (files => ([1, 2, 3].forEach(n => files.items.add(new File([new Uint8Array({list(short_sound())})], n + ".wav"))),
                  input.files = files.files, input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector("#file"))""")
        until("!!document.querySelector('#go[data-act=stop]')")  # the first file is being transcribed: the model is loading
        pick(cloud=True)
        time.sleep(8)
        if sent():
            wrong.append(("files dropped for this computer went to Cloud", sent()))
        elif here() - before != 3:
            wrong.append(("the files were not all transcribed here", here() - before))

        picture = "!!document.querySelector('#stage > button img') && !document.querySelector('#stage .wait')"
        until("(location.hash = 'images', true)")
        pick(True, "flux")
        write("a lamp", '#go[data-act="create"]')
        until(picture)
        pick(False, "flux")
        goes('#player [data-tool="again"]', "Make another")
        until(picture)

        Cloud.broken = True
        pick(True, "flux")
        write("a storm", '#go[data-act="create"]')
        until("!!document.querySelector('#stage [data-tool=retry]')")
        pick(False, "flux")
        Cloud.broken = False
        goes('#stage [data-tool="retry"]', "Retry")

        Cloud.status["state"] = "starting"
        Cloud.seen.clear()
        until("(location.hash = 'create', true)")
        pick(True, VOICE)
        write("first", '#go[data-act="speak"]')
        until("!!document.querySelector('#queue-speech')")
        write("second", "#queue-speech")
        Cloud.broken = True
        Cloud.status["state"] = "ready"
        until("!!document.querySelector('[data-queue-action=retry]')")
        Cloud.broken = False
        pick(False, VOICE)
        goes('[data-queue-action="retry"]', "Retry in the speech queue")
    assert not wrong, wrong


def limits(router):
    """The lowest and highest value of every setting of every model reaches its engine, and the next one is refused.
    The speech route refuses only what the engine itself does not take."""
    install_sano_default(router)
    for name in sorted(path.stem for path in REAL_CATALOG.glob("*.json")):
        _, manifest = router.request(f"/v1/models/{name}")
        sound = base64.b64encode(short_sound()).decode()
        main = {"prompt": "Hello."} if manifest["kind"] != "transcription" else {"inputs": {"audio": sound}}
        if manifest["tasks"] == ["clone"]:
            main["inputs"] = {"ref_audio": sound, **({"ref_text": "SGku"} if "ref_text" in manifest["inputs"] else {})}
        if manifest["kind"] == "upscale":  # it takes a picture or a video and no words
            main = {"inputs": {"image": sound}}

        def answer(field, value, more={}):
            status, reply = router.request("/v1/generate", {"model": name, **main, "params": {**more, field: value}})
            message = reply.get("error", {}).get("message", "") if isinstance(reply, dict) else ""
            return status, message

        for field, param in manifest["params"].items():
            if param["type"] not in ("int", "float") or param.get("load") or param.get("status") == "planned":
                continue
            step = param.get("step", 1) if param["type"] == "int" else .5
            parts = [param, param.get("engine", {}), param.get("$backend", {}).get("cpu", {})]
            ends = [(max(part["min"] for part in parts if "min" in part), -step)] if any("min" in part for part in parts) else []
            ends += [(min(part["max"] for part in parts if "max" in part), step)] if any("max" in part for part in parts) else []
            for above in {part["above"] for part in parts if "above" in part}:  # the value itself is not taken, the next one is
                ends = [(above + .001, -.001), *(end for end in ends if end[0] > above)]
            more = {param["needs"]: True} if "needs" in param else {}
            for end, beyond in ends:
                if abs(end) > 2 ** 53:
                    continue
                status, message = answer(field, end, more)
                assert status == 200, (name, field, end, status, message)
                status, message = answer(field, end + beyond, more)
                assert status == 400 and field in message, (name, field, end + beyond, status, message)

    say = lambda name, field, value: router.request(SPEECH, {"model": name, "input": "Hello.", field: value})
    for name, field, value in (("breeze", "temperature", 0), ("breeze", "top_p", 0), ("breeze", "top_k", 10 ** 9),
                               ("breeze", "cfg_scale", -1), ("qwen3-tts-custom", "repetition_penalty", 0),
                               ("omnivoice", "seed", 2 ** 32)):
        error = expect_error(say(name, field, value), 400)
        assert field in error["message"] and error["param"] == field, error
    for name, field, value in (("kokoro", "seed", 1767139200123), ("breeze", "top_k", -1), ("breeze", "temperature", 6),
                               ("chatterbox-turbo", "temperature", 6), ("kitten-tts-nano-0.8", "speed", .32),
                               ("mithi", "control", {"writer_temp": 0, "top_p": 0})):
        assert expect_ok(say(name, field, value))["request"][field] == value, (name, field)
    # Mithi's 0 is "always the likeliest", here as in its engine.
    for field in ("writer_temp", "top_p"):
        expect_ok(router.request("/v1/generate", {"model": "mithi", "prompt": "Hello.", "params": {field: 0}}))


def speech_fields(router):
    """A speech request names its settings as the catalog does, and every refusal says which field it is about."""
    install_sano_default(router)
    say = lambda name, **fields: router.request(SPEECH, {"model": name, "input": "Hello.", **fields})
    generate = lambda name, params: router.request("/v1/generate", {"model": name, "prompt": "Hello.", "params": params})
    for name, sent, field, value in (("omnivoice", "instructions", "instruct", "female"),
                                     ("breeze", "instructions", "instruct", "Calm."),
                                     ("mithi", "top_p", "top_p", .5), ("mithi", "writer_temp", "writer_temp", .5),
                                     ("drama", "max_pause_frames", "max_pause_frames", 5),
                                     ("drama", "text_chunk_mode", "text_chunk_mode", "sentence")):
        request = expect_ok(say(name, **{sent: value}))["request"]
        assert request["control"] == {field: value} and sent not in request, (name, request)
    request = expect_ok(say("qwen3-tts-base", ref_text="Hi.", reference_audio_b64="UklGRg=="))["request"]
    assert request["reference_text"] == "Hi." and "ref_text" not in request, request
    # An engine takes more spellings of a language than the entry lists, and an empty one is no language.
    for language in ("en-GB", "en_US", ""):
        assert expect_ok(say("sano", language=language))["request"]["language"] == language
    for name, field, fields, words in (
            ("omnivoice", "instructions", {"instructions": "female", "control": {"instruct": "male"}}, "both set"),
            ("omnivoice", "instructions", {"instructions": 5}, "must be text"),
            ("breeze", "instructions", {"control": {"instruct": 5}}, "must be text"),
            ("drama", "max_pause_frames", {"max_pause_frames": "a"}, "must be a whole number"),
            ("drama", "text_chunk_mode", {"control": {"text_chunk_mode": "nope"}}, "one of sentence, tag_aware"),
            ("mithi", "writer_temp", {"writer_temp": "a"}, "must be a number")):
        error = expect_error(say(name, **fields), 400)
        assert error["param"] == field and words in error["message"], (name, fields, error)
    for name, params, field in (("breeze", {"seed": "a"}, "seed"), ("breeze", {"nope": 1}, "nope"),
                                ("breeze", {"response_format": "ogg"}, "response_format"),
                                ("breeze", {"stream_format": "x"}, "stream_format"),
                                ("breeze", {"stream": 1}, "stream")):
        error = expect_error(generate(name, params), 400)
        assert error["param"] == field and "--" not in error["message"], (name, params, error)
    assert expect_error(router.request("/v1/generate", {"model": "breeze"}), 400)["param"] == "prompt"
    error = expect_error(router.request("/v1/generate", {"model": "omnivoice", "prompt": "Hi.", "inputs": {"ref_audio": "!"}}), 400)
    assert error["param"] == "ref_audio", error
    for fields, field in (({"device": "gpu9"}, "device"), ({"device": 1}, "device"), ({"model": "breeze:"}, "model")):
        error = expect_error(router.request(SPEECH, {"model": "breeze", "input": "Hi.", **fields}), 400)
        assert error["param"] == field, (fields, error)
    # OpenAI's names that the model's entry does not list reach the runner on both routes, which answers for them.
    named = {"voice": "alloy", "speed": 1, "language": "en", "instructions": "Calm."}
    for field, value in named.items():
        request = expect_ok(generate("kitten-tts-nano-0.8", {field: value}))["request"]
        assert request[field] == value, (field, request)
    with ws_connect(router, f"{SPEECH}/stream") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "speech.create", "model": "omnivoice", "input": "Hi.", "instructions": "female"}).encode())
        message = ws_reply(stream)
        assert message["control"] == {"instruct": "female"} and "instructions" not in message, message
    with ws_connect(router, f"{SPEECH}/stream") as (conn, stream):
        ws_frame(stream)
        ws_send(conn, 1, json.dumps({"type": "speech.create", "model": "omnivoice", "input": "Hi.", "instructions": 5}).encode())
        error = ws_reply(stream)["error"]
        assert error["param"] == "instructions", error


def limits_devices(router):
    """A setting has the limits of the engine for the hardware that the request runs on, on each route."""
    install_sano_default(router)
    routes = (("/v1/generate", lambda name, set, on: {"model": name, "prompt": "Hello.", "params": set, "device": on}),
              (SPEECH, lambda name, set, on: {"model": name, "input": "Hello.", "device": on,
                                              **({"control": set} if name == "mithi" else set)}))
    for route, body in routes:
        for name, set, why in (("sano", {"speed": 1.5}, "speed=1.5 must be 1 on an NVIDIA GPU"),
                               ("mithi", {"top_p": .5}, "top_p is unsupported for mithi on an NVIDIA GPU"),
                               ("chatterbox-turbo", {"top_k": 0}, "top_k=0 is out of range (1-6563)")):
            if name == "chatterbox-turbo" and os.name == "nt":
                continue  # its engine for NVIDIA GPUs is another one there
            error = expect_error(router.request(route, body(name, set, "cuda:0")), 400)
            message = error["message"].replace(" for sano", "").replace(" for chatterbox-turbo", "")
            assert why in message and "on an NVIDIA GPU" in message, error
            expect_ok(router.request(route, body(name, set, "cpu")))
        expect_ok(router.request(route, body("sano", {"speed": 1}, "cuda:0")))
    # Beside "control", Mithi's engine ignores it, as it always did.
    expect_ok(router.request(SPEECH, {"model": "mithi", "input": "Hello.", "device": "cuda:0", "top_p": .5}))


def page_textfile(router):
    """A .txt or .md file, opened or dropped on Speech, becomes one line per paragraph. A file that is too large or in
    another encoding is refused."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def give(name, data, way):
            made = data if isinstance(data, str) else json.dumps(list(data))  # a large file is made in the page
            until(f"""(() => {{
                const data = new DataTransfer();
                data.items.add(new File([new Uint8Array({made})], {json.dumps(name)}));
                if ({json.dumps(way)} === "drop")
                    document.body.dispatchEvent(new DragEvent("drop", {{dataTransfer: data, bubbles: true, cancelable: true}}));
                else {{
                    const picker = document.querySelector("#script-file");
                    picker.files = data.files;
                    picker.dispatchEvent(new Event("change"));
                }}
                return true;
            }})()""")

        def script(expected):
            until(f"document.querySelector('#text').value === {json.dumps(expected)}")

        until("!!document.querySelector('#c-model') && !document.querySelector('#script-open').hidden")
        until("(document.querySelector('#c-model').click(), true)")
        until("""(el => el && (el.click(), true))(document.querySelector('#menu [data-pick="kokoro"]'))""")
        until("document.querySelector('#c-model').innerText.includes('Kokoro')")
        def undo_open(shown):
            until(f"(document.querySelector('#script-undo-open').offsetWidth > 0) === {json.dumps(shown)}")

        def type_in(text):
            until(f"""(box => (box.value = {json.dumps(text)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), true))(
                      document.querySelector("#text"))""")

        # A typed draft that a file replaces is had back with a button, also after a second file, until an edit.
        undo_open(False)
        type_in("My draft.")
        give("z.txt", b"From the file.", "open")
        script("From the file.")
        give("y.txt", b"From another file.", "drop")
        script("From another file.")
        undo_open(True)
        until("(document.querySelector('#script-undo-open').click(), true)")
        script("My draft.")
        undo_open(False)
        give("z.txt", b"From the file.", "open")
        undo_open(True)
        type_in("From the file, edited.")
        undo_open(False)
        type_in("")
        undo_open(False)
        give("a.txt", b"One line\nof the first.\n\nThe second.\n", "open")
        script("One line of the first.\nThe second.")
        until("document.querySelector('#note').textContent === '2 paragraphs are in the script.'")
        until("!document.querySelector('#line-mode').hidden")
        give("b.md", "\ufeff# Title\n\nSome **bold** words.".encode("utf-16-le"), "drop")
        script("Title\nSome bold words.")
        until("(document.execCommand('undo'), true)")  # the browser's own Undo takes the file back
        script("One line of the first.\nThe second.")
        give("c.txt", "café".encode("latin-1"), "drop")
        until("document.querySelector('#alert').innerText.includes('not UTF-8 or UTF-16')")
        script("One line of the first.\nThe second.")
        give("d.txt", "new Array(100001).fill(97)", "open")
        until("document.querySelector('#alert').innerText.includes('100,000 characters')")
        give("e.txt", b" \n\n", "open")
        until("document.querySelector('#alert').innerText.includes('no text')")
        give("f.txt", b"Fine again.", "drop")
        script("Fine again.")
        until("!document.querySelector('#alert').innerText.includes('no text')")
        # A long file does not take the place of a script, nor a file that of a long script: Undo could not bring it back.
        long = "new TextEncoder().encode('a line of a long file\\n'.repeat(400))"
        give("g.txt", long, "open")
        until("document.querySelector('#alert').innerText.includes('Clear the script')")
        script("Fine again.")
        until("(document.querySelector('#script-clear').click(), true)")
        give("g.txt", long, "open")
        until("document.querySelector('#text').value.split('\\n').length === 400")
        until("!document.querySelector('#line-mode').hidden")
        give("h.txt", b"Short.", "drop")
        until("document.querySelector('#alert').innerText.includes('Clear the script')")
        assert until("String(document.querySelector('#text').value.split('\\n').length)") == "400"


def page_dictate(router):
    """The microphone button of a text box types what was said, where the cursor is."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def listen():  # a person's click: a script's own lets no sound run
            until.send("Runtime.evaluate", {"expression": "document.querySelector('#dictate').click()", "userGesture": True})
            until("document.querySelector('.dictation [role=status]')?.textContent === 'Listening'")
            until("document.querySelector('.dictation time').textContent !== '' && document.querySelector('.dictation time').textContent >= '0:01'")

        value = lambda: until("[document.querySelector('#text').value]")[0]
        until("!!document.querySelector('#c-model')")  # the models are listed
        if not {m["id"]: m["pulled"] for m in expect_ok(router.request("/v1/models"))["data"]}["whisper"]:
            click("#dictate")
            until("document.querySelector('.dictation')?.textContent.includes('speech-to-text model')")
            assert until("document.querySelector('.dictation a').getAttribute('href')") == "#transcribe"
            return
        # The server takes the request; the words are put in here, as the stand-in engine writes none.
        until("""(real => (window.sent = [], window.fetch = async (url, options) => {
                   if (!String(url).endsWith('/v1/audio/transcriptions')) return real(url, options);
                   const reply = await real(url, options);
                   window.sent.push([reply.status, options.body.get('model'), options.body.get('file').size,
                                     options.body.get('response_format')]);
                   return Response.json({text: 'Uh, the the plan works.', language: 'en'});
                 }, true))(window.fetch.bind(window))""")
        until("""(box => (box.value = 'Hello. Bye.', box.dispatchEvent(new Event('input', {bubbles: true})),
                  box.setSelectionRange(6, 6), true))(document.querySelector('#text'))""")
        listen()
        click("#dictate")
        until("document.querySelector('#text').value !== 'Hello. Bye.'")
        original = "Hello. Uh, the the plan works. Bye."
        assert value() == original, value()
        [[status, model, size, response_format]] = until("window.sent")
        assert status == 200 and model.startswith("whisper:") and size > 16000 and response_format == "json", (status, model, size, response_format)
        until("!document.querySelector('.dictation') && document.querySelector('#dictate').getAttribute('aria-pressed') === 'false'")
        until("(document.querySelector('#text').focus(), document.execCommand('undo'), true)")
        assert value() == "Hello. Bye.", value()
        # Opting in offers a separate edit. The words stay as heard until the user accepts it.
        until("(document.querySelector('#text').setSelectionRange(6, 6), true)")
        listen()
        click(".dictation input")
        click("#dictate")
        until("document.querySelector('.dictation-preview')?.textContent === 'The the plan works.'")
        assert value() == original, value()
        assert until("window.sent[1][3]") == "verbose_json"
        click(".dictation-preview + button")
        assert value() == "Hello. The the plan works. Bye.", value()
        until("(document.querySelector('#text').focus(), document.execCommand('undo'), true)")
        assert value() == original, value()
        # Cancel, Escape and another screen type nothing and send nothing.
        for end in ("document.querySelector('.dictation .chip').click()",
                    "document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))",
                    "location.hash = 'transcribe'"):
            listen()
            until(f"({end}, true)")
            until("!document.querySelector('.dictation')")
        assert len(until("window.sent")) == 2, until("window.sent")
        assert until("getComputedStyle(document.querySelector('.dictated')).display") == "none"


def page_speech(router):
    """What the speech and speaker models can do besides words works on the page as it does in the command it shows."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#transcribe") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def pick(model):
            click("#c-model")
            click(f'#menu [data-pick="{model}"]')
            until(f"!document.querySelector('#menu [data-pick]') || !document.querySelector('#menu').matches(':popover-open')")

        def choose(*names):
            until(f"""(input => input && !input.disabled && (files => ({json.dumps(names)}.forEach(n => files.items.add(new File([new Uint8Array({list(short_sound())})], n))),
                      input.files = files.files, input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector("#file"))""")

        # The microphone leaves out silence from the start, and the tick shows it. One click turns it off, and that stays.
        # A setting that another one brings in shows with it.
        pick("kitten-asr-tiny")
        until("document.querySelector('#f-vad')?.checked && !!document.querySelector('#f-vad_threshold')")
        assert until("document.querySelector('#mic-only').textContent") == "On for the microphone, not for files."
        click("#asr-options summary")
        click("#f-vad")
        until("!document.querySelector('#f-vad').checked && !document.querySelector('#f-vad_threshold, #mic-only')")
        pick("wespeaker-resnet34-lm")  # here the setting is about the numbers of a voice, and the microphone leaves it alone
        until("document.querySelector('#f-vad') && !document.querySelector('#f-vad').checked && !document.querySelector('#mic-only')")
        pick("kitten-asr-tiny")
        until("document.querySelector('#f-vad') && !document.querySelector('#f-vad').checked")
        click("#f-vad")
        until("""document.querySelector('#f-vad').checked && document.querySelector('#f-vad_threshold')?.closest('details').open
                 && !document.querySelector('#mic-only')""")

        # Text to align needs the whole recording, so the tick goes, and the field keeps what is typed in it.
        pick("cohere-transcribe-2.0-nano")
        until("document.querySelector('#f-vad')?.checked")
        type_in = lambda text: until(f"""(field => (window.field = field, field.value = {json.dumps(text)},
                                          field.dispatchEvent(new Event("input", {{bubbles: true}}))))(document.querySelector("#f-align_text"))""")
        type_in("Hello.")
        until("!document.querySelector('#f-vad').checked && !document.querySelector('#mic-only') && field.isConnected")
        type_in("")
        until("document.querySelector('#f-vad').checked && !!document.querySelector('#mic-only')")

        # Two recordings are compared in one request. One alone waits for the other.
        pick("wespeaker-resnet34-lm")
        click('#fields [data-param="similarity"]')
        until("document.querySelector('#drop-file').innerText.includes('Drop two or more recordings to compare')")
        choose("wrong.wav")
        click('#held [aria-label="Remove wrong.wav"]')
        until("document.querySelector('#held').hidden && document.activeElement.id === 'file'")
        choose("ann.wav")
        until("document.querySelector('#drop-file').innerText.includes('Choose a recording to compare with ann.wav')")
        assert until("String(document.querySelector('#alert').textContent)+'.'") == "."
        choose("bob.wav", "cat.wav")
        until("document.querySelector('#paper').innerText.includes('Speaker comparison')")
        shown = until("document.querySelector('#paper ol').innerText")
        assert shown.split() == ["ann.wav", "·", "bob.wav", "0.750", "ann.wav", "·", "cat.wav", "0.625"], shown
        click('#player [data-tool="code"]')
        command = until("document.querySelector('#menu pre').textContent")
        assert "--in audio=ann.wav --in audio=bob.wav --in audio=cat.wav --set similarity=true -o scores.json" in command, command

        # The numbers are not printed: the page says what they are, and Save has the whole reply, also after a reload.
        until("(input => (input.click(), !input.checked))(document.querySelector('#f-similarity'))")
        choose("ann.wav")
        until("document.querySelector('#paper').innerText.includes('The voice as 2 numbers.')")
        assert until("String(document.querySelector('#paper').innerText.includes('0.25'))") == "false"
        until("(location.reload(), true)")
        until("performance.navigation.type === 1 && document.querySelector('#paper')?.innerText.includes('The voice as 2 numbers.')")

        def saved():
            until("""(URL.createObjectURL = (make => blob => (blob.text().then(text => window.kept = text), make(blob)))(URL.createObjectURL.bind(URL)), window.kept = "", true)""")
            until("(document.querySelector('#menu [data-save=json]') ?? document.querySelector('#player [data-tool=save]').click())?.click() ?? (window.kept && true)")
            return json.loads(until("window.kept"))

        assert saved()["segments"][0]["embedding"] == [0.5, -0.25]
        pick("nemotron-3-diarization")
        click('#fields [data-param="frame_probabilities"]')
        choose("talk.wav")
        until("""(text => text.includes('How likely each of 8 speakers is to be talking, every 10 ms.') && text.includes('speaker_0'))(document.querySelector('#paper').innerText)""")
        assert len(saved()["frame_probabilities"]) == 20

        # A blend of two voices is asked for, named in the result and its command, and used again.
        until("""(ask => (window.asked = [], window.sound = new Uint8Array(%s), window.fetch = async (url, options) => {
            if (!String(url).endsWith("/v1/generate")) return ask(url, options);
            asked.push(JSON.parse(options.body).params.voice);
            return new Response(sound, {headers: {"content-type": "audio/wav"}});
          }, true))(window.fetch)""" % list(short_sound()))
        until("(location.hash = 'create', !document.querySelector('#create').hidden)")
        pick("kokoro")
        click("#c-voice")
        click('#blend-on')
        until("document.querySelector('#blend').innerText === 'Pick two or more voices. The first one sets the language.'")
        click('#voices [data-voice="af_bella"]')
        until("document.querySelector('#blend').innerText === 'Heart + Bella. The first one sets the language.'")
        assert until("document.querySelector('#voice-sheet').matches(':popover-open') && document.querySelectorAll('#voices [aria-pressed=true]').length") == 2
        until("(box => (box.value = 'Hello.', box.dispatchEvent(new Event('input', {bubbles: true}))))(document.querySelector('#text'))")
        until("(stream => (stream.checked && stream.click(), !stream.checked))(document.querySelector('#stream'))")
        click("#go")
        until("document.querySelector('#takes li')?.textContent.includes('Heart + Bella')")
        until("document.querySelector('#voice-sheet').hidePopover() ?? true")
        until("(document.querySelector('#menu pre') ?? document.querySelector('#player [data-tool=code]').click())?.textContent.includes('--voice af_heart+af_bella ')")
        # One voice alone is chosen again; the result still has its two.
        click('#blend-on')
        until("document.querySelector('#c-voice span:not([class])').innerText.startsWith('Heart') && !document.querySelector('#c-voice').innerText.includes('+')")
        # Say it again runs with what the result was made with, and leaves the voice and the settings as chosen.
        until("(name => (name.value = 'Mine', true))(document.querySelector('#preset'))")
        click('[data-act="preset-keep"]')
        until("document.querySelector('[data-preset=Mine]').ariaPressed === 'true'")
        click('#player [data-tool="again"]')
        until("asked.length === 2 && document.querySelectorAll('#takes li').length === 2")
        assert until("asked.join()") == "af_heart+af_bella,af_heart+af_bella"
        until("""document.querySelector('[data-preset=Mine]').ariaPressed === 'true' &&
                 !document.querySelector('#c-voice').innerText.includes('+')""")
        until("document.querySelector('#line-mode').textContent.trim() === 'Edit line by line'")
        # A voice is heard from its card, and the chosen one stays.
        until("""(ask => (window.heard = [], window.fetch = (url, options) => (String(url).endsWith('/v1/generate') &&
                     heard.push(JSON.parse(options.body)), ask(url, options)), true))(window.fetch)""")
        click("#c-voice")
        click('#voices [data-hear="af_bella"]')
        until("heard.length === 1 && heard[0].params.voice === 'af_bella'")
        assert until("document.querySelector('#c-voice span:not([class])').innerText").startswith("Heart")
        # A result that another tab made is listed here too.
        until("""(open => (open.onsuccess = () => {
                   const takes = open.result.transaction('takes', 'readwrite').objectStore('takes');
                   takes.getAll().onsuccess = ({target}) => { const take = target.result.at(-1);
                     takes.put({...take, id: take.id + 1}).onsuccess = () => new BroadcastChannel('deleted-results').postMessage('results'); };
                 }, true))(indexedDB.open('multimodal', 1))""")
        until("document.querySelectorAll('#takes li').length === 3")
        until("document.querySelector('#voice-sheet').hidePopover() ?? true")
        until("""(ask => (window.fail = [], window.fetch = (url, options) => String(url).endsWith('/v1/generate')
                   ? new Promise((_, no) => fail.push(no)) : ask(url, options), true))(window.fetch)""")
        say = lambda text: until(f"""(box => (box.value = {json.dumps(text)}, box.dispatchEvent(new Event("input", {{bubbles: true}})), true))(document.querySelector("#text"))""")
        say("Lost words.")
        click("#go")
        until("fail.length === 1")
        say("Typed since.")
        until("(fail[0](Error('it broke')), true)")
        until("(row => row.includes('Lost words.') && row.includes('Failed'))(document.querySelector('#speech-queue li')?.innerText ?? '')")
        assert until("document.querySelector('#text').value") == "Typed since."
        say("Hello.\nGood morning.")
        click("#line-mode")
        time.sleep(1)
        assert until("document.activeElement.id") != "text"


def defaults(router):
    """What a request for speech or a transcript leaves out gets the catalog's default, also at /v1/generate."""
    design = "qwen3-tts-design-1.7b"
    for route, text in ((SPEECH, "input"), ("/v1/generate", "prompt")):
        sent = expect_ok(router.request(route, {"model": design, text: "Hello."}))["request"]
        assert sent["instructions"] == "A calm, warm female voice." and sent["language"] == "auto", (route, sent)
    sent = expect_ok(router.request("/v1/generate", {"model": design, "prompt": "Hello.", "params": {"instructions": "A deep voice."}}))
    assert sent["request"]["instructions"] == "A deep voice.", sent
    hindi = {"model": "indic-conformer-nemo-hi", "inputs": {"audio": "UklGRg=="}}
    for given in ({}, {"params": {"language": "hi"}}):
        sent = expect_ok(router.request("/v1/generate", hindi | given))["contents"]
        assert sent.count('name="language"\r\n\r\nhi\r\n') == 1, sent


def page_files(router):
    """On a phone: a file of another kind is refused at once and in sight, one line for each, and a transcript is read from
    its start."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    router.mirror.flow.set()
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})

        def choose(field, *files):
            until(f"""(input => input && !input.disabled && (files => ({json.dumps(files)}.forEach(([name, type, bytes]) => files.items.add(new File([new Uint8Array(bytes)], name, {{type}}))),
                      input.files = files.files, input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector({json.dumps(field)}))""")

        words = list(b"Dear Ann")
        choose("#refs input[type=file]", ("letter.png", "image/png", words))
        until("document.querySelector('#alert .problem')?.textContent.includes('could not be read as a picture')")
        until("(r => r.top >= 0 && r.bottom <= innerHeight)(document.querySelector('#alert .problem').getBoundingClientRect())")

        # The model is not here yet: what is no recording does not wait for its download.
        until("location.hash = 'transcribe'")
        until("document.querySelector('#mic-help').textContent === 'You can record when the model is downloaded.'")
        letter = ("letter.txt", "text/plain", words)
        choose("#file", letter)
        until("document.querySelector('#alert .problem')?.textContent.startsWith('This is not an audio or video file.')")
        choose("#file", letter, ("empty.wav", "audio/wav", []))
        until("document.querySelector('#alert .problem').innerText.endsWith('letter.txt: This is not an audio or video file.\\nempty.wav: This file is empty.')")
        assert until("document.querySelector('#drop-file').innerText").startswith("Drop audio or video here")
        # A broken file waits for the download too, and that it cannot be opened is said now.
        choose("#file", ("noise.wav", "audio/wav", words))
        until("document.querySelector('#alert .problem')?.textContent.startsWith('This browser cannot open noise.wav.')")
        until("(window.before = true, location.reload(), true)")
        until("!window.before && document.querySelector('#mic-help')?.textContent === 'You can record when the model is downloaded.'")

        # A draft is followed at its end. The transcript that comes of it is read from its start.
        until("(sheet => (sheet.textContent = '#paper{max-height:90px!important}', document.head.append(sheet), true))(document.createElement('style'))")
        until("""(ask => (window.fetch = async (url, options) => {
            if (!String(url).endsWith("/v1/audio/transcriptions")) return ask(url, options);
            const text = "word ".repeat(400), send = event => new TextEncoder().encode("data: " + JSON.stringify(event) + "\\n\\n");
            return new Response(new ReadableStream({async start(out) {
              out.enqueue(send({type: "transcript.text.delta", delta: text}));
              await new Promise(done => window.finish = done);
              out.enqueue(send({type: "transcript.text.done", text}));
              out.close();
            }}), {headers: {"content-type": "text/event-stream"}});
          }, true))(window.fetch)""")
        until("(el => el && (el.click(), true))(document.querySelector('#go[data-act=\"pull-go\"]'))")
        until("document.querySelector('#mic-help').textContent.startsWith('Click the mic')")
        choose("#file", ("talk.wav", "audio/wav", list(short_sound())))
        until("document.querySelector('#draft')?.textContent.length > 1000 && document.querySelector('#paper').scrollTop > 50")
        until("(window.finish(), true)")
        until("!document.querySelector('#draft') && document.querySelector('#paper').textContent.length > 1000")
        assert until("String(document.querySelector('#paper').scrollTop)") == "0"


def page_choices(router):
    """The page offers what the chosen voice can do, and asks for what a model needs before it makes speech."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    part = b'--v\r\nContent-Disposition: form-data; name="'
    expect_ok(router.request("/v1/audio/voices", part + b'name"\r\n\r\nWordless\r\n' + part + b'audio_sample"; filename="a.wav"\r\n\r\n'
                             + silence(2) + b"\r\n--v--\r\n", "multipart/form-data; boundary=v"))
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def fill(selector, text, event="input"):
            until(f"""(el => el && (el.value = {json.dumps(text)}, el.dispatchEvent(new Event({json.dumps(event)}, {{bubbles: true}})), true))(
                      document.querySelector({json.dumps(selector)}))""")

        def pick(model):
            click("#c-model")
            click(f'#menu [data-pick="{model}"]')
            until(f"document.querySelector('#c-model').innerText.includes({json.dumps(names[model])})")

        def generate():
            fill("#text", "Hello.")
            click('#go[data-act="speak"]')

        names = {name: json.loads((REAL_CATALOG / f"{name}.json").read_text(encoding="utf-8"))["name"]
                 for name in ("kokoro", "breeze", "qwen3-tts-base", "qwen3-tts-design-1.7b", "moonshine-streaming-tiny")}
        # Kokoro: a language that 0.1.7 kept beside the voice becomes a voice that speaks it, also in settings with a name.
        until("""(localStorage.setItem("settings", '[{"kokoro":{"language":"es"}},"wav"]'),
            localStorage.setItem("presets", JSON.stringify([{kind: "speech", name: "French", model: "kokoro", key: "kokoro:f32",
              values: {voice: "af_heart", language: "fr-fr"}, format: "wav"}])),
            Storage.prototype.setItem = () => {}, window.before = true, location.reload(), true)""")  # the page keeps its own when it closes
        until("!window.before && document.readyState === 'complete'")
        pick("kokoro")
        until("""(ask => (window.asked = [], window.fetch = async (url, options) => {
            if (String(url).endsWith("/v1/generate")) asked.push(JSON.parse(options.body));
            return ask(url, options);
          }, true))(window.fetch)""")
        for voice, name, language in (("ef_dora", "Dora", "es"), ("ff_siwis", "Siwis", "fr")):
            if language == "fr":
                until("!document.querySelector('#go[data-act=stop]')")
                click('[data-preset="French"]')
            until(f"document.querySelector('#c-voice').innerText.startsWith('{name}') && document.querySelector('#f-language').value === '{language}'")
            generate()
            asked = until("asked.length && asked.pop().params")
            assert asked["voice"] == voice and "language" not in asked, asked
        until("!document.querySelector('#go[data-act=stop]')")
        # Another language is another voice. The Japanese ones need another precision.
        fill("#f-language", "en-US", "change")
        until("document.querySelector('#c-voice').innerText.startsWith('Heart')")
        assert until("[...document.querySelector('#f-language').options].map(o => o.value).join()") == "en-US,en-GB,es,fr,hi,it,pt-BR,zh"
        assert until("document.querySelectorAll('#voices [data-voice]').length") == 49
        until("document.querySelector('#voices').textContent.includes('Japanese voices need the f32-multilingual precision')")
        until("(document.querySelectorAll('#settings, #fields details').forEach(part => part.open = true), true)")
        fill('#fields [data-precision="kokoro"]', "f32-multilingual", "change")
        until("document.activeElement.dataset.precision === 'kokoro'")
        fill("#f-language", "ja", "change")
        until("document.querySelector('#c-voice').innerText.startsWith('Alpha')")
        fill('#fields [data-precision="kokoro"]', "q8_0", "change")
        until("document.querySelector('#c-voice').innerText.startsWith('Heart') && document.querySelector('#f-language').value === 'en-US'")
        fill("#f-language", "es", "change")
        until("document.querySelector('#c-voice').innerText.startsWith('Dora')")
        click('#voices [data-voice="bf_emma"]')
        until("document.querySelector('#f-language').value === 'en-GB'")
        fill("#f-language", "en-US", "change")
        until("document.querySelector('#c-voice').innerText.startsWith('Heart')")
        generate()
        asked = until("asked.length && asked.pop().params")
        assert asked["voice"] == "af_heart" and "language" not in asked, asked

        # Breeze cannot copy a voice without the words of the recording, and says so before anything is asked.
        until("!document.querySelector('#go[data-act=stop]')")
        pick("breeze")
        until(f"""(input => input && (files => (files.items.add(new File([new Uint8Array({list(short_sound())})], "ann.wav")), input.files = files.files,
                  input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector("#ref"))""")
        until("document.querySelector('#ref-text')?.placeholder === 'This model needs them'")
        fill("#ref-text", " ")
        generate()
        until("document.querySelector('#alert').innerText.includes('This model needs the words spoken in your recording.')")
        assert until("String(asked.length)") == "0"
        fill("#ref-text", "Good morning.")
        generate()
        assert until("asked.length && asked.pop().params")["reference_text"] == "Good morning."
        # So does a voice that was saved without its words.
        until("!document.querySelector('#go[data-act=stop]')")
        click('[data-voices="remove"]')
        click('#voices [data-copy="Wordless"]')
        generate()
        until("document.querySelector('#alert').innerText.includes('The voice Wordless was saved without its words.')")
        assert until("String(asked.length)") == "0"
        until("!document.querySelector('#go[data-act=stop]')")
        until("(document.querySelector('#alert').replaceChildren(), true)")
        fill("#text", "Hello.\nGood morning.")
        click("#line-mode")
        until("document.querySelector('#alert').innerText.includes('The voice Wordless was saved without its words.')")
        assert until("String(asked.length)") == "0"
        # Qwen3-TTS copies the sound of the voice alone.
        until("!document.querySelector('#go[data-act=stop]')")
        pick("qwen3-tts-base")
        click('#voices [data-copy="Wordless"]')
        generate()
        assert until("asked.length && asked.pop().params")["voice"] == "Wordless"

        # VoiceDesign starts with a description.
        until("!document.querySelector('#go[data-act=stop]')")
        pick("qwen3-tts-design-1.7b")
        until("document.querySelector('#f-instructions').value === 'A calm, warm female voice.'")
        generate()
        assert until("asked.length && asked.pop().params")["instructions"]

        # Moonshine writes while a person speaks.
        until("(location.hash = 'transcribe', document.querySelector('#mic-title').textContent === 'Live microphone')")


def page_design(router):
    """Design a voice is offered where a model takes a description. Each try has a new seed and no voice to copy, and
    Keep this voice saves a result's sound and its words."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    part = b'--v\r\nContent-Disposition: form-data; name="'
    expect_ok(router.request("/v1/audio/voices", part + b'name"\r\n\r\nAnna\r\n' + part + b'text"\r\n\r\nHello.\r\n' + part
                             + b'audio_sample"; filename="a.wav"\r\n\r\n' + silence(2) + b"\r\n--v--\r\n", "multipart/form-data; boundary=v"))
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def fill(selector, text):
            until(f"""(el => el && (el.value = {json.dumps(text)}, el.dispatchEvent(new Event("input", {{bubbles: true}})), true))(
                      document.querySelector({json.dumps(selector)}))""")

        def pick(model):
            click("#c-model")
            click(f'#menu [data-pick="{model}"]')

        def asked():
            request = until("asked.length && asked.shift()")
            until("!document.querySelector('#go[data-act=stop]') && !!document.querySelector('#player #tool-voice')")
            return request

        box = lambda: until("document.querySelector('#design-text').value + '|'")[:-1]
        until("!!document.querySelector('#c-model')")  # the page is there: what is set before that is lost with it
        # Every request for speech is answered with four seconds of sound, as a file or as a stream of samples.
        until("""(ask => (window.asked = [], window.fetch = async (url, options) => {
            if (!String(url).endsWith("/v1/generate")) return ask(url, options);
            if (window.refuse) return Response.json({error: {message: "Unsupported instruct items", hint: ""}}, {status: 400});
            const request = JSON.parse(options.body), size = 4 * 24000 * 2, head = new DataView(new ArrayBuffer(44));
            asked.push(request);
            const word = (at, text) => [...text].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0)));
            word(0, "RIFF"), word(8, "WAVE"), word(12, "fmt "), word(36, "data");
            [[4, 36 + size], [16, 16], [24, 24000], [28, 48000], [40, size]].forEach(([at, n]) => head.setUint32(at, n, true));
            [[20, 1], [22, 1], [32, 2], [34, 16]].forEach(([at, n]) => head.setUint16(at, n, true));
            return new Response(new Blob(request.params.stream ? [new Uint8Array(size)] : [head, new Uint8Array(size)]), {headers: {"content-type": "audio/wav"}});
          }, true))(window.fetch)""")
        pick("kokoro")
        until("document.querySelector('#c-voice') && !document.querySelector('#c-design') && document.querySelector('#design').hidden")

        pick("qwen3-tts-design-1.7b")
        click("#c-design")
        until("!document.querySelector('#design').hidden && document.querySelector('#design').innerText.includes('Licence: Apache-2.0')")
        assert box() == "A calm, warm female voice."
        assert until("String(document.querySelectorAll('[data-design-trait]').length)") == "0"
        click('[data-design-starter="1"]')
        description = "A clear, confident female news anchor who speaks at a steady pace."
        assert box() == description and until("document.querySelector('#f-instructions').value") == description
        fill("#text", "")
        click("#design-go")
        first = asked()
        assert first["params"]["instructions"] == description and isinstance(first["params"]["seed"], int), first
        assert first["prompt"].startswith("Hello there."), first
        until("document.querySelector('#design-go').textContent === 'Try again with a new seed'")
        fill("#text", "Good [laugh] morning to you.")
        click("#design-go")
        second = asked()
        assert second["prompt"] == "Good [laugh] morning to you." and second["params"]["seed"] != first["params"]["seed"], (first, second)
        # The box keeps the words for another try, and the seed of a try is not left in the settings.
        assert until("document.querySelector('#text').value") == "Good [laugh] morning to you."
        assert until("document.querySelector('#f-seed').value + '|'") == "|"

        click("#player #tool-voice")
        until("document.querySelector('#keep-voice').open")
        assert until("document.querySelector('#keep-voice-words').value") == "Good morning to you."
        assert "4.0 s long" in until("document.querySelector('#keep-voice-note').textContent")
        fill("#keep-voice-name", "Designed")
        click("#keep-voice-save")
        until("!document.querySelector('#keep-voice').open")
        words = expect_ok(router.request("/v1/audio/voices/Designed"))["text"]
        assert words == "Good morning to you.", words

        click('[data-design-model="omnivoice"]')
        until("document.querySelector('#design').innerText.includes('Non-commercial use only: CC BY-NC')")
        click('#voices [data-copy="Designed"]')
        for trait in ("female", "young adult", "british accent", "male"):
            click(f'[data-design-trait="{trait}"]')
        assert box() == "male, young adult, british accent"
        assert until("[...document.querySelectorAll('[data-design-trait][aria-pressed=true]')].map(b => b.dataset.designTrait).join()") == "male,young adult,british accent"
        click("#design-go")
        third = asked()
        # A designed voice copies none, and the chosen one stays chosen.
        assert third["params"]["instructions"] == "male, young adult, british accent", third
        assert "voice" not in third["params"] and not third.get("inputs"), third
        assert "Designed" in until("document.querySelector('#c-voice').innerText")
        # A try that fails puts no sample into an empty script box, and offers no voice to keep.
        fill("#text", "")
        fill("#design-text", "a cheerful pirate")
        until("(window.refuse = true)")
        click("#design-go")
        until("document.querySelector('.problem')?.textContent.includes('Unsupported instruct items') && !document.querySelector('#go[data-act=stop]')")
        assert until("document.querySelector('#text').value + '|'") == "|"
        assert until("document.querySelector('#design-go').textContent") == "Try this voice"
        assert "Keep this voice" not in until("document.querySelector('#design-status').textContent")
        click("#design [data-design-close]")
        until("document.querySelector('#design').hidden")


def silence(seconds):
    data = bytes(seconds * 32000)
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(data), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(data)) + data


def page_rename_voice(router):
    """On a phone, a saved voice is renamed, exported and added again from its file, and keeps its words and recording."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    words, sound = "First line.\nSecond: \u00fcber.", silence(1)
    part = lambda name, value: b'--v\r\nContent-Disposition: form-data; name="%s"; filename="a"\r\n\r\n%s\r\n' % (name, value)
    expect_ok(router.request("/v1/audio/voices", b'--v\r\nContent-Disposition: form-data; name="name"\r\n\r\nAnna\r\n'
                             + part(b"text", words.encode()) + part(b"audio_sample", sound) + b"--v--\r\n",
                             "multipart/form-data; boundary=v"))
    saved = lambda: [v["id"] for v in expect_ok(router.request("/v1/audio/voices"))["voices"] if v.get("saved")]
    with in_browser(browser, f"http://127.0.0.1:{router.port}/") as until:
        until.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})

        def click(selector):
            until(f"(el => el && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def key(name, code):
            for kind in ("keyDown", "keyUp"):
                until.send("Input.dispatchKeyEvent", {"type": kind, "key": name, "code": name, "windowsVirtualKeyCode": code})

        click("#c-voice")
        click("#voice-sheet [data-voices=ask-name]")
        until("document.activeElement?.id === 'voice-new-name'")
        key("Escape", 27)
        time.sleep(0.5)
        assert until("String(!!document.querySelector('#voice-sheet:popover-open #voice-ask-name'))") == "true", \
            "Escape shut the sheet, not only the renaming"
        assert until("String([...document.querySelectorAll('#voice-sheet .saved-voice > *')].every(el => el.getBoundingClientRect().right <= 390))") == "true", \
            "a button of the chosen voice is off the screen"
        click("#voice-ask-name")
        until("(field => field && (field.value = 'Grandma', true))(document.querySelector('#voice-new-name'))")
        key("Enter", 13)
        until("!!document.querySelector('#v-Grandma') && !document.querySelector('#v-Anna')")
        assert saved() == ["Grandma"], saved()

        # An export that fails says so inside the sheet, which lies over the page's own note.
        until("""(window.real = fetch, window.fetch = (path, options) => String(path).endsWith('/audio')
                  ? Promise.resolve(Response.json({error: {message: 'no recording', hint: ''}}, {status: 500})) : real(path, options), true)""")
        click("#voice-sheet [data-voices=export]")
        until("document.querySelector('#voice-sheet .problem')?.textContent.includes('no recording')")
        until("(window.fetch = real, true)")

        until("""(window.made = [], URL.createObjectURL = (make => blob => (made.push(blob), make.call(URL, blob)))(URL.createObjectURL),
                  HTMLAnchorElement.prototype.click = () => {}, true)""")
        click("#voice-sheet [data-voices=export]")
        until("made.some(blob => blob.type === 'application/json')")
        until("made.at(-1).text().then(text => window.exported = text), true")
        exported = until("window.exported")
        expect_ok(router.send("DELETE", "/v1/audio/voices/Grandma"))
        until(f"""(input => input && (files => (files.items.add(new File([{json.dumps(exported)}], "grandma.voice.json")), input.files = files.files,
                  input.dispatchEvent(new Event("change", {{bubbles: true}})), true))(new DataTransfer()))(document.querySelector("#ref"))""")
        until("document.querySelector('#voice-name')?.value === 'Grandma'")
        click("#voice-save")
        until("!!document.querySelector('#v-Grandma') && !document.querySelector('#voice-name')")
    assert expect_ok(router.request("/v1/audio/voices/Grandma"))["text"] == words
    assert get(router, "/v1/audio/voices/Grandma/audio")[2] == sound


def page_find_across(router):
    """Find in transcript finds a phrase that runs from one timed line into the next, and marks both parts."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#transcribe") as until:
        until("!!document.querySelector('#file:not(:disabled)')")  # before this, the page may still be replaced
        # The fake runner writes no words, so the page is given a transcript of two lines.
        until("""(real => window.fetch = (path, options) => {
            if (!String(path).startsWith('/v1/audio/transcriptions')) return real(path, options);
            const done = {type: 'transcript.text.done', text: 'the quick brown fox jumps',
                          segments: [{start: 0, end: 1, text: ' the quick brown'}, {start: 1, end: 2, text: ' fox jumps'}]};
            return Promise.resolve(options.body.get('stream') ? new Response('data: ' + JSON.stringify(done) + '\\n\\n') : Response.json(done));
        })(window.fetch), true""")
        until(f"""(input => input && !input.disabled && (files => {{
            const sound = Uint8Array.from(atob("{base64.b64encode(silence(1)).decode()}"), c => c.charCodeAt(0));
            for (const name of ['first.wav', 'talk.wav']) files.items.add(new File([sound], name, {{type: "audio/wav"}}));
            input.files = files.files; input.dispatchEvent(new Event("change", {{bubbles: true}})); return true;
        }})(new DataTransfer()))(document.querySelector("#file"))""")
        until("""document.querySelectorAll('#transcripts button').length === 2 &&
                 document.querySelectorAll('#paper [data-line]').length === 2 && !!document.querySelector('#clear-transcript:enabled')""")
        until("""(field => field && (field.value = 'brown fox', field.dispatchEvent(new Event('input', {bubbles: true})), true))(document.querySelector('#find-transcript'))""")
        until("document.querySelector('#transcript-find output').textContent !== ''")
        found = until("document.querySelector('#transcript-find output').textContent + ': ' + [...document.querySelectorAll('#paper mark')].map(m => m.textContent).join('|')")
        assert found == "1 of 1: brown|fox", found

        # Clear closes the view, never an edit, and leaves the corrected take in history.
        until("""(window.takeId = document.querySelector('#transcripts [aria-current=true]').id,
                  document.querySelector('#tool-edit').click(), true)""")
        until("!document.querySelector('#clear-transcript') && !!document.querySelector('#paper [contenteditable]')")
        until("""(line => { line.textContent = 'Corrected'; line.dispatchEvent(new Event('input', {bubbles: true}));
                            document.querySelector('#tool-edit').click(); return true; })(document.querySelector('#paper [data-line]'))""")
        # Close while retry and play read asynchronously. Reopening must not restart either request.
        until("""(window.plays = [], HTMLMediaElement.prototype.play = function() { plays.push(this); return Promise.resolve(); },
                  document.querySelector('#tool-again').click(), document.querySelector('#tool-play').click(),
                  document.querySelector('#clear-transcript').click(), true)""")
        until("""!!document.querySelector('#paper .paper-empty') && document.querySelector('#player').hidden &&
                 !document.querySelector('#transcripts [aria-current=true]') && document.activeElement.matches('#mic-action button, #file')""")
        until("(document.getElementById(takeId).click(), true)")
        until("document.querySelector('#paper [data-line]')?.textContent === 'Corrected'")
        until("(document.querySelector('#tool-play').click(), true)")
        until("plays.length && plays[0].hasAttribute('src')")
        assert until("plays.length") == 1
        assert until("document.querySelectorAll('#transcripts button').length") == 2
        # The player belongs to the previous transcript after changing the selection.
        until("(document.querySelector('#transcripts button:not([aria-current=true])').click(), true)")
        until("document.querySelector('#transcripts [aria-current=true]').id !== takeId")
        until("(document.querySelector('#clear-transcript').click(), true)")
        until("!plays[0].hasAttribute('src') && !!document.getElementById(takeId)")


def virtual_mac(router):
    """The Metal package where the GPU is the virtual one of a macOS virtual machine: the CPU takes everything."""
    # `pull` compares files with their pins and downloads what differs, so the pack is the stand-in host's one real file.
    (router.files / Mirror.asset).write_bytes(Mirror.payload)
    listed = {model["id"]: model for model in expect_ok(router.request("/v1/models"))["data"]}[VOICE]
    assert (listed["device"], listed["devices"]) == ("cpu", ["cpu"]), listed
    system = expect_ok(router.request("/v1/system"))
    assert [d["id"] for d in system["devices"]] == ["cpu"] and system["device"]["id"] == "cpu", system
    assert system["virtual_gpu"] is True, system
    said = "models run on the CPU: this virtual machine's GPU cannot run them"
    assert router.log.read_text().count(said) == 1, router.log.read_text()
    say = {"model": VOICE, "input": "hello"}
    assert expect_ok(router.request(SPEECH, say))["port"] == expect_ok(router.request(SPEECH, {**say, "device": "cpu"}))["port"]
    refusal = "the GPU of this virtual machine cannot run the models"
    for query in (router.request(SPEECH, {**say, "device": "metal"}), router.request("/v1/models?device=metal")):
        assert expect_error(query, 400)["message"] == refusal

    def command(*args, **environment):
        return subprocess.run([str(router.cli), *args], capture_output=True, text=True, timeout=20,
                              env={**router.start["env"], **environment})

    for args in (["serve", "--port", str(router.port), "--device", "metal"], ["run", VOICE, "hi", "--device", "metal"],
                 ["pull", VOICE, "--device", "metal"]):
        refused = command(*args)
        assert refused.returncode == 2 and refused.stderr.count("error:") == 1 and refusal in refused.stderr, (args, refused)
    note = "runs on the CPU: this virtual machine's GPU cannot run it"
    pulled = command("pull", VOICE)
    assert pulled.returncode == 0 and pulled.stderr.count(note) == 1, pulled
    pulled = command("pull", "whisper")  # it runs on the CPU on every Mac
    assert pulled.returncode == 0 and "virtual machine" not in pulled.stderr, pulled
    # A real Mac's GPU is named and used as before.
    real = {key: value for key, value in router.start["env"].items() if key != "MULTIMODAL_TEST_VIRTUAL_GPU"}
    pulled = subprocess.run([str(router.cli), "pull", VOICE, "--device", "metal"], capture_output=True, text=True,
                            timeout=20, env=real)
    assert pulled.returncode == 0 and "CPU" not in pulled.stderr, pulled
    assert router.mirror.ranges == [], "a pull downloaded something"
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#create") as until:
        until("""document.querySelector('#run-target').textContent === 'CPU'""")
        until("""(document.querySelector('#run-target').click(), true)""")
        until("""document.querySelector('#menu.hardware:popover-open')?.textContent.includes('virtual machine') &&
                 [...document.querySelectorAll('#menu [data-hardware]')].every(b => b.dataset.hardware !== 'metal')""")


def page_old_card(router):
    """A card too old for a model's GPU precision, and a processor precision that main memory does not hold: the page
    still offers the model, on the processor."""
    listed = {model["id"]: model for model in expect_ok(router.request("/v1/models"))["data"]}[VOICE]
    assert (listed["device"], listed["devices"]) == ("cuda:0", ["cpu"]), listed
    assert not any(precision["available"] for precision in listed["precisions"]), listed
    assert all("missing_runner" not in p for p in listed["precisions"]), listed
    refused = expect_error(router.request("/v1/models/pull", {"model": VOICE + ":small"}), 400)  # nor does `pull` take it
    assert "not available on CUDA" in refused["message"], refused
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
        row = f"""document.querySelector('#rows [data-run-on="{VOICE}"]')?.closest("li")"""
        text = until(f"{row}?.textContent")
        assert "Choose Processor under Run on" in text and "Not for this device" not in text, text
        # A new filter should clear the search but keep the list of recent requests.
        until("""(document.querySelector('#requests').open = true, !!document.querySelector('#requests li'))""")
        until("""(document.querySelector('[data-filter=image]').click(), document.querySelector('#find').value = 'absent',
                 document.querySelector('#find').dispatchEvent(new Event('input', {bubbles: true})), true)""")
        # Search finds it before anything is chosen.
        until("""document.dispatchEvent(new KeyboardEvent("keydown", {key: "k", ctrlKey: true, bubbles: true})),
                 !!document.querySelector("#go-to")""")
        until(f"""(field => (field.value = {json.dumps(listed["name"])}, field.dispatchEvent(new Event("input", {{bubbles: true}})),
                   [...document.querySelectorAll("#places [role=option]")].some(place => place.textContent === {json.dumps(listed["name"] + "Choose Processor")})))
                   (document.querySelector("#go-to"))""")
        # Search a task, license and model name in one go, without changing the device.
        until("""location.hash = "create", document.querySelector("#c-model") && document.querySelector("#alert").textContent.includes(
                 "Choose Processor under Run on, in Settings.")""")
        until("""(document.querySelector('#c-model').click(), true)""")
        until("""(field => (field.focus(), field.value = 'MIT qwen-3 clone', field.dispatchEvent(new Event('input', {bubbles:true})),
                 document.activeElement === field))(document.querySelector('#model-find'))""")
        until(f"""document.querySelector('#menu [data-catalog="{VOICE}"] small')?.textContent === "Choose Processor" &&
                 !!document.querySelector('#menu [data-how-model="{VOICE}"]')""")
        until(f"""(document.querySelector('#menu [data-catalog="{VOICE}"]').click(), true)""")
        until(f"""location.hash === '#models' && document.querySelector('#find').value === '{VOICE}' &&
                 document.activeElement === {row} && document.querySelector('#rows [data-run-on="{VOICE}"]').value === ''""")
        # Run on is an explicit choice. It survives the round trip via Add a model.
        until(f"""(field => (field.value = 'cpu', field.dispatchEvent(new Event('change', {{bubbles:true}})), true))
                 (document.querySelector('#rows [data-run-on="{VOICE}"]'))""")
        until(f"""!!document.querySelector('#rows [data-pull="{VOICE}:small"]')""")
        until("""location.hash = "create", document.querySelector('#create:not([hidden]) #go[data-act="pull-go"]') != null""")
        until("""(document.querySelector('#c-model').click(), document.querySelector('#menu [data-act=more-models]').click(), true)""")
        until(f"""location.hash === "#models" && document.querySelector("#find")?.value === "" &&
                 document.activeElement.matches('[data-filter=speech][aria-pressed=true]') &&
                 !!document.querySelector('#requests[open] li') &&
                 !document.querySelector('#menu:popover-open') && !!document.querySelector('#rows [data-pull="{VOICE}:small"]')""")
        # A match outside Speech opens a search, not an exact model ID or a new editor.
        until("""location.hash = "create", !!document.querySelector('#create:not([hidden]) #c-model')""")
        until("""(document.querySelector('#text').value = 'Draft', document.querySelector('#c-model').click(), true)""")
        until("""(field => (field.focus(), field.value = 'FL ux', field.dispatchEvent(new Event('input', {bubbles:true})),
                 field.dispatchEvent(new KeyboardEvent('keydown', {key:'ArrowDown', bubbles:true})),
                 document.activeElement.matches('#model-list [data-act=all-matches]')))(document.querySelector('#model-find'))""")
        until("""(document.activeElement.click(), true)""")
        until("""location.hash === '#models' && document.querySelector('#find').value === 'FL ux' &&
                 document.activeElement.matches('[data-filter=all][aria-pressed=true]') &&
                 !!document.querySelector('#model-row-flux') && document.querySelector('#text').value === 'Draft'""")
        until("""(document.querySelector('[data-filter=speech]').click(), !!document.querySelector('#rows [data-act=all-matches]'))""")
        until("""(document.querySelector('#rows [data-act=all-matches]').click(), !!document.querySelector('#model-row-flux'))""")
        until("""(field => (field.value = 'absent', field.dispatchEvent(new Event('input', {bubbles:true})),
                 document.querySelector('#rows [data-act=clear-model-search]').click(),
                 document.activeElement === field && !field.value && !!document.querySelector('#model-row-flux')))(document.querySelector('#find'))""")

        # The header follows the model's Run on setting. Models has no active task.
        until("""(document.querySelector('#run-target').click(), true)""")
        until("""document.querySelector('#menu.hardware:popover-open')?.textContent.includes('Open a task') &&
                 !document.querySelector('#menu [data-hardware]:enabled')""")
        until.send("Emulation.setDeviceMetricsOverride", {"width": 320, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        until("""location.hash = 'create', innerWidth === 320 && !!document.querySelector('#create:not([hidden]) #go[data-act="pull-go"]') &&
                 document.querySelector('#run-target').textContent === 'CPU'""")
        until("""(document.querySelector('#run-target').click(), true)""")
        until("""document.activeElement.matches('[data-hardware=cpu][aria-pressed=true]') &&
                 document.querySelector('#menu.hardware').textContent.includes('Devices available to the server') &&
                 document.querySelectorAll('#menu [data-hardware]:disabled').length === 2 &&
                 document.querySelector('[data-hardware="cuda:0"]:disabled')?.textContent.includes("Big GPU") &&
                 document.querySelector('[data-hardware="cuda:1"]:disabled')?.textContent.includes("No compatible")""")
        until("""(document.querySelector('[data-hardware="cuda:0"] b').textContent = 'LongGPUName'.repeat(20), true)""")
        until("""['main > header', '#menu'].every(selector => {
                 const el = document.querySelector(selector);
                 return el.scrollWidth <= el.clientWidth + 1 && el.getBoundingClientRect().right <= innerWidth + 1;
                 })""")
        # Skip both incompatible cards. Auto restores the old card's blocked state.
        until("""(document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key:'ArrowUp', bubbles:true})),
                 document.activeElement.dataset.hardware === '')""")
        until("""(document.activeElement.click(), true)""")
        until("""document.activeElement.id === 'run-target' && document.querySelector('#alert').textContent.includes('Choose Processor') &&
                 document.querySelector('#fields [data-run-on]')?.value === ''""")
        until("""(document.querySelector('#run-target').click(), true)""")
        until("""document.activeElement.matches('[data-hardware=""][aria-pressed=true]')""")
        until("""(document.querySelector('[data-hardware=cpu]').click(), true)""")
        until("""document.querySelector('#fields [data-run-on]')?.value === 'cpu' &&
                 !!document.querySelector('#go[data-act="pull-go"]') && document.querySelector('#text').value === 'Draft'""")
        # Leave CPU and its precision intact if refreshing the automatic listing fails.
        hold_device_change(until)
        until("""(document.querySelector('#menu [data-hardware=""]').click(), true)""")
        until("""!!window.finishSwitch && !!document.querySelector('#go[data-act="pull-go"]:disabled')""")
        until("""(document.querySelector('#go').click(), finishSwitch(false), true)""")
        until("""document.querySelector('#note').textContent.includes('Could not switch hardware') &&
                 document.querySelector('#fields [data-run-on]')?.value === 'cpu' &&
                 document.querySelector('#fields [id^=p-]')?.textContent.startsWith('small') &&
                 !!document.querySelector('#go[data-act="pull-go"]:enabled') && document.querySelector('#text').value === 'Draft'""")
        assert until("""JSON.stringify(performance.getEntriesByType('resource').map(e => new URL(e.name).pathname)
                     .filter(path => ['/v1/generate', '/v1/models/pull'].includes(path)))""") == "[]"


def page_offload(router):
    """A model that does not fit the card: the page offers to stream its weights, and names that in the request."""
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    small = "document.querySelector('#alert').textContent.includes('this graphics card has 8.6 GB')"
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#images") as until:
        until(f"{small} && document.querySelector('#f-offload')?.checked === false")
        until("(document.querySelector('#alert [data-act=save-memory]').click(), true)")
        until(f"!({small}) && !document.querySelector('[data-act=save-memory]') && document.querySelector('#f-offload').checked")
        until("(document.querySelector('#f-offload').click(), true)")  # off again: the server's own setting
        until(f"{small} && !!document.querySelector('[data-act=save-memory]')")
        until("(document.querySelector('#f-offload').click(), true)")
        until(f"!({small})")
        (router.files / Mirror.asset).write_bytes(Mirror.payload)
        until("(window.old = true, location.reload(), true)")
        until("!window.old && !!document.querySelector('#go[data-act=create]') && !!document.querySelector('#f-offload')")
        until("(box => box.checked || (box.click(), false))(document.querySelector('#f-offload'))")
        until("(document.querySelector('#c-model').click(), document.querySelector('#menu [data-how-model=flux]').click(), true)")
        until("document.querySelector('#how-body').textContent.includes(' --device cuda:0 --offload 8GB')")
        until("(document.querySelector('#how-model').close(), true)")
        until("""(send => (window.fetch = (to, options) => { if (String(to).endsWith("/v1/generate")) window.sent = options.body; return send(to, options); }, true))(window.fetch)""")
        until("""(box => (box.value = "a kite", box.dispatchEvent(new Event("input", {bubbles: true})), document.querySelector('#go[data-act=create]').click(), true))(document.querySelector("#text"))""")
        sent = json.loads(until("window.sent"))
        assert (sent["model"], sent["offload"]) == ("flux:q8_0", "8GB"), sent


def page_no_gpu(router):
    """nvidia-smi fails on a CUDA package: the server still names the GPU's precision as the default, and the page offers
    the one that runs."""
    listed = next(m for m in expect_ok(router.request("/v1/models"))["data"] if m["id"] == VOICE)
    assert listed["default_precision"] == "ternary", listed
    assert [p["id"] for p in listed["precisions"] if p["available"]] == ["q8_0"], listed
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
        until(f"""!!document.querySelector('#rows [data-pull="{VOICE}:q8_0"]')""")
        until("""location.hash = "create", !!document.querySelector('#go[data-act="pull-go"]')""")
        # The hardware list says why the card is not used, where this server was built to look for one.
        note = expect_ok(router.request("/v1/system")).get("gpu_note")
        assert bool(note) == (sys.platform == "linux" and os.uname().machine == "x86_64"), note
        if note:
            until("document.querySelector('#run-target').click(), true")
            said = until("document.querySelector('#menu').textContent")
            assert "nvidia-smi fails or does not answer here" in said, said


def page_license(router):
    """What a license allows is said before a download, in the page and on the command line. A model that is not for
    business use is marked, and the page asks once before its first download. The command line does not ask."""
    listed = {m["id"]: m for m in expect_ok(router.request("/v1/models"))["data"]}
    assert listed["omnivoice"]["license_terms"] == "noncommercial" and listed[VOICE]["license_terms"] == "open", listed
    use = listed["omnivoice"]["license_use"]
    assert use == "For non-commercial use only. Not for business.", use
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser:
        with in_browser(browser, f"http://127.0.0.1:{router.port}/#models") as until:
            row = "document.querySelector('#model-row-omnivoice')"
            pulls = "performance.getEntriesByType('resource').filter(e => e.name.endsWith('/v1/models/pull')).length"
            asked = "document.querySelector('#license-ask').open"
            # The same line stands by the Download button of the model that is chosen, if its license limits use.
            def choose(model):
                until("(b => b && (b.click(), true))(document.querySelector('#c-model'))")
                until(f"""(b => b && (b.click(), true))(document.querySelector('#menu [data-pick="{model}"], #menu [data-catalog="{model}"]'))""")

            until(f"!!{row}")  # the page is up
            until("(location.hash = 'create', true)")
            until("!!document.querySelector('#bar #c-model')?.offsetParent")
            choose("omnivoice")
            until(f"document.querySelector('#bar #license-line')?.textContent === {json.dumps(use)}")
            until("(location.hash = 'models', true)")
            until(f"{row}?.querySelector('.tag')?.textContent === 'Non-commercial'")
            assert use in until(f"{row}.textContent")
            assert until(f"!document.querySelector('#model-row-{VOICE} .tag')")
            for answer in ("", "download"):
                until(f"(el => el && (el.click(), true))({row}.querySelector('[data-pull]'))")
                until(asked)
                assert use in until("document.querySelector('#license-ask').textContent")
                assert until(f"String({pulls})") == "0"
                until(f"""(document.querySelector('#license-ask button[value="{answer}"]').click(), true)""")
                until("!" + asked)
            until(f"{pulls} === 1")
            until(f"!!{row}.querySelector('[data-open]')")  # it is here
            until("(location.hash = 'create', true)")  # and no line by a button that has nothing to download
            until("!!document.querySelector('#bar #c-model')?.offsetParent && !document.querySelector('#license-line')")
    else:
        print("no browser here: the page was not opened")
    # Said before a download, and not again when the model is here. Quiet runs do not say it.
    for home, quiet, said in (("terms", [], True), ("terms", [], False), ("quiet", ["--json"], False)):
        env = dict(router.start["env"], MULTIMODAL_HOME=str(Path(router.start["env"]["MULTIMODAL_HOME"]).with_name(home)))
        result = subprocess.run([str(router.cli), "pull", "omnivoice", *quiet], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=30, env=env)
        assert result.returncode == 0, result
        assert (f"license  CC BY-NC: {use}\n" in result.stderr) == said, result


SETUP_MODELS = ("kitten-tts-2-gguf", "kitten-tts-mini-0.8", "parakeet", "z-image-turbo", "wan2.1-t2v-1.3b")


def page_setup(router, small=False):
    """A new install gets one screen: what this computer has and one model for each task, with a verdict. Nothing is
    downloaded without a press, one press gets all that fit, each download has its own Cancel, a skipped screen stays
    away but for the hardware list, and a downloaded model is chosen on its screen."""
    system = expect_ok(router.request("/v1/system"))
    card, invites = system["device"]["id"] != "cpu", "waitlist" in system
    named = lambda model: json.loads((REAL_CATALOG / f"{model}.json").read_text(encoding="utf-8"))["name"]
    name = named("kitten-tts-2-gguf" if card else "kitten-tts-mini-0.8")
    models = [named(model) for model in ("parakeet", "z-image-turbo", "wan2.1-t2v-1.3b")]
    # On the processor alone the picture and video models are very slow, and on the small card the video one has no room.
    fitting = ["speech", "transcription", "image", "video"] if card and not small else \
        ["speech", "transcription", "image"] if card else ["speech", "transcription"]
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        return print("no browser here: the page was not opened")
    with in_browser(browser, f"http://127.0.0.1:{router.port}/") as until:
        def click(selector):
            until(f"(el => el && !el.disabled && (el.click(), true))(document.querySelector({json.dumps(selector)}))")

        def reload(then="(true)"):
            until(f"({then}, window.old = true, location.reload(), true)")
            until("!window.old && !!document.querySelector('#go')")

        shown = "!document.querySelector('#setup').hidden && document.querySelector('#setup h2')?.textContent"
        hidden = "document.querySelector('#setup').hidden"
        pulls = "performance.getEntriesByType('resource').filter(e => e.name.endsWith('/v1/models/pull')).length"
        fits = "document.documentElement.scrollWidth <= innerWidth && document.querySelector('main').scrollWidth <= innerWidth"
        of = lambda kind: f"document.querySelector('#setup [data-kind={kind}]')?.textContent"
        running = "[...document.querySelectorAll('#setup [data-kind]')].filter(c => c.querySelector('progress')).map(c => c.dataset.kind).join()"
        until.send("Emulation.setDeviceMetricsOverride", {"width": 360, "height": 740, "deviceScaleFactor": 1, "mobile": True})
        assert until(shown) == name
        headings = until("[...document.querySelectorAll('#setup [data-kind] h2')].map(h => h.textContent).join('|')")
        assert headings == "|".join([name, *(models[:2] if small else models)]), headings
        facts = until("document.querySelector('#setup dl').textContent")
        assert "Multimodal.cpp can use" in facts and "Free disk space" in facts and ("None is used" in facts) != card, facts
        for kind in fitting:
            said = until(of(kind))
            assert "q8_0" not in said and "Download size: " in said and "License: " in said and "fit: uses about" in said.lower(), said
        for kind in ("image", "video"):
            said = until(of(kind))
            assert ("one picture can take several minutes" if kind == "image" else "a one-second clip can take more than half an hour") in said or card, said
        if small:
            said = until(of("video"))
            assert "Video models might not run on this computer. Needs about 3.2 GB of memory" in said, said
            assert until("!document.querySelector('#setup-download-video')")
        assert until(fits) and until(f"String({pulls})") == "0"
        click("#setup-skip")
        until(hidden + " && !!document.querySelector('#go')")
        reload()
        assert until(hidden)

        click("#run-target")
        click('#menu [data-setup="open"]')
        assert until(shown) == name
        click("#setup-close")
        until(hidden)
        click("#privacy")  # opens Settings at its Privacy part
        said = until("document.activeElement.id === 'settings-privacy' && document.querySelector('#setup').textContent")
        assert "Hugging Face" in said and "no usage statistics" in said and "PostHog" not in said, said
        assert ("Cloud invite" in said) == invites, said
        assert "Unless you run a model in KittenML Cloud" in said and "“Use in cloud”): your text, recordings, pictures" in said, said
        assert "mac-ani.jkcoxson.com" in said and "deviceboxhq.com" in said, said
        click("#to-playground")  # the same screen as before: no hashchange
        until(hidden)

        reload("localStorage.clear()")  # as new again
        until(shown)
        # One press starts every one that fits, and each shows how far it is and can be stopped.
        click("#setup-all")
        until(f"{running} === {json.dumps(','.join(fitting))}")
        assert until(f"String({pulls})") == str(len(fitting)) and until(fits)
        until("/^\\d+%$/.test(document.querySelector('#setup [data-percent]')?.textContent)")
        click("#setup-cancel-speech")
        until("!!document.querySelector('#setup-download-speech') && !!document.querySelector('#setup-cancel-transcription')")
        if len(fitting) > 2:
            click("#setup-cancel-all")
        else:
            click("#setup-cancel-transcription")
        until(f"{running} === ''")
        click("#setup-all")
        until(f"{running} === {json.dumps(','.join(fitting))}")
        router.mirror.flow.set()
        # The stand-ins share one file, so the other tasks can turn out to be downloaded too.
        until(f"{json.dumps(fitting)}.every(kind => document.querySelector('#setup-use-' + kind))")
        assert until("!document.querySelector('#setup-all')") and until(fits)
        if "image" in fitting:
            click("#setup-use-image")
            until(f"location.hash === '#images' && {hidden} && document.querySelector('#bar').textContent.includes({json.dumps(models[1])})")
            until("(location.hash = 'create', true)")
        else:
            click("#setup-skip")  # Continue
        note = until(hidden + " && !document.querySelector('#chosen').hidden && document.querySelector('#chosen').textContent")
        assert f"We chose {name} for this computer." in note and ("Multimodal.cpp Cloud" in note) == invites, note
        assert until("document.querySelector('#c-model').textContent").strip() == name and until(fits)
        # The note takes its own room: it covers no tab, and not the setup screen when that is opened again.
        for width, height in ((1280, 860), (360, 740)):
            until.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 860})
            until("[...document.querySelectorAll('#switch a')].every(a => (r => a.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)))(a.getBoundingClientRect()))")
        click("#run-target")
        click('#menu [data-setup="open"]')
        until(shown)
        assert until("!document.querySelector('#chosen').getClientRects().length")
        click("#setup-close")
        until(hidden + " && !!document.querySelector('#chosen').getClientRects().length")
        if invites:
            click("#chosen-invite")
            until("document.querySelector('#access-dialog').open")
            click("#access-close")
        else:
            assert until("!document.querySelector('#chosen-invite')")
        click("#chosen-close")
        until("document.querySelector('#chosen').hidden")
        reload()
        assert until(hidden + " && document.querySelector('#chosen').hidden")
        settings_screen(router, until, click, system, name)


def settings_screen(router, until, click, system, name):
    """Settings holds what is not about one request: the computer, storage, other apps, privacy, look and version."""
    hidden = "document.querySelector('#setup').hidden"
    text = "document.querySelector('#setup').textContent"
    fits = "document.documentElement.scrollWidth <= innerWidth && document.querySelector('main').scrollWidth <= innerWidth"
    click("#go")  # one result, so there is a history
    until("!!document.querySelector('[id^=\"t-\"] time')?.textContent")
    click("#to-settings")
    said = until(f"document.querySelector('#setup-title')?.textContent === 'Settings' && {text}.includes('Results: 1') && {text}")
    assert f"127.0.0.1:{router.port}/v1" in said and "claude mcp add multimodal -- multimodal mcp" in said, said
    assert system["version"] in said and f"Models up to {system['max_memory_gb']:.1f} GB together" in said, (system, said)
    assert until(fits) and until("document.querySelector('#where').textContent === 'Settings'")
    assert until("[...document.querySelectorAll('#sidebar [aria-current]')].map(e => e.id).join()") == "to-settings"
    assert until(f"[...document.querySelectorAll('#setup .links a')].some(a => a.href === {json.dumps(system['repository'])})")
    example = until("[...document.querySelectorAll('#setup pre')].map(e => e.textContent).find(t => t.includes('/v1/audio/speech'))")
    with closing(http.client.HTTPConnection("127.0.0.1", router.port, timeout=20)) as conn:  # the example works
        conn.request("POST", "/v1/audio/speech", example[example.index("-d '") + 4:example.rindex("' -o")],
                     {"Content-Type": "application/json"})
        assert conn.getresponse().status == 200, example
    assert '"response_format":"wav"' in example, example  # the default is MP3, and the example saves a .wav

    click("#setup-open")  # Run setup again
    until(f"document.querySelector('#setup-title').textContent === 'This computer' && document.querySelector('#setup h2').textContent === {json.dumps(name)}")
    click("#setup-close")
    until(hidden)

    # A screen opened from Settings has its own heading, not the one of Settings that is now hidden.
    for screen, title in (("images", "Images"), ("transcribe", "Speech to text"), ("create", "Text to speech")):
        click("#to-settings")
        until("!document.querySelector('#setup').hidden && !!document.querySelector('#setup .head h1')")
        click(f"#to-{screen}")
        until(f"{hidden} && document.querySelector('#create .head h1').textContent === {json.dumps(title)}")

    click("#to-settings")
    theme = until("document.documentElement.dataset.theme")
    click("#setup-theme")
    until(f"document.documentElement.dataset.theme !== {json.dumps(theme)} && document.querySelector('#setup-theme').textContent === 'Switch to {theme}'")
    assert until("document.querySelector('#setup-language').value + document.querySelector('#setup-language').options.length") == "en4"
    click("#setup-clear")
    until(f"{text}.includes('Delete the history in this browser (1)?')")
    click("#setup-clear-no")
    until("!!document.querySelector('#setup-clear') && !!document.querySelector('[id^=\"t-\"]')")
    click("#setup-clear")
    click("#setup-clear-yes")
    until(f"{text}.includes('Empty') && document.querySelector('#setup-clear').disabled && !document.querySelector('[id^=\"t-\"]')")
    click("#setup-models")
    until(f"location.hash === '#models' && {hidden} && !document.querySelector('#models').hidden")


def main():
    case, cli, runner, release_file = sys.argv[1:]
    h3 = {"server_config": {"backend": "minimax-h3-image", "options": {"offload": "auto"}}}
    ltx = {"server_config": {"backend": "edge-ltx", "options": {"max_vram_gb": 23.3}}}
    zimage = {"server_config": {"backend": "z-image"}}
    def batched(seats, asked):
        setting = {"max_inflight": seats, "options": {"max_batch": seats}}
        knob = {"max_batch": {"type": "int", "min": 1, "max": 8, "server": "max_batch", "load": True}}
        return ["--set", f"max_batch={asked}"], {"server_config": setting, "configured": VOICE, "params": knob}

    checks = {
        "batch_seats": (lambda router: batch_seats(router, 2), *batched(4, 2)),
        "one_batch_seat": (lambda router: batch_seats(router, 1), *batched(1, 8)),
        "routing": (routing, [], {"missing": {"ltx"}, "preview_fixture": True}),
        "preview_routing": (preview_routing, [], {"preview_fixture": True}),
        "video_preview_routing": (video_preview_routing, [], {"preview_fixture": True}),
        "idle": (idle, ["--keep-alive", "1s"], {}),
        "lru": (lru, ["--max-memory", "3GB"], {}),
        "budget": (budget, ["--max-memory", "2.5GB"], {}),
        "oversize": (oversize, ["--max-memory", "0.5GB"], {}),
        "keep_alone": (lambda router: keep_loaded(router, "1"), ["--max-memory", "0.5GB"], {}),
        "keep_shared": (lambda router: keep_loaded(router, "0"), ["--max-memory", "100GB"], {}),
        "streaming": (streaming, [], {}),
        "queue": (queue, [], {"queue_limit": 24}),
        "buffered_upload_lifetime": (buffered_upload_lifetime,
                                     ["--device", "cpu", "--allow-origin", "https://app.example.com:8443"],
                                     {"real": ("tinyasr",), "queue_limit": 24}),
        "two_seats": (two_seats, [], {"server_config": {"max_inflight": 2}}),
        "video_alone": (video_alone, [], {"upscaler": True}),
        "recording_seats": (recording_seats, [], {"server_config": {"max_inflight": 2}, "configured": "whisper"}),
        "cpu_recording_seats": (lambda router: recording_seats(router, 48), [],
                                {"server_config": {"cpu_max_inflight": 2}, "configured": "whisper"}),
        "cpu_seats": (cpu_seats, [], {"server_config": {"cpu_max_inflight": 2}, "configured": VOICE}),
        "overload": (overload, [], {"queue_limit": 24}),
        "trust": (trust, [], {}),
        "crash": (crash, [], {"crash": RUNNERS["ltx"]}),
        "stuck": (stuck, [], {}),
        "oom_retry": (recover_load, [], {"pressure": "oom"}),
        "exit_retry": (recover_load, [], {"pressure": "exit"}),
        "voices_disabled": (voices_disabled, ["--models", "whisper"], {}),
        "voices_unpulled": (voices_unpulled, [], {"missing": {VOICE}}),
        "sano_catalog": (sano_catalog, ["--models", "sano", "--device", "cpu"], {"real": ("sano",), "mirror": True}),
        "sano_auto_device": (sano_auto_device, ["--models", "sano"], {"real": ("sano",), "gpus": True, "nvidia_card": True}),
        "sano_server_pinned_device": (sano_server_pinned_device, ["--models", "sano", "--device", "cuda:0"],
                                       {"real": ("sano",), "gpus": True, "nvidia_card": True}),
        "sano_first_setup": (sano_first_setup, ["--models", "sano", "--device", "cpu"], {"real": ("sano",)}),
        "threads": (lambda router: threads(router, None), [], {"gpus": True, "streams": True}),
        "threads_served": (lambda router: threads(router, 1), ["--threads", "1"], {"gpus": True, "streams": True}),
        "threads_fixed": (threads_fixed, [], {"gpus": True, "turbo": True}),
        "offload": (lambda router: offload(router, None), [], {"gpus": True, "streams": True}),
        "offload_served": (lambda router: offload(router, "auto"), ["--offload", "auto"], {"gpus": True, "streams": True}),
        "offload_limited": (offload_limited, ["--max-memory", "6GB"], {"gpus": True, "streams": True}),
        "offload_offered": (offload_offered, [], {"gpus": True, "server_config": {"kind": "image", "backend": "edge-wan"}, "needs": 0}),
        "offload_fixed": (offload_fixed, ["--offload", "8GB"], {"gpus": True, "streams": "flux-image-3"}),
        "offload_size": (lambda router: offload(router, {"device_budget_mib": 7629}), ["--offload", "8GB"], {"gpus": True, "streams": True}),
        "websocket": (websocket, [], {}),
        "image_form": (image_form, [], {}),
        "share_device": (share_device, [], {}),
        "share_device_budget": (share_device_budget, ["--max-memory", "5GB"], {}),
        "generic_text_encoder": (generic_text_encoder, [], {"text_encoder": True, "mirror": True}),
        "server_text_encoder": (server_text_encoder, ["--text-encoder", "q4_k"], {"text_encoder": True, "mirror": True}),
        "load_option": (load_option, [], h3),
        "changed_files": (changed_files, [], {"self_checked": True}),
        "recording_load_option": (recording_load_option, [], {"whisper_weights": True}),
        "serve_set": (serve_set, ["--set", "lanes=5", "--set", "pack_weights=on"], {}),
        "h3_budget": (lambda router: h3_budget(router, {"offload": "auto"}), [], h3),
        "h3_budget_given": (lambda router: h3_budget(router, {"offload": {"device_budget_mib": 14336}}), ["--max-memory", "14GiB"], h3),
        "h3_budget_all": (lambda router: h3_budget(router, {"offload": {"device_budget_mib": 14336}, "resident_denoising_layers": 50}),
                          ["--max-memory", "14GiB"], {"server_config": {**h3["server_config"], "options": {"offload": "none"}}}),
        # The video models keep their own limit, or the lower one of the server. The others take a size when they need it.
        "offload_auto": (lambda router: h3_budget(router, {"max_vram_gb": 14, "offload": "auto"}),
                         ["--offload", "auto", "--max-memory", "14GiB"], ltx),
        "offload_auto_own_limit": (lambda router: h3_budget(router, {"max_vram_gb": 23.3, "offload": "auto"}),
                                   ["--offload", "auto", "--max-memory", "30GiB"], {**ltx, "needs": 40}),
        "offload_auto_unknown": (lambda router: h3_budget(router, {"offload": {"device_budget_mib": 8192}}),
                                 ["--offload", "auto", "--max-memory", "8GiB"], {**zimage, "needs": 0}),
        "offload_own_limit": (lambda router: offload_unchanged(router, ("40GB", "26GB", "auto"), {"max_vram_gb": 23.3, "offload": "auto"}),
                              ["--offload", "auto", "--max-memory", "40GB"], {**ltx, "needs": 23.25}),
        "offload_own_budget": (lambda router: offload_unchanged(router, ("100GB", "16GB", "auto"), {"offload": {"device_budget_mib": 14336}}),
                               ["--max-memory", "14GiB"], h3),
        # MiniMax-H3 fills the free memory of the card, and with "none" the video engine keeps no limit.
        "offload_fills": (lambda router: offload_lowers(router, "7GB", 6675), [], {**h3, "needs": 5}),
        "offload_none": (lambda router: offload_lowers(router, "7GB", 6675), ["--offload", "none"], {**ltx, "needs": 5}),
        "offload_rounded": (lambda router: offload_unchanged(router, ("300MB", "1GB", "auto"), {"offload": {"device_budget_mib": 476}}),
                            ["--offload", "500MB"], {**zimage, "needs": 12}),
        "offload_auto_fits": (lambda router: h3_budget(router, {"offload": "auto"}),
                              ["--offload", "auto", "--max-memory", "8GiB"], {**zimage, "needs": 5}),
        "port_taken": (port_taken, [], {}),
        "ready_signs": (ready_signs, [], {}),
        "ps_stop": (ps_stop, [], {}),
        "ps_stop_zero": (ps_stop_zero, ["--keep-alive", "0"], {}),
        "ps_stop_loading": (ps_stop_loading, [], {}),
        "interrupt": (interrupt, [], {"mirror": True}),
        "run": (run_uses_server, [], {"mirror": True}),
        "terminal_output": (terminal_output, [], {"missing": {VOICE}, "mirror": True}),
        "bare_name": (bare_name, [], {"several": True, "missing": {"whisper"}, "gpus": True, "text_encoder": True, "mirror": True}),
        "playground": (playground, [], {"missing": {VOICE, "whisper"}, "mirror": True}),
        "run_playground": (run_playground, [], {"mirror": True}),
        "run_refused": (run_refused, ["--models", VOICE], {"mirror": True}),
        "run_short_card": (run_short_card, ["--models", VOICE], {"mirror": True, "short_card": True}),
        "ps_other_server": (ps_other_server, [], {}),
        "long_replies": (long_replies, [], {"missing": {"whisper"}, "mirror": True}),
        "endless_headers": (endless_headers, [], {}),
        "long_paths": (long_paths, [], {}),
        "deep_json": (deep_json, [], {}),
        "client_gone": (client_gone, [], {}),
        "client_gone_loading": (client_gone_loading, [], {}),
        "memory_gone_loading": (memory_gone_loading, ["--max-memory", "2GB"], {}),
        "upload_pause": (upload_pause, [], {}),
        "upload_headers": (upload_headers, [], {}),
        "memory": (memory, [], {}),
        "memory_larger": (lambda router: memory_larger(router, False), [], {"gpus": True, "larger": {}}),
        "memory_larger_streams": (lambda router: memory_larger(router, True), [],
                                  {"gpus": True, "larger": {"options": {"offload": "auto"}}}),
        "memory_larger_measured": (lambda router: memory_larger(router, True), [],
                                   {"gpus": True, "larger": {"source": "measured"}}),
        "low_memory_larger": (lambda router: low_memory_larger(router, False), ["--models", "whisper"],
                              {"gpus": True, "mirror": True, "larger": {"needs": 40}}),
        "low_memory_larger_measured": (lambda router: low_memory_larger(router, True), ["--models", "whisper"],
                                       {"gpus": True, "mirror": True, "larger": {"needs": 40, "source": "measured"}}),
        "gone_folder": (lambda router: memory_larger(router, True), [],
                        {"gpus": True, "larger": {"options": {"offload": "auto"}}}),
        "memory_load": (memory_load, [], {"pressure": "full"}),
        "websocket_deferred": (websocket_deferred, [], {"real": ["indic-conformer-nemo-hi"]}),
        "downloads": (downloads, [], {"missing": {VOICE, "whisper"}, "mirror": True}),
        "saved_voices": (saved_voices, ["--allow-origin", "chrome-extension://abc"], {"one_copies": True}),
        "page": (page, [], {"missing": {"ltx"}}),
        "virtual_mac": (virtual_mac, [], {"virtual_mac": True, "mirror": True}),
        "page_old_card": (page_old_card, [], {"gpus": True, "old_card": True, "missing": {VOICE}}),
        "page_offload": (page_offload, [], {"gpus": True, "streams": True, "card_mib": 8192, "sized": True, "missing": {"flux"}}),
        "page_no_gpu": (page_no_gpu, [], {"driver": FAILING_SMI, "nvidia_card": True, "missing": {VOICE}}),
        **{case: (page, [], {"real": SETUP_MODELS, "missing": {VOICE, "whisper", "flux", "ltx", *SETUP_MODELS},
                             "mirror": True, **more})
           for case, page, more in (("page_setup", page_setup, {}),
                                    ("page_setup_card", page_setup, {"gpus": True, "no_invites": True}),
                                    ("page_setup_small", lambda router: page_setup(router, small=True),
                                     {"gpus": True, "card_mib": 2048, "no_invites": True}))},
        "page_phone": (page_phone, [], {"copy_only": True, "sized": True}),
        "page_license": (page_license, [], {"real": ("omnivoice",), "missing": {"omnivoice"}, "mirror": True}),
        "page_rename_voice": (page_rename_voice, [], {"copy_only": True}),
        "page_find_across": (page_find_across, [], {}),
        "page_textfile": (page_textfile, [], {"real": ("kokoro",)}),
        "page_dictate": (page_dictate, [], {}),
        "page_dictate_unpulled": (page_dictate, [], {"missing": {"whisper"}}),
        "page_speech": (page_speech, [], {"real": (*SPEAKERS, "kitten-asr-tiny", "cohere-transcribe-2.0-nano", "kokoro")}),
        "defaults": (defaults, [], {"real": ("qwen3-tts-design-1.7b", "indic-conformer-nemo-hi")}),
        "page_files": (page_files, [], {"missing": {"whisper"}, "mirror": True, "sized": True}),
        "page_choices": (page_choices, [], {"real": ("kokoro", "breeze", "qwen3-tts-base", "qwen3-tts-design-1.7b", "moonshine-streaming-tiny"), "missing": {"whisper"}}),
        "page_design": (page_design, [], {"real": ("kokoro", "omnivoice", "qwen3-tts-design-1.7b")}),
        "limits": (limits, [], {"real": sorted(path.stem for path in REAL_CATALOG.glob("*.json"))}),
        "speech_fields": (speech_fields, [], {"real": ("omnivoice", "breeze", "drama", "mithi", "qwen3-tts-base",
                                                       "kitten-tts-nano-0.8", "sano")}),
        "live_turns": (lambda router: live_turns(router, 2), [], {"server_config": {"live_max_inflight": 2}, "configured": "whisper"}),
        "live_waits": (lambda router: live_turns(router, 1), [], {"queue_limit": 8}),
        "live_speakers": (live_speakers, [], {"gpus": True, "real": ("nemotron-3.5-asr-streaming", "nemotron-3-diarization", "parakeet")}),
        "live_speakers_memory": (live_speakers_memory, ["--max-memory", "2GB"], {"gpus": True, "real": ("nemotron-3.5-asr-streaming", "nemotron-3-diarization", "parakeet")}),
        "limits_devices": (limits_devices, [], {"gpus": True, "real": ("sano", "mithi", "chatterbox-turbo")}),
        "devices_late": (devices_late, [], {"driver": LATE_SMI}),
        "devices": (devices, [], {"gpus": True}),
        "devices_seats": (devices_seats, [], {"gpus": True}),
        # Where the stand-in for the CUDA driver says the opposite, a server that asked it would fail the test.
        "devices_hidden": (devices_hidden, [], {"short_card": True, "visible": ("-1", "GPU-one")}),
        "devices_hidden_empty": (devices_hidden, [], {"short_card": True, "visible": ("", "GPU-one")}),
        "devices_hidden_high": (devices_hidden, [], {"short_card": True, "visible": ("1", "")}),
        "devices_listed": (devices_listed, [], {"gpus": True, "visible": ("1,0", "GPU-slow,GPU-fast")}),
        "devices_asked": (lambda router: devices_asked(router, ("GPU, small [8 GB]", 8.59)), [], {"short_card": True}),
        "devices_asked_listed": (lambda router: devices_asked(router, ("GPU, small [8 GB]", 8.59)), [],
                                 {"short_card": True, "visible": ("0", "")}),
        "devices_asked_uuid": (lambda router: devices_asked(router, ("Big GPU", 25.76)), [], {"gpus": True, "visible": ("GPU-fast", "")}),
        "devices_asked_two": (lambda router: devices_asked(router, ("Big GPU", 25.76), ("Small GPU", 8.59)), [], {"gpus": True}),
        "devices_card": (lambda router: devices_held(router, "cuda:1", "Small GPU", ["cuda:0", "cpu"]),
                         ["--device", "cuda:1"], {"gpus": True}),
        "devices_cpu": (lambda router: devices_held(router, "cpu", None, ["cuda:0", "cuda:1"]),
                        ["--device", "cpu"], {"gpus": True}),
        "page_engine_stops": (page_engine_stops, [], {"sized": True, "mac": True}),
        "page_off": (page_off, ["--no-ui"], {}),
        "page_offline": (page_offline, [], {"missing": {"whisper"}, "mirror": True}),
        "page_errors": (page_errors, [], {"sized": True, "real": ("kokoro",)}),
        "page_reload": (page_reload, [], {"sized": True, "real": ("kokoro",)}),
        "page_two_downloads": (page_two_downloads, [], {"missing": {"whisper"}, "mirror": True}),
        "page_deleted": (page_deleted, [], {"real": ("kokoro",)}),
        "page_player": (page_player, [], {"real": ("kokoro",)}),
        "page_upscaling": (page_upscaling, [], {"real": ("real-esrgan-x4plus",)}),
        "page_time": (page_time, [], {}),
        "page_quiet": (page_quiet, [], {}),
        "page_prepared": (page_prepared, ["--device", "cpu"], {"converted_voice": ["cpu", "cuda"]}),
        "earlier_pack": (earlier_pack, [], {"earlier_voice": True, "missing": {VOICE}}),
        "page_missing_runner": (page_missing_runner, ["--device", "cpu"],
                                {"without_runners": {RUNNERS[VOICE], RUNNERS["flux"], RUNNERS["ltx"]}, "missing": {"flux"}, "sized": True}),
        "page_precision": (page_precision, [], {"two_precisions": True, "missing": {VOICE, "whisper", "flux", "ltx"}}),
        "page_text_encoder": (page_text_encoder, [], {"text_encoder": True, "sized": True}),
        "page_video_change": (page_video_change, [], {"gpus": True, "sized": True}),
        "page_media_settings": (page_media_settings, [], {"shipped_media": True}),
        "page_boxes": (page_boxes, [], {"shipped_media": True}),
        "page_draw": (page_draw, [], {"shipped_media": True}),
        "video_size": (video_size, [], {"shipped_media": True}),
        "page_steps": (page_steps, [], {"shipped_media": True}),
        "page_typing": (page_typing, [], {"shipped_media": True}),
        "page_same_request": (page_same_request, [], {"shipped_media": True}),
        "page_unavailable_pack": (page_unavailable_pack, ["--device", "cpu"],
                                  {"converted_voice": ["cuda"], "without_runners": {RUNNERS[VOICE]}}),
        "page_quiet_cloud": (page_quiet, [], {}),
        "page_cloud_stop": (page_cloud_stop, [], {"preview_fixture": True, "mirror": True, "missing": {VOICE, "whisper"}, "sized": True}),
        "page_destination": (page_destination, [], {"sized": True}),
        "default_budget": (default_budget, [], {}),
        "default_budget_mac": (default_budget, [], {"mac": True}),
        # Two 12 GiB cards: 24 GB together, and one of them alone for the server that only uses that one.
        "default_budget_cards": (default_budget, [], {"gpus": True, "card_mib": 12288}),
        "default_budget_card": (default_budget, ["--device", "cuda:1"], {"gpus": True, "card_mib": 12288}),
        "memory_turns": (memory_turns, ["--max-memory", "2GB"], {"missing": {"ltx"}, "queue_limit": 512}),
        "memory_batch": (memory_batch, ["--max-memory", "2GB"], {"crash": RUNNERS["ltx"]}),
        "memory_one_by_one": (memory_one_by_one, ["--max-memory", "2GB"], {}),
        "memory_session": (memory_session, ["--max-memory", "2GB"], {"queue_limit": 2}),
        "memory_gone": (memory_gone, ["--max-memory", "2GB"], {"queue_limit": 2}),
        "memory_limit": (memory_limit, ["--max-memory", "2GB"], {"queue_limit": 512, "server_config": {"max_inflight": 2}}),
        "memory_beside": (memory_beside, ["--max-memory", "3GB"], {"video_gb": 2.5}),
        "memory_kept": (memory_kept, [], {"server_config": {"max_inflight": 4, "cpu_max_inflight": 4}, "configured": VOICE}),
        "memory_kept_card": (memory_kept, [], {"gpus": True}),
        "memory_kept_mac": (memory_kept, [], {"mac": True, "server_config": {"max_inflight": 4}, "configured": VOICE}),
        "memory_dropped": (memory_dropped, [], {"mac": True, "server_config": {"max_inflight": 4}, "configured": VOICE}),
        "runner_ends": (runner_ends, [], {}),
        "busy_runner": (busy_runner, [], {}),
        "memory_unlisted": (memory_unlisted, ["--max-memory", "8GB"], {"unlisted": True}),
        "memory_shutdown": (memory_shutdown, ["--max-memory", "2GB"], {}),
        "memory_run": (memory_run, ["--max-memory", "2GB"], {"mirror": True}),
        "allowed_origin": (allowed_origin, ["--allow-origin", "chrome-extension://abc",
                                            "--allow-origin", "https://app.example.com:8443"], {}),
        "downloads_network": (downloads_network, ["--host", "0.0.0.0"], {}),
    }
    check, args, options = checks[case]
    if case == "ps_stop" and hasattr(os, "sched_setaffinity"):
        # On one core the client often goes on before the router does, which shows what is still busy after an answer.
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if case == "page_quiet":
        os.environ["MM_SERVE_TEST_CLOUD"] = ""  # set, but empty
    if case == "page_destination":
        os.environ["MM_SERVE_TEST_LOAD_MS"] = "3000"  # long enough to move the model while the first file runs
    if case in ("page_quiet_cloud", "page_cloud_stop", "page_destination"):
        stand_in = ThreadingHTTPServer(("127.0.0.1", 0), Cloud)
        threading.Thread(target=stand_in.serve_forever, daemon=True).start()
        os.environ["MM_SERVE_TEST_CLOUD"] = f"http://127.0.0.1:{stand_in.server_port}"
    if case == "busy_runner":
        os.environ["MM_SERVE_TEST_BACKLOG"] = "1"
    if case == "upload_pause":
        os.environ["MULTIMODAL_TEST_UPLOAD_PAUSE"] = "8"
    if case == "memory_limit":
        os.environ["MULTIMODAL_TEST_MEMORY_WAIT"] = "1"
    if case in ("memory_batch", "memory_one_by_one"):
        os.environ["MM_SERVE_TEST_LOAD_MS"] = "300"
    if case in ("upload_headers", "long_replies", "long_paths") and sys.platform == "linux":  # macOS refuses this
        import resource
        resource.setrlimit(resource.RLIMIT_STACK, (2 << 20, resource.getrlimit(resource.RLIMIT_STACK)[1]))
    release = json.loads(Path(release_file).read_text())
    # Keep the nested cache fixture paths within the Windows path limit.
    with tempfile.TemporaryDirectory(prefix="mm-serve-") as temp:
        here = os.getcwd()
        if case == "gone_folder":  # the folder that the server was started from is deleted while it runs
            os.mkdir(Path(temp) / "start")
            os.chdir(Path(temp) / "start")
        with Router(Path(cli), Path(runner), release, Path(temp), args, **options) as router:
            if case == "gone_folder":
                os.chdir(here)
                os.rmdir(Path(temp) / "start")
            check(router)


if __name__ == "__main__":
    main()
