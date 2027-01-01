"""Exercise the frontend through fake loopback runners without downloading weights."""

import argparse
import base64
from email import policy
from email.parser import BytesParser
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import inspect
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave


PCM = b"\x01\x00\x02\x00"
VOICE_RATE = 48000
CATALOG_RATE = 24000
PNG = b"\x89PNG\r\n\x1a\nfixture"
MP4 = b"\x00\x00\x00\x0cftypmp42"
ALIGNED = {"text": "hello world", "words": [{"word": "hello", "start": 0.08, "end": 0.4}, {"word": "world", "start": 0.4, "end": 0.8}]}
ESPEAK = "libespeak-ng.1.dylib" if sys.platform == "darwin" else "libespeak-ng.so.1"


def wav_bytes():
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, VOICE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(PCM)
    return data.getvalue()


def short_wav_inputs():
    truncated = wav_bytes()[:-2]
    streaming = truncated[:40] + b"\xff" * 4 + truncated[44:]
    return {"short.wav": truncated, "streaming.wav": streaming}


def whisper_gguf(*, version=3, architecture=b"whisper", ftype=None, file_type=None, architecture_last=False):
    def string(value):
        return struct.pack("<Q", len(value)) + value

    fields = []
    if architecture is not None:
        fields.append(string(b"general.architecture") + struct.pack("<I", 8) + string(architecture))
    if ftype is not None:
        fields.append(string(b"whisper.ftype") + struct.pack("<Ii", 5, ftype))
    if file_type is not None:
        fields.append(string(b"general.file_type") + struct.pack("<II", 4, file_type))
    if architecture_last:
        fields.reverse()
    header = struct.pack("<4sIQQ", b"GGUF", version, 1, len(fields)) + b"".join(fields)
    header += string(b"weight") + struct.pack("<IQQIQ", 2, 4, 4, 1, 0)  # one 4 x 4 F16 tensor
    return header + bytes(-len(header) % 32) + bytes(32)


class Runner(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, body, status=200):
        self.reply(json.dumps(body).encode(), "application/json", status)

    def stream(self, content_type, frames, pause=False, complete=True, pause_after=()):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for index, frame in enumerate(frames):
            self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            self.wfile.flush()
            if index == 0 and pause:
                deadline = time.monotonic() + 5
                while not Path("release-stream").exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
            if index in pause_after:
                time.sleep(1.2)  # the progress line starts after half a second
        if complete:
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.close_connection = True

    def do_GET(self):
        if self.path == "/health":
            self.json_reply({"status": "ok"})
        elif self.path == "/v1/models/fake-voice":
            self.json_reply({"sample_rate": VOICE_RATE})
        else:
            self.json_reply({"error": {"message": "unexpected GET " + self.path}}, 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            if os.environ.get("TEST_WEIGHTS_RECEIPT"):
                assert self.config_path.is_file(), "runner config was removed while the runner was live"
                assert os.environ["TEST_LOCAL_WEIGHT"].encode() not in body, "local weights path leaked into request"
            if self.path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
                self.transcribe(body)
            elif self.path == "/v1/audio/speech":
                self.speak(json.loads(body))
            elif self.path == "/v1/audio/music":
                request = json.loads(body)
                assert request["model"] == "fake-music" and request["prompt"] == "test prompt", request
                self.reply(wav_bytes(), "audio/wav")
            else:
                self.media(json.loads(body))
        except AssertionError as error:
            self.json_reply({"error": {"message": f"fixture rejected {self.path}: {error}"}}, 422)

    def speak(self, body):
        if body["model"] == "fake-copy":
            assert base64.b64decode(body["reference_audio_b64"]) == wav_bytes() and "voice" not in body, body
            assert body.get("reference_text", "own recording") == body["input"], body
            return self.reply(wav_bytes(), "audio/wav")
        if body["model"] == "fake-picky":
            assert body["reference_audio_b64"] and body["reference_text"] == "reference transcript", body
            return self.reply(wav_bytes(), "audio/wav")
        assert body["model"] == "fake-voice" and "weights" not in body, body
        if body["input"] in ("say this", "say it slowly", "say it when seen"):
            if body["input"] != "say this":
                Path("speaking").touch()
                give_up = time.monotonic() + 30
                # "when seen": the test removes the file after it has looked at this process.
                while time.monotonic() < give_up and (body["input"] == "say it slowly" or Path("speaking").exists()):
                    time.sleep(0.02)
            assert body.get("voice", "calm") == "calm", body
            return self.reply(wav_bytes(), "audio/wav")
        assert body["stream_format"] == "audio", body
        if body["input"] == "broken":
            self.stream("audio/pcm", [PCM[:2]], complete=False)
        elif body["stream"]:
            assert body["response_format"] == "pcm", body
            self.stream("audio/pcm", [PCM[:2], PCM[2:]], pause=body["input"] == "live")
        elif body["response_format"] == "pcm":
            self.reply(PCM, "audio/pcm")
        else:
            assert body["input"] == "read this from café", body
            assert body["voice"] == "calm" and body["speed"] == 0.85, body
            assert body["response_format"] == "wav", body
            assert base64.b64decode(body["reference_audio_b64"]) == wav_bytes(), body
            assert body["reference_text"] == "reference transcript", body
            self.reply(wav_bytes(), "audio/wav")

    def transcribe(self, body):
        mime = ("Content-Type: " + self.headers["Content-Type"] + "\r\n\r\n").encode()
        form = BytesParser(policy=policy.default).parsebytes(mime + body)
        parts = {}
        for part in form.iter_parts():
            name = part.get_param("name", header="content-disposition")
            parts[name] = part.get_payload(decode=True)
            if name == "file":
                assert parts[name] == short_wav_inputs().get(part.get_filename(), wav_bytes()), part.get_filename()
        assert "weights" not in parts, parts.keys()
        assert parts["model"] in (b"fake-whisper", b"fake-kitten-asr-tiny", b"fake-diar", b"fake-aligner") and "file" in parts, parts.keys()
        if parts["model"] == b"fake-diar":
            return self.json_reply({"text": "speaker_0", "segments": [{"speaker": "speaker_0", "start": 0.1, "end": 0.5}]})
        if "vad_threshold" in parts:
            assert parts["vad_threshold"] == b"0.6" and parts["vad"] == b"true", parts
        if "speaker_turns" in parts:  # of a recording list's part: the turns are on the part's clock
            turn = json.loads(parts["speaker_turns"])["turns"][0]
            assert (turn["start"], turn["end"]) == (0.1, 0.5), turn
            if parts["response_format"] == b"rttm":
                return self.reply(b"SPEAKER ref 1 0.100 0.400 <NA> <NA> speaker_0 <NA> <NA>\n", "text/plain")
            return self.reply(b"1\n00:00:00,100 --> 00:00:00,500\nspeaker_0: hello\n\n", "text/plain")
        if parts["model"] == b"fake-aligner":
            assert parts["response_format"] == b"verbose_json", parts
            assert json.loads(parts["control"]) == {"align_text": "hello world"}, parts
            return self.json_reply(ALIGNED)
        if self.path.endswith("translations"):
            assert parts["language"] == b"es" and parts["response_format"] == b"srt", parts
            self.reply(b"1\n00:00:00,000 --> 00:00:01,000\nhello\n", "text/plain")
        elif parts["stream"] == b"false":
            self.reply(b"hello world", "text/plain")
        else:
            assert parts["stream"] == b"true" and parts["response_format"] == b"text", parts
            if parts["model"] == b"fake-kitten-asr-tiny":
                delta = b'data: {"type":"transcript.text.delta","delta":"hello wrong"}\n\n'
                snapshot = b'data: {"type":"transcript.text.snapshot","text":"hello world"}\n\n'
                final = b'data: {"type":"transcript.text.done","text":"hello world again"}\n\n'
                self.stream("text/event-stream", [delta, snapshot[:20], snapshot[20:], final])
                return
            delta = b'data: {"type":"transcript.text.delta","delta":"hello"}\n\n'
            final = b'data: {"type":"transcript.text.done","text":"hello world"}\n\n'
            self.stream("text/event-stream", [delta[:12], delta[12:], final])

    def media(self, body):
        if self.path == "/v1/images/upscale":
            assert body["model"] == "fake-upscaler" and base64.b64decode(body["image"]) == PNG, body
            assert body["response_format"] == "b64_json" and "prompt" not in body, body
            self.json_reply({"image_b64": base64.b64encode(PNG + b"x%d" % body["repeats"]).decode()})
            return
        assert body["prompt"] == "a kite" and body["response_format"] == "b64_json", body
        if self.path == "/v1/clips":
            if body["model"] in ("fake-ltx-2.5-distilled", "fake-ltx-2.5-dev"):
                if body.get("task") == "retake":
                    assert base64.b64decode(body["video_reference"]) == MP4, body
                self.json_reply({"video_b64": base64.b64encode(MP4).decode()})
                return
            assert body["model"] == "fake-video", body
            if body.get("stream"):  # a terminal follows the steps
                time.sleep(1.2)
                steps = [b'data: {"type":"video_generation.progress","step":%d,"steps":4}\n\n' % n for n in (0, 2)]
                result = {"type": "video_generation.completed", "b64_json": base64.b64encode(MP4).decode()}
                self.stream("text/event-stream", [*steps, b"data: " + json.dumps(result).encode() + b"\n\n"], pause_after=(0, 1))
                return
            assert body["num_frames"] == 9, body
            assert body["task"] == "i2v" and base64.b64decode(body["image"]) == PNG, body
            assert "stream" not in body, body
            self.json_reply({"video_b64": base64.b64encode(MP4).decode()})
        else:
            assert body["model"] == "fake-image" and body["seed"] in (42, -1), body
            if body.get("size") == "auto":
                assert "width" not in body and "output_resolution" not in body, body
            else:
                assert ("width" in body) == (body["output_resolution"] == 1024), body
            assert ("steps" in body) != ("sigmas" in body), body  # a schedule sets its own number of steps
            if self.path == "/v1/images/edits":
                assert base64.b64decode(body["image"]) == PNG, body
            else:
                assert self.path == "/v1/images/generations" and "image" not in body, body
            seed = 1234 if body["seed"] == -1 else body["seed"]
            picture = base64.b64encode(PNG).decode()
            reply = {"image_b64": picture, "effective": {"seed": seed}}
            if "n" in body:
                reply["data"] = [{"b64_json": picture, "seed": seed + index} for index in range(body["n"])]
            self.json_reply(reply)


def manifest(directory, model, kind, route, tasks, inputs, params, formats, stream=False):
    value = dict(
        schema="multimodal.model.v1",
        id=model,
        aliases=[],
        name=model,
        kind=kind,
        runner="fake",
        server_model="fake-" + model,
        route=route,
        license="MIT",
        inputs=inputs,
        params=params,
        tasks=tasks,
        outputs=dict(formats=formats, default=formats[0], stream=stream),
        features={},
        precisions={"f32": dict(backends=["cpu"], default_on=["cpu"], files=[])},
    )
    if kind == "speech":
        value["outputs"]["sample_rate"] = CATALOG_RATE
    (directory / (model + ".json")).write_text(json.dumps(value), encoding="utf-8")


def fixtures(root):
    catalog = root / "catalog"
    catalog.mkdir()
    text = dict(main=True, types=["txt"])
    image = dict(types=["png"])
    audio = dict(types=["wav"])
    manifest(catalog, "voice", "speech", "/v1/audio/speech", ["tts", "clone"],
             {"text": text, "ref_audio": dict(audio, tasks=["clone"]), "ref_text": dict(types=["txt"], tasks=["clone"])},
             {"voice": dict(type="string", flag="--voice"), "speed": dict(type="float")}, ["wav", "pcm"], True)
    manifest(catalog, "copy", "speech", "/v1/audio/speech", ["clone"], {"text": text, "ref_audio": dict(audio, tasks=["clone"])},
             {"ref_text": dict(type="string", server="reference_text")}, ["wav"])
    manifest(catalog, "picky", "speech", "/v1/audio/speech", ["tts", "clone"],
             {"text": text, "ref_audio": dict(audio, tasks=["clone"], required=True, precisions=["q8_0"], min_seconds=1,
                                              max_seconds=30, needs_words=True, server="reference_audio_b64"),
              "ref_text": dict(types=["txt"], tasks=["clone"], server="reference_text")},
             {"words": dict(type="string", server="reference_text")}, ["wav"])
    picky = json.loads((catalog / "picky.json").read_text())
    picky["precisions"]["q8_0"] = dict(backends=["cpu"], default_on=[], files=[])
    (catalog / "picky.json").write_text(json.dumps(picky), encoding="utf-8")
    manifest(catalog, "whisper", "transcription", "/v1/audio/transcriptions", ["transcribe", "translate"],
             {"audio": dict(audio, main=True)}, {"language": dict(type="string", flag="--language"),
                                                 "diarizer": dict(type="enum", values=["diar"], server="diarizer"),
                                                 "vad": dict(type="bool", server="vad"),
                                                 "vad_threshold": dict(type="float", min=0, max=1, server="vad_threshold")},
             ["text", "srt"], True)
    whisper = json.loads((catalog / "whisper.json").read_text())
    whisper.update(id="whisper-turbo", aliases=["whisper-local-test"], server_model="fake-whisper")
    pinned = "Whisper-Large-v3-Turbo-GGUF/whisper-large-v3-turbo-f32.gguf"  # pinned, so its download size is known
    whisper["precisions"]["f32"]["files"] = [pinned]
    whisper["precisions"]["f32"]["server_config"] = {"backend": "multimodal", "pack": "$file:" + pinned,
                                                     "revision": "pinned", "dtype": "fp32", "quant": "none"}
    half = pinned.replace("f32", "f16")
    whisper["precisions"]["f16"] = dict(backends=["cpu"], default_on=[], files=[half],
                                        server_config={"backend": "multimodal", "pack": "$file:" + half,
                                                       "revision": "pinned", "dtype": "fp16w+fp32acc", "quant": "none"})
    # The fake runner needs little memory. Keep the real download sizes from triggering host-dependent warnings.
    for precision in whisper["precisions"].values():
        precision["memory_gb"] = 0.1
    (catalog / "whisper-turbo.json").write_text(json.dumps(whisper))
    kokoro = json.loads((catalog / "voice.json").read_text())
    kokoro.update(id="kokoro", aliases=["tts-1"], precisions=whisper["precisions"])
    (catalog / "kokoro.json").write_text(json.dumps(kokoro))
    manifest(catalog, "diar", "transcription", "/v1/audio/transcriptions", ["transcribe"],
             {"audio": dict(audio, main=True)}, {}, ["verbose_json"])
    manifest(catalog, "kitten-asr-tiny", "transcription", "/v1/audio/transcriptions", ["transcribe"],
             {"audio": dict(audio, main=True)}, {"language": dict(type="string", flag="--language")}, ["text"], True)
    manifest(catalog, "aligner", "transcription", "/v1/audio/transcriptions", ["transcribe"],
             {"audio": dict(audio, main=True)}, {"align_text": dict(type="string", server="control.align_text")}, ["verbose_json", "srt"])
    manifest(catalog, "image", "image", "/v1/images/generations", ["t2i", "i2i"],
             {"prompt": text, "image": dict(image, tasks=["i2i"])},
             {"seed": dict(type="int", flag="--seed", default=42), "width": dict(type="int", default=512),
              "steps": dict(type="int", flag="--steps", default=4), "sigmas": dict(type="array", server="sigmas"),
              "height": dict(type="int", default=512), "output_resolution": dict(type="int", default=1024),
              "size": dict(type="size", flag="--size", values=["auto"])}, ["png"])
    manifest(catalog, "video", "video", "/v1/clips", ["t2v", "i2v"],
             {"prompt": text, "image": dict(image, tasks=["i2v"])},
             {"frames": dict(type="int", server="num_frames")}, ["mp4"])
    for ltx in ("ltx-2.5-distilled", "ltx-2.5-dev"):
        manifest(catalog, ltx, "video", "/v1/clips", ["t2v", "retake"],
                 {"prompt": text, "video": dict(types=["mp4"], tasks=["retake"], required_on=["retake"],
                                                 server="video_reference")}, {}, ["mp4"])
        path = catalog / (ltx + ".json")
        configured = json.loads(path.read_text(encoding="utf-8"))
        configured["precisions"]["f32"]["server_config"] = {"backend": "edge-ltx"}
        path.write_text(json.dumps(configured), encoding="utf-8")
    (root / "ref.mp4").write_bytes(MP4)
    manifest(catalog, "upscaler", "upscale", "/v1/images/upscale", ["upscale"], {"image": dict(image, main=True)},
             {"outscale": dict(type="float", min=0.1, max=16), "repeats": dict(type="int", default=1, min=1, max=4)}, ["png"])
    (root / "input.txt").write_text("read this from café", encoding="utf-8")
    (root / "ref.txt").write_text("reference transcript", encoding="utf-8")
    (root / "ref.wav").write_bytes(wav_bytes())
    (root / "ref.png").write_bytes(PNG)
    runner = root / "multimodal-server"
    runner.write_bytes(b"#!/usr/bin/env python3\n" + Path(__file__).read_bytes())
    runner.chmod(0o700)
    return catalog


def test(executable, root):
    env = dict(os.environ, MULTIMODAL_HOME=str(root / "cache"), MULTIMODAL_RUNNER_DIR=str(root),
               MULTIMODAL_CATALOG_DIR=str(fixtures(root)), MULTIMODAL_FFMPEG=shutil.which("true") or "/bin/true")
    options = dict(cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def cli(*args, code=0):
        result = subprocess.run([executable, "run", *args, "--device", "cpu"], timeout=15, **options)
        assert result.returncode == code, (args, result.stdout, result.stderr)
        if "--json" in args:
            assert result.stderr == b"", (args, result.stderr)
        else:
            assert b"\r" not in result.stderr and b"loading " not in result.stderr, result.stderr
        return result

    # The selected executable's definite negative refuses the retake without starting its model runner.
    probe, started = root / "retake-probe", root / "retake-started"
    env["TEST_RETAKE_PROBE"] = str(probe)
    env["TEST_RETAKE_STARTED"] = str(started)
    env["TEST_RETAKE_ANSWER"] = "negative"
    for ltx in ("ltx-2.5-distilled", "ltx-2.5-dev"):
        probe.unlink(missing_ok=True)
        denied = cli(ltx, "a kite", "--in", "video=ref.mp4", "-o", "denied.mp4", code=1)
        assert b"cannot edit videos" in denied.stderr and probe.exists() and not started.exists(), denied.stderr
        assert not (root / "denied.mp4").exists()
    # Old, malformed and affirmative probes fall through to the unchanged runner path.
    for answer in ("old", "malformed", "positive"):
        probe.unlink(missing_ok=True)
        started.unlink(missing_ok=True)
        env["TEST_RETAKE_ANSWER"] = answer
        cli("ltx-2.5-distilled", "a kite", "--in", "video=ref.mp4", "-o", f"{answer}.mp4")
        assert probe.exists() and started.exists() and (root / f"{answer}.mp4").read_bytes() == MP4
    # A custom catalog can retain the stock ID while selecting a different backend.
    custom = root / "catalog" / "ltx-2.5-distilled.json"
    original = custom.read_text(encoding="utf-8")
    changed = json.loads(original)
    changed["precisions"]["f32"]["server_config"]["backend"] = "custom-video"
    custom.write_text(json.dumps(changed), encoding="utf-8")
    probe.unlink(missing_ok=True)
    started.unlink(missing_ok=True)
    env["TEST_RETAKE_ANSWER"] = "negative"
    cli("ltx-2.5-distilled", "a kite", "--in", "video=ref.mp4", "-o", "custom.mp4")
    assert not probe.exists() and started.exists() and (root / "custom.mp4").read_bytes() == MP4
    custom.write_text(original, encoding="utf-8")
    # The capability probe must not run for an ordinary non-retake request.
    probe.unlink(missing_ok=True)
    started.unlink(missing_ok=True)
    env["TEST_RETAKE_ANSWER"] = "negative"
    cli("ltx-2.5-distilled", "a kite", "-o", "ordinary.mp4")
    assert not probe.exists() and started.exists() and (root / "ordinary.mp4").read_bytes() == MP4
    for key in ("TEST_RETAKE_PROBE", "TEST_RETAKE_STARTED", "TEST_RETAKE_ANSWER"):
        env.pop(key)

    result = cli("voice", "input.txt", "--task", "clone", "--in", "ref_audio=ref.wav",
                 "--in", "ref_text=ref.txt", "--voice", "calm", "--set", "speed=0.85", "-o", "spoken.wav")
    assert result.stdout == b"spoken.wav\n"
    assert [line.split()[0] for line in result.stderr.splitlines()] == [b"cached", b"loaded", b"speaking", b"wrote"]
    assert b"speaking 19 chars" in result.stderr
    assert (root / "spoken.wav").read_bytes() == wav_bytes()
    print("PASS speech clone, text file input, WAV output")

    if os.name == "posix":  # Windows plays with its own SoundPlayer
        players = root / "players"
        players.mkdir()
        env["PATH"], path = f"{players}:/usr/bin:/bin", env["PATH"]
        for name, script in (("afplay", "exit 1"), ("pw-play", "exit 1"), ("paplay", 'cp "$1" "$(dirname "$0")/heard.wav"'), ("aplay", "exit 1")):
            (players / name).write_text("#!/bin/sh\n" + script + "\n")
            (players / name).chmod(0o755)
        speak = ("voice", "input.txt", "--task", "clone", "--in", "ref_audio=ref.wav", "--in", "ref_text=ref.txt",
                 "--voice", "calm", "--set", "speed=0.85", "--play", "-o")
        cli(*speak, "it's loud.wav")
        assert (players / "heard.wav").read_bytes() == (root / "it's loud.wav").read_bytes()
        (players / "paplay").write_text("#!/bin/sh\nexit 1\n")
        failed = cli(*speak, "quiet.wav", code=1)
        assert b"cannot play quiet.wav" in failed.stderr and (root / "quiet.wav").is_file(), failed.stderr
        # Piped text is spoken as it arrives: each sentence is heard before the next is written, also after a
        # Chinese full stop with no space. A line break does not split one: three requests, three times the audio.
        (players / "paplay").write_text('#!/bin/sh\necho >> "$(dirname "$0")/played"\n')
        piped = [executable, "run", "voice", "--device", "cpu", "--play", "-o", "piped.wav"]
        with subprocess.Popen(piped, stdin=subprocess.PIPE, **options) as run:
            for heard, text in enumerate((b"A wrapped\nfirst sentence. ", "\u7b2c\u4e8c\u53e5\u3002".encode()), 1):
                run.stdin.write(text)
                run.stdin.flush()
                deadline = time.monotonic() + 15
                while not (players / "played").exists() or len((players / "played").read_bytes()) < heard:
                    assert time.monotonic() < deadline and run.poll() is None, "nothing was played while text was arriving"
                    time.sleep(0.02)
            out, err = run.communicate(b"And the last", timeout=15)
        assert run.returncode == 0 and out == b"piped.wav\n", (run.returncode, out, err)
        assert (players / "played").read_bytes() == b"\n\n\n", "three pieces were not played one each"
        with wave.open(str(root / "piped.wav"), "rb") as audio:
            assert audio.getframerate() == VOICE_RATE and audio.readframes(audio.getnframes()) == PCM * 3
        # The runner ends after the first sentence and another program opens its port: that one is sent nothing.
        env["TEST_RUNNER_PID"] = str(root / "runner")
        (players / "played").unlink()
        asked = []

        class Stranger(BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)

            do_POST = do_GET

        with subprocess.Popen([*piped[:-1], "ended.wav"], stdin=subprocess.PIPE, **options) as run:
            run.stdin.write(b"The first sentence. ")
            run.stdin.flush()
            deadline = time.monotonic() + 60
            while not (players / "played").exists():
                assert time.monotonic() < deadline and run.poll() is None, "the first sentence was not played"
                time.sleep(0.02)
            pid, port = map(int, (root / "runner").read_text().split())
            os.kill(pid, signal.SIGKILL)
            deadline = time.monotonic() + 15
            # A killed process closes its port a moment before the system reports that it has ended.
            state = ["ps", "-o", "stat=", "-p", str(pid)]
            while subprocess.run(state, capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z"):
                assert time.monotonic() < deadline, "the runner did not end"
                time.sleep(0.02)
            while True:
                try:
                    stranger = HTTPServer(("127.0.0.1", port), Stranger)
                    break
                except OSError:
                    assert time.monotonic() < deadline, "the port stayed taken"
                    time.sleep(0.02)
            with stranger:
                threading.Thread(target=stranger.serve_forever, daemon=True).start()
                _, err = run.communicate(b"The second.", timeout=15)
                stranger.shutdown()
        del env["TEST_RUNNER_PID"]
        assert run.returncode == 5 and not asked and b"signal 9" in err, (run.returncode, asked, err)
        # A line with nothing to say is not sent, long text without spaces is cut between characters, and with no
        # player the whole .wav is still written.
        (players / "paplay").write_text("#!/bin/sh\nexit 1\n")
        long_text = "a\n\n---\n\n" + "\u0e01" * 3000
        deaf = subprocess.run([*piped[:-1], "deaf.wav"], input=long_text.encode(), timeout=15, **options)
        assert deaf.returncode == 1 and b"cannot play deaf.wav" in deaf.stderr, deaf.stderr
        with wave.open(str(root / "deaf.wav"), "rb") as audio:
            said = audio.readframes(audio.getnframes())
        assert len(said) >= 2 * len(PCM) and said == PCM * (len(said) // len(PCM)), len(said)
        silent = subprocess.run([*piped[:-1], "silent.wav"], input=b" \n---\n", timeout=15, **options)
        assert silent.returncode == 1 and b"voice needs text to speak" in silent.stderr, silent.stderr
        assert not (root / "silent.wav").exists()
        env["PATH"] = path
        print("PASS --play")
    assert b"--play needs speech" in cli("whisper", "ref.wav", "--play", code=1).stderr

    missing = cli("copy", "her words", "--voice", "anna", code=1).stderr
    assert b"no saved voice 'anna'" in missing and b"NAME.wav" in missing and b"voices" in missing, missing
    (root / "cache" / "voices").mkdir(parents=True)
    (root / "cache" / "voices" / "anna.wav").write_bytes(wav_bytes())
    (root / "cache" / "voices" / "anna.txt").write_text("her words\n", encoding="utf-8")
    cli("copy", "her words", "--voice", "anna", "-o", "anna.wav")
    cli("copy", "his words", "--voice", "anna", "--set", "ref_text=his words", "-o", "anna.wav")
    cli("copy", "own recording", "--voice", "anna", "--in", "ref_audio=ref.wav", "-o", "anna.wav")
    assert b"saved voices: anna" in cli("copy", "her words", "--voice", "ana", code=1).stderr
    print("PASS saved voice by name")

    # One precision of this model copies a voice, and is chosen for it. What it cannot copy is refused before it loads.
    for seconds in (0.5, 5, 30.5):
        with wave.open(str(root / f"{seconds}.wav"), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", ""))
            audio.writeframes(b"\1\0" * int(8000 * seconds))
    recording = lambda name: ("--in", f"ref_audio={name}", "--in", "ref_text=ref.txt")
    for args, error in (((*recording("30.5.wav"),), b"error: the recording is 30.5 seconds long, and picky copies 1 to 30 seconds"),
                        ((*recording("0.5.wav"),), b"error: the recording is 0.5 seconds long, and picky copies 1 to 30 seconds"),
                        ((*recording("5.wav"),), None),
                        (("--in", "ref_audio=5.wav"), b"error: picky needs the words spoken in the recording"),
                        (("--in", "ref_audio=5.wav", "--set", "words= "), b"error: picky needs the words spoken in the recording")):
        result = cli("picky", "her words", *args, "-o", "picky.wav", code=0 if error is None else 1)
        assert b"picky:q8_0" in result.stderr if error is None else result.stderr.startswith(error), result.stderr
    refused = cli("picky:f32", "her words", *recording("5.wav"), "-o", "picky.wav", code=1).stderr
    assert refused.startswith(b"error: picky:f32 does not copy a voice\nhint: use picky:q8_0"), refused
    print("PASS the precision that copies a voice")

    result = cli("voice", "streamed", "--stream", "--json", "-o", "streamed.wav")
    assert json.loads(result.stdout)["sample_rate"] == VOICE_RATE
    assert (root / "streamed.wav").read_bytes() == wav_bytes()
    args = [executable, "run", "voice", "live", "--device", "cpu", "--stream", "-o", "-", "-q"]
    with subprocess.Popen(args, **options) as process:
        try:
            ready, _, _ = select.select([process.stdout], [], [], 10)
            assert ready and os.read(process.stdout.fileno(), 2) == PCM[:2] and process.poll() is None
        finally:
            (root / "release-stream").touch()
        out, error = process.communicate(timeout=10)
        assert (process.returncode, out, error) == (0, PCM[2:], b""), (out, error)
    print("PASS streamed WAV file and live PCM stdout before completion")

    result = cli("voice", "streamed", "--stream", "-o", "streamed.pcm")
    assert b"wrote    streamed.pcm   0.0 s, 48 kHz mono s16le" in result.stderr
    assert (root / "streamed.pcm").read_bytes() == PCM
    result = cli("voice", "buffered", "--json", "-o", "buffered.pcm")
    assert json.loads(result.stdout)["sample_rate"] == VOICE_RATE
    assert (root / "buffered.pcm").read_bytes() == PCM
    result = subprocess.run([executable, "show", "voice"], timeout=15, check=True, **options)
    assert b"24 kHz, mono s16le" in result.stdout
    result = subprocess.run([executable, "show", "voice", "--json"], timeout=15, check=True, **options)
    assert json.loads(result.stdout)["outputs"]["sample_rate"] == CATALOG_RATE
    print("PASS PCM sample rate in file output, run JSON and catalog show")

    (root / "keep.pcm").write_bytes(b"previous output")
    result = cli("voice", "broken", "--stream", "-o", "keep.pcm", "-q", code=5)
    assert result.stderr.startswith(b"error: could not read the runner response")
    assert (root / "keep.pcm").read_bytes() == b"previous output" and not list(root.glob("keep.pcm.part-*"))
    print("PASS truncated speech stream preserves previous output")

    cli("whisper", "ref.wav", "--task", "translate", "--language", "es", "-o", "translated.srt")
    assert (root / "translated.srt").read_text().endswith("hello\n")
    result = cli("whisper", "ref.wav", "--stream", "--json", "-o", "-")
    payload = json.loads(result.stdout)
    assert payload["text"] == "hello world" and payload["timings"]["first_output"] > 0
    cli("whisper", "ref.wav", "--set", "vad=true", "--set", "vad_threshold=0.6", "-o", "vad.txt")
    print("PASS multipart translation and streamed transcription JSON")

    weights = root / "local models" / "local-whisper.gguf"
    weights.parent.mkdir()
    weights.write_bytes(b"local fixture")
    receipt = root / "weights-config.json"
    env["TEST_WEIGHTS_RECEIPT"] = str(receipt)
    env["TEST_LOCAL_WEIGHT"] = str(weights)
    scratch = root / "cache" / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    old_tmp = env.get("TMPDIR")
    env["TMPDIR"] = str(scratch)
    local = cli("whisper-local-test:f32", "ref.wav", "--set", "weights=" + str(weights), "--json", "-o", "-")
    result = json.loads(local.stdout)
    assert result["cache_hit"] is None and result["precision"] is None and result["text"] == "hello world", result
    saved = json.loads(receipt.read_text())
    loaded = saved["config"]["models"][0]
    assert loaded["pack"] == str(weights) and not {"revision", "dtype", "quant"} & loaded.keys(), saved
    assert not Path(saved["directory"]).exists(), saved
    if os.name != "nt":
        assert saved["mode"] == 0o700 and saved["owner"] == os.geteuid(), saved
    many = cli("whisper-local-test:f32", "ref.wav", "ref.wav", "--set", "weights=" + str(weights), "--json", "-o", "-")
    results = [json.loads(line) for line in many.stdout.splitlines()]
    assert len(results) == 2 and all(item["cache_hit"] is None and item["precision"] is None and
                                     item["text"] == "hello world" for item in results), results
    assert not Path(json.loads(receipt.read_text())["directory"]).exists()
    # Only an explicit precision that conflicts with unambiguous Whisper metadata stops the run.
    args = ("ref.wav", "--set", "weights=" + str(weights), "-o", "-")
    f16 = whisper_gguf(ftype=1, file_type=1)
    receipt.unlink()
    for model, data, tag in (("whisper-turbo:f32", whisper_gguf(version=2, ftype=1), b"f16"),
                             ("whisper-local-test:f32", whisper_gguf(file_type=1), b"f16"),
                             ("whisper-turbo:f32", f16, b"f16"),
                             ("whisper-turbo:f16", whisper_gguf(ftype=0), b"f32"),
                             ("whisper-turbo:f32", whisper_gguf(ftype=7, file_type=7), b"q8_0"),
                             ("whisper-turbo:f32", whisper_gguf(ftype=12, file_type=14), b"q4_k"),
                             ("whisper-turbo:f32", whisper_gguf(ftype=24, file_type=32), b"bf16")):
        weights.write_bytes(data)
        denied = cli(model, *args, code=1)
        assert b"whisper-turbo:" + tag in denied.stderr and not receipt.exists(), denied.stderr
    weights.write_bytes(f16)
    for model in ("whisper-turbo", "whisper-local-test:f16"):
        assert cli(model, *args).stdout.strip() == b"hello world"
    for data in (whisper_gguf(), whisper_gguf(architecture=None, ftype=1),
                 whisper_gguf(architecture=b"other", file_type=1), whisper_gguf(ftype=123, file_type=1),
                 whisper_gguf(ftype=1, file_type=0), whisper_gguf(ftype=0, file_type=1)):
        weights.write_bytes(data)
        assert cli("whisper-turbo:f32", *args).stdout.strip() == b"hello world"
    weights.write_bytes(b"local fixture")
    print("PASS explicit Whisper precision tags are checked against local GGUF metadata")
    receipt.unlink()
    for model in ("whisper-turbo", "whisper-local-test:f16"):
        weights.write_bytes(whisper_gguf(architecture=b"kokoro_tts", file_type=1, architecture_last=True))
        denied = cli(model, *args, code=1)
        assert b"for Kokoro" in denied.stderr and b"Whisper Turbo GGUF" in denied.stderr and not receipt.exists()
    weights.write_bytes(f16)
    for model in ("kokoro", "tts-1:f16"):
        denied = cli(model, "say this", "--set", "weights=" + str(weights), "-o", "local.wav", code=1)
        assert b"for Whisper" in denied.stderr and b"Kokoro GGUF" in denied.stderr and not receipt.exists()
    for kind, tag in ((1, b"f16"), (32, b"bf16"), (14, b"q4_k"), (None, b"f16")):
        weights.write_bytes(whisper_gguf(architecture=b"kokoro_tts", file_type=kind))
        denied = cli("tts-1:f32", "say this", "--set", "weights=" + str(weights), "-o", "local.wav", code=1)
        assert b"kokoro:" + tag in denied.stderr and not receipt.exists(), denied.stderr
    # The multilingual pack has 38 MB of embedded language files before its tensor headers.
    data = whisper_gguf(architecture=b"kokoro_tts")
    name = b"audiocpp.embedded_files.data"
    size = 38_543_468  # Keep the added field aligned to 32 bytes.
    with weights.open("wb") as out:
        out.write(data[:16] + struct.pack("<QQ", 2, len(name)) + name + struct.pack("<IIQ", 9, 0, size))
        out.seek(size, 1)
        out.write(data[24:])
    denied = cli("kokoro:f32", "say this", "--set", "weights=" + str(weights), "-o", "local.wav", code=1)
    assert b"kokoro:f16" in denied.stderr and not receipt.exists(), denied.stderr
    # Whisper's Q8_0 is not a Kokoro tag. Leave an unknown declaration to the runner.
    weights.write_bytes(whisper_gguf(architecture=b"kokoro_tts", file_type=7))
    cli("tts-1:f32", "say this", "--set", "weights=" + str(weights), "-o", "local.wav")
    # With no explicit tag the runner remains responsible for the supplied file.
    weights.write_bytes(whisper_gguf(architecture=b"kokoro_tts", file_type=1))
    local = cli("tts-1", "say this", "--set", "weights=" + str(weights), "--json", "-o", "local.wav")
    result = json.loads(local.stdout)
    assert result["cache_hit"] is None and result["precision"] is None and (root / "local.wav").read_bytes() == wav_bytes()
    saved = json.loads(receipt.read_text())
    loaded = saved["config"]["models"][0]
    assert loaded["pack"] == str(weights) and not {"revision", "dtype", "quant"} & loaded.keys(), saved
    assert not Path(saved["directory"]).exists(), saved
    assert loaded["options"]["verify_sha256"] is True, loaded
    if old_tmp is None:
        del env["TMPDIR"]
    else:
        env["TMPDIR"] = old_tmp
    assert not list((root / "cache" / "models").rglob("*.gguf"))
    assert b"cannot read local Kokoro weights" in cli("kokoro", "hello", "--set", "weights=missing", code=1).stderr
    assert b"cannot read local Whisper weights" in cli("whisper-turbo", "ref.wav", "--set", "weights=missing", code=1).stderr
    assert b"only supported" in cli("voice", "hello", "--set", "weights=" + str(weights), code=1).stderr
    assert b"more than once" in cli("whisper-turbo", "ref.wav", "--set", "weights=" + str(weights),
                                    "--set", "weights=" + str(weights), code=1).stderr
    del env["TEST_WEIGHTS_RECEIPT"]
    del env["TEST_LOCAL_WEIGHT"]
    print("PASS local Whisper and Kokoro weights stay in the private runner config")

    # A part that a manifest names, with speaker labels: the part's turns go to the speech model as they are, and the
    # result's times are the whole file's. The name is a Windows device's, so it gets a leading _.
    ffmpeg = root / "cut.py"  # in ffmpeg's place: the part is the whole of the fixture
    ffmpeg.write_text("#!/usr/bin/env python3\nimport shutil, sys\n"
                      "shutil.copy(sys.argv[sys.argv.index('-i') + 1].removeprefix('file:'), sys.argv[-1])\n")
    ffmpeg.chmod(0o755)
    (root / "part.jsonl").write_text('{"audio_filepath": "ref.wav", "uniq_id": "nul", "offset": 2}\n')
    old, env["MULTIMODAL_FFMPEG"] = env["MULTIMODAL_FFMPEG"], str(ffmpeg)
    cli("whisper", "part.jsonl", "--set", "diarizer=diar", "-o", "parts/.srt")
    cli("whisper", "part.jsonl", "--set", "diarizer=diar", "-o", "parts/.rttm")
    env["MULTIMODAL_FFMPEG"] = old
    assert (root / "parts" / "_nul.srt").read_text() == "1\n00:00:02,100 --> 00:00:02,500\nspeaker_0: hello\n\n"
    assert (root / "parts" / "_nul.rttm").read_text() == "SPEAKER ref 1 2.100 0.400 <NA> <NA> speaker_0 <NA> <NA>\n"
    assert b"rttm needs speaker labels; add --set diarizer=diar" in cli("whisper", "ref.wav", "-o", "ref.rttm", code=1).stderr
    print("PASS a listed part with speaker labels")

    for name, audio in short_wav_inputs().items():
        (root / name).write_bytes(audio)
    result = subprocess.run(
        [executable, "run", "whisper", "short.wav", "--device", "cpu", "--json", "-o", "short.txt"],
        timeout=15, check=True, **options,
    )
    assert result.stderr.count(b"WAV file 'short.wav' is truncated") == 1, result.stderr
    assert json.loads(result.stdout)["output_path"] == "short.txt"
    assert (root / "short.txt").read_text().strip() == "hello world"
    result = cli("whisper", "streaming.wav", "--json", "-o", "streaming.txt")
    assert json.loads(result.stdout)["output_path"] == "streaming.txt"
    assert (root / "streaming.txt").read_text().strip() == "hello world"
    print("PASS finite WAV truncation warning, streaming WAV and unchanged multipart audio")

    (root / "talks").mkdir()
    for name in ("one.wav", "two.wav", "three.wav"):
        (root / "talks" / name).write_bytes(wav_bytes())
    talks = ["talks/one.wav", "talks/two.wav"]
    result = cli("whisper", *talks)
    assert result.stdout == b"==> talks/one.wav <==\nhello world\n\n==> talks/two.wav <==\nhello world\n", result.stdout
    assert [line.split()[0] for line in result.stderr.splitlines()] == [b"cached", b"loaded", b"listening", b"listening"], result.stderr
    texts = [json.loads(line) for line in cli("whisper", *talks, "--json").stdout.splitlines()]
    assert [(text["input"], text["text"]) for text in texts] == [(talk, "hello world") for talk in talks], texts
    cli("whisper", *talks, "--task", "translate", "--language", "es", "-o", ".srt")
    assert (root / "talks" / "one.srt").read_text() == (root / "talks" / "two.srt").read_text() == (root / "translated.srt").read_text()
    (root / "texts").mkdir()
    assert cli("whisper", "ref.wav", "-o", "texts/.text", "-q").stdout == b"texts/ref.text\n"
    assert cli("whisper", "ref.wav", "-o", "new/folder/.text", "-q").stdout == b"new/folder/ref.text\n"
    cli("whisper", *talks, "--set", "bogus=1", "-o", "never/.text", code=1)
    assert not (root / "never").exists()
    (root / "talks" / "two.wav").write_bytes(b"not a recording")
    result = cli("whisper", *talks, "talks/three.wav", "-o", "texts/.text", code=1)
    assert result.stderr.endswith(b"error: not transcribed: talks/two.wav\n"), result.stderr
    assert result.stderr.count(b"loaded ") == 1, result.stderr
    assert sorted(path.name for path in (root / "texts").iterdir()) == ["one.text", "ref.text", "three.text"]
    if os.name != "nt":
        (root / "linked").symlink_to(root, target_is_directory=True)
        assert b"two recordings would be written to" in cli("whisper", "ref.wav", "linked/ref.wav", "-o", ".text", code=1).stderr
        (root / "linked").unlink()
    # One recording given by --in is not a list of several, which would look for a positional file.
    assert b"output needs an extension" in cli("whisper", "--in", "audio=ref.wav", "-o", ".text", code=1).stderr
    with (root / "huge.wav").open("wb") as huge:
        huge.truncate(257 << 20)
    for args, said in ((["whisper", *talks, "-o", "all.srt"], b"cannot share the output 'all.srt'"),
                       (["whisper", "ref.wav", "missing.wav"], b"cannot read input file 'missing.wav'"),
                       (["whisper", "ref.wav", "./ref.wav", "-o", "texts/.text"], b"two recordings would be written to 'texts/ref.text'"),
                       (["whisper", "ref.wav", root / "talks" / ".." / "ref.wav", "-o", ".text"], b"two recordings would be written to"),
                       (["whisper", "ref.wav", "huge.wav"], b"'huge.wav' is larger than"),
                       (["voice", "Hello", "there"], b"unexpected argument 'there'")):
        assert said in cli(*args, code=1).stderr, args
    print("PASS several recordings with one start of the model")

    result = cli("kitten-asr-tiny", "ref.wav", "--stream", "-o", "-")
    assert result.stdout == b"hello world again\n", result.stdout
    result = cli("kitten-asr-tiny", "ref.wav", "--stream", "--json", "-o", "-")
    assert json.loads(result.stdout)["text"] == "hello world again"
    cli("kitten-asr-tiny", "ref.wav", "--stream", "-o", "corrected.txt")
    assert (root / "corrected.txt").read_bytes() == b"hello world again\n"
    print("PASS revised KittenASR streaming output in stdout, JSON and file")

    result = cli("aligner", "ref.wav", "--set", "align_text=hello world")
    assert json.loads(result.stdout) == ALIGNED, result.stdout
    print("PASS an alignment prints its times, not only the text it was given")

    cli("image", "a kite", "--seed", "42", "-o", "generated.png")
    cli("image", "a kite", "--task", "i2i", "--in", "image=ref.png", "--seed", "42", "-o", "edited.png")
    assert (root / "generated.png").read_bytes() == (root / "edited.png").read_bytes() == PNG
    cli("video", "a kite", "--task", "i2v", "--in", "image=ref.png", "--set", "frames=9", "-o", "video.mp4")
    assert (root / "video.mp4").read_bytes() == MP4
    cli("video", "a kite", "--task", "i2v", "--in", "image=ref.png", "--set", "num_frames=9", "-o", "video.mp4")
    print("PASS image generation and editing and reference-guided video routes")

    result = cli("image", "a kite", "--seed", "-1", "-o", "random.png")
    assert b"\nseed     1234\n" in result.stderr, result.stderr
    assert cli("image", "a kite", "--seed", "-1", "-q", "-o", "random.png").stderr == b"seed     1234\n"
    assert json.loads(cli("image", "a kite", "--seed", "-1", "--json", "-o", "random.png").stdout)["seed"] == 1234
    cli("image", "a kite", "--set", "sigmas=[1,0.5]", "-o", "sigmas.png")
    result = cli("image", "a kite", "--json", "-o", "area.png", "--set", "output_resolution=256")
    assert "seed" not in json.loads(result.stdout), result.stdout
    cli("image", "a kite", "--size", "auto", "-o", "auto.png")
    print("PASS random seed report, own noise schedule, output area without a size and automatic size")

    result = cli("image", "a kite", "-n", "3", "-o", "several.png")
    names = ["several.png", "several-2.png", "several-3.png"]
    assert result.stdout.decode().split() == names and all((root / name).read_bytes() == PNG for name in names), result.stdout
    assert [line.split()[1::2] for line in result.stderr.decode().splitlines() if line.startswith("wrote")] == [
        ["several.png", "42"], ["several-2.png", "43"], ["several-3.png", "44"]], result.stderr
    listed = json.loads(cli("image", "a kite", "-n", "2", "--seed", "-1", "--json", "-o", "random.png").stdout)
    assert listed["seed"] == 1234 and listed["images"] == [
        {"output_path": "random.png", "seed": 1234}, {"output_path": "random-2.png", "seed": 1235}], listed
    cli("image", "a kite", "-n", "11", code=1)
    cli("image", "a kite", "-n", "2", "-o", "-", code=1)
    cli("video", "a kite", "-n", "2", code=1)
    print("PASS several images with consecutive seeds in numbered files")
    chain = ("image", "a kite", "--set", "upscaler=upscaler")
    result = cli(*chain, "--set", "repeats=2", "-o", "big.png")
    assert result.stdout == b"big.png\n" and (root / "big.png").read_bytes() == PNG + b"x2", result.stdout
    assert [line.split()[1] for line in result.stderr.splitlines() if line.startswith(b"wrote")] == [b"big.png"], result.stderr
    result = cli(*chain, "-n", "2", "-o", "big.png")
    assert result.stdout.split() == [b"big.png", b"big-2.png"] and (root / "big-2.png").read_bytes() == PNG + b"x1", result.stdout
    reports = [json.loads(line) for line in cli(*chain, "-n", "2", "--seed", "-1", "--json", "-o", "big.png").stdout.splitlines()]
    assert [(r["output_path"], r["seed"], r["generation"]["model"], "input" in r) for r in reports] == [
        ("big.png", 1234, "image", False), ("big-2.png", 1235, "image", False)], reports
    assert b"generating" not in cli(*chain, "--set", "outscale=99", code=1).stderr
    cli("image", "a kite", "--set", "upscaler=voice", code=1)
    cli(*chain, "-o", "big.mp4", code=1)
    cli(*chain, "-n", "2", "-o", "-", code=1)
    print("PASS an image model's picture goes through an upscaler")
    if os.name != "nt":
        import pty

        def on_a_terminal(*args):
            ours, theirs = pty.openpty()
            result = subprocess.run([executable, "run", *args, "--device", "cpu"], timeout=15,
                                    **dict(options, stderr=theirs))
            shown = b""
            while select.select([ours], [], [], 0)[0]:  # read first: macOS blocks the close until the output is read
                try:
                    shown += os.read(ours, 65536)
                except OSError:
                    break
            os.close(theirs)
            os.close(ours)
            assert result.returncode == 0, shown
            return shown

        shown = on_a_terminal("video", "a kite", "-o", "steps.mp4")
        assert (root / "steps.mp4").read_bytes() == MP4, shown
        assert re.search(rb"reading the prompt\r.*step 1 of 4 +\r.*\[========--------\].*step 3 of 4", shown), shown
        print("PASS a terminal shows the steps of a video")
        weights.write_bytes(whisper_gguf(ftype=0))
        shown = on_a_terminal("whisper-turbo:f32", "ref.wav", "--set", "weights=" + str(weights), "-o", "given.txt")
        assert b"download " not in shown, shown
        print("PASS a given weights file is not announced as a download")


def test_split_upload(executable, root):
    """An upload is read whole however it is split, the first read ending inside its first boundary line included."""
    release = json.loads((Path(__file__).resolve().parents[2] / "tools" / "gguf-release.json").read_text())
    marker = "layout-version.txt"  # a pinned file: serve only loads a model whose files are here
    home, catalog = root / "split" / "cache", root / "split" / "catalog"
    weights = home / "models" / release["repository"] / release["revision"] / marker
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"Multimodal.cpp weights layout 2: one folder per model.\n")
    catalog.mkdir()
    value = json.loads((root / "catalog" / "whisper.json").read_text())
    value["precisions"]["f32"]["files"] = [marker]
    (catalog / "whisper.json").write_text(json.dumps(value))
    (catalog / "whisper-turbo.json").write_text(json.dumps(dict(value, id="whisper-turbo")))
    manifest(catalog, "music", "music", "/v1/audio/music", ["t2m"],
             {"prompt": dict(main=True, types=["txt"])}, {}, ["wav"])
    music = catalog / "music.json"
    value = json.loads(music.read_text())
    value["precisions"]["f32"]["files"] = [marker]
    music.write_text(json.dumps(value))
    env = dict(os.environ, MULTIMODAL_HOME=str(home), MULTIMODAL_RUNNER_DIR=str(root),
               MULTIMODAL_CATALOG_DIR=str(catalog), MULTIMODAL_FFMPEG=shutil.which("true") or "/bin/true")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    boundary = b"split-upload-boundary"
    part = b"--" + boundary + b'\r\nContent-Disposition: form-data; name="%s"%s\r\n\r\n%s\r\n'
    body = (part % (b"model", b"", b"whisper") + part % (b"stream", b"", b"false") +
            part % (b"file", b'; filename="a.wav"\r\nContent-Type: audio/wav', wav_bytes()) + b"--" + boundary + b"--\r\n")
    head = (b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\nConnection: close\r\n"
            b"Content-Type: multipart/form-data; boundary=%s\r\n\r\n" % (len(body), boundary))
    with open(root / "split.log", "w+b") as log:
        server = subprocess.Popen([executable, "serve", "--host", "127.0.0.1", "--port", str(port), "--device", "cpu", "--no-ui"],
                                  cwd=root, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    assert time.monotonic() < deadline and server.poll() is None, (root / "split.log").read_bytes()
                    time.sleep(0.02)
            # Cuts inside the first boundary line, right after it, and in the middle of the recording.
            for cut in (1, 5, len(boundary) + 1, len(boundary) + 4, len(body) - 30):
                with socket.create_connection(("127.0.0.1", port), timeout=15) as client:
                    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    client.sendall(head)
                    for piece in (body[:cut], body[cut:]):
                        time.sleep(0.1)  # the router reads what has arrived
                        client.sendall(piece)
                    reply = b"".join(iter(lambda: client.recv(65536), b""))
                assert reply.startswith(b"HTTP/1.1 200 ") and reply.endswith(b"hello world"), (cut, reply[:600])
            print("PASS an upload split anywhere is read whole")
            client = HTTPConnection("127.0.0.1", port, timeout=15)
            try:
                client.request("POST", "/v1/audio/music", json.dumps(dict(model="music", prompt="test prompt")),
                               {"Content-Type": "application/json"})
                reply = client.getresponse()
                audio = reply.read()
                assert (reply.status, reply.getheader("Content-Type"), audio) == (200, "audio/wav", wav_bytes()), (
                    reply.status, reply.getheaders(), audio[:600])
            finally:
                client.close()
            print("PASS music requests reach the runner and return WAV")
            # `run` uses this server, but not with --set weights: the server has other weights loaded.
            for given, served in (([], True), (["--set", "weights=" + str(root / "ref.wav")], False)):
                ran = subprocess.run([executable, "run", "whisper-turbo:f32", str(root / "ref.wav"), *given, "--device", "cpu",
                                      "--json", "-o", "-"], cwd=root, env=env, timeout=15, capture_output=True)
                assert ran.returncode == 0 and ("server" in json.loads(ran.stdout)) == served, (ran.stdout, ran.stderr)
        finally:
            server.terminate()
            server.wait(15)


def test_mcp(executable, root):
    catalog, home = root / "catalog-mcp", root / "home"
    shutil.copytree(root / "catalog", catalog)
    for model in ("copy", "voice", "whisper", "image", "video"):
        path = catalog / (model + ".json")
        value = dict(json.loads(path.read_text()), source="convert", convert_command="tools/get_model.py")
        value["precisions"]["q8"] = dict(value["precisions"]["f32"], default_on=[])
        path.write_text(json.dumps(value))
        if model != "video":
            pack = root / "cache" / "converted" / model / "f32"
            pack.mkdir(parents=True)
            (pack / "weights").touch()
    # Models that time a given text, name sounds or embed voices come first in the list, and are not the one that writes down speech.
    for name, feature in (("align", "alignment"), ("embed", "speaker_embedding"), ("hear", "audio_classification")):
        wordless = dict(json.loads((catalog / "whisper.json").read_text()), id=name, aliases=[], runner="none", inputs={}, features={feature: "now"})
        (catalog / (name + ".json")).write_text(json.dumps(wordless))
        shutil.copytree(root / "cache" / "converted" / "whisper", root / "cache" / "converted" / name)
    # A picture model that takes no description sorts before the one that draws, and make_image must not pick it.
    cutout = dict(json.loads((catalog / "image.json").read_text()), id="cutout", aliases=[], server_model="cutout",
                  inputs={"image": {"types": ["png", "jpg"], "main": True, "required": True, "server": "image"}})
    (catalog / "cutout.json").write_text(json.dumps(cutout))
    shutil.copytree(root / "cache" / "converted" / "image", root / "cache" / "converted" / "cutout")
    (home / "Downloads").mkdir(parents=True)
    (root / "tmp").mkdir()
    env = dict(os.environ, HOME=str(home), TMPDIR=str(root / "tmp"), MULTIMODAL_HOME=str(root / "cache"), MULTIMODAL_RUNNER_DIR=str(root),
               MULTIMODAL_CATALOG_DIR=str(catalog), MULTIMODAL_FFMPEG=shutil.which("true") or "/bin/true")

    def start():
        return subprocess.Popen([executable, "mcp"], cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def write(process, method, params=None, number=None):
        message = dict(jsonrpc="2.0", method=method, params=params or {})
        process.stdin.write(json.dumps(message if number is None else dict(message, id=number)) + "\n")
        process.stdin.flush()

    def answer(process):
        assert select.select([process.stdout], [], [], 20)[0], "no answer"
        return json.loads(process.stdout.readline())

    def runners():
        found = subprocess.run(["ps", "-A", "-o", "args="], stdout=subprocess.PIPE, text=True, check=True).stdout
        return [line for line in found.splitlines() if str(root / "multimodal-server") in line]

    def stopped():
        deadline = time.monotonic() + 10
        while runners() and time.monotonic() < deadline:
            time.sleep(0.05)
        return not runners()

    def slow(process, number, text="say it slowly", **arguments):
        (root / "speaking").unlink(missing_ok=True)
        write(process, "tools/call", dict(name="speak", arguments=dict(arguments, text=text)), number)
        deadline = time.monotonic() + 15
        while not list(root.glob("**/speaking")) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert runners(), "the model did not start"

    with start() as process:
        def ask(method, params=None, number=[0]):
            number[0] += 1
            write(process, method, params, number[0])
            reply = answer(process)
            assert reply["id"] == number[0], reply
            return reply

        def call(tool, failed=False, **arguments):
            result = ask("tools/call", dict(name=tool, arguments=arguments))["result"]
            assert result["isError"] == failed, result
            return result["content"][0]["text"]

        for asked, given in (("2025-06-18", "2025-06-18"), ("2025-03-26", "2024-11-05"), ("2099-01-01", "2025-11-25")):
            hello = ask("initialize", dict(protocolVersion=asked, capabilities={}, clientInfo=dict(name="test", version="1")))["result"]
            assert hello["protocolVersion"] == given and "tools" in hello["capabilities"], hello
        write(process, "notifications/initialized")
        assert ask("ping")["result"] == {}
        listed = {tool["name"]: tool["inputSchema"] for tool in ask("tools/list")["result"]["tools"]}
        assert list(listed) == ["list_models", "speak", "transcribe", "make_image", "make_video"], listed
        assert listed["speak"]["required"] == ["text"] and listed["speak"]["properties"]["model"]["enum"] == ["copy", "voice"], listed
        assert "enum" not in listed["make_video"]["properties"]["model"], listed
        models = {model["model"]: model for model in json.loads(call("list_models"))}
        assert list(models) == ["align", "copy", "cutout", "embed", "hear", "image", "voice", "whisper"] and models["voice"]["voices"] == ["anna"], models
        assert listed["make_image"]["properties"]["model"]["enum"] == ["image"], listed
        assert "cutout takes no description" in call("make_image", True, prompt="a kite", model="cutout")

        spoken = Path(call("speak", text="say this", voice="calm"))
        assert spoken.parent == home / "Downloads" and spoken.suffix == ".wav" and spoken.read_bytes() == wav_bytes(), spoken
        assert call("speak", text="say this", save_as="mine.wav", voice=None, settings=None) == str(root / "mine.wav")
        assert "exists already" in call("speak", True, text="say this", save_as="mine.wav")
        assert call("transcribe", audio="ref.wav") == "hello world"
        (root / "a kite").write_text("a prompt is never read as the name of a file")
        for pictures in ([], ["ref.png"]):
            picture = Path(call("make_image", prompt="a kite", images=pictures, settings=dict(seed=42, width=None)))
            assert picture.suffix == ".png" and picture.read_bytes() == PNG, picture
        assert "valid --set keys: " in call("speak", True, text="say this", settings=dict(sped=2))
        for key, value in (("weights", "ref.wav"), ("weights=ref.wav\0", "")):  # the child splits at the first "="
            said = call("transcribe", True, audio="ref.wav", settings={key: value})
            assert "cannot set weights" in said, said
        assert "speak needs 'text'" in call("speak", True)
        assert "multimodal list --all" in call("make_video", True, prompt="a kite")
        assert "multimodal pull video" in call("make_video", True, prompt="a kite", model="video")
        assert "multimodal pull voice:q8" in call("speak", True, text="say this", model="voice:q8")
        assert "whisper is a model for transcription" in call("speak", True, text="say this", model="whisper")
        assert ask("tools/call", dict(name="format_disk"))["error"]["code"] == -32602
        assert ask("resources/list")["error"]["code"] == -32601
        process.stdin.write("not json\n")
        process.stdin.flush()
        assert answer(process)["error"]["code"] == -32700
        print("PASS an assistant lists and calls the tools")

        slow(process, 100)
        write(process, "ping", number=101)
        assert answer(process)["id"] == 101, "a running model blocks other requests"
        write(process, "notifications/cancelled", dict(requestId=100))
        assert stopped(), runners()
        assert call("transcribe", audio="ref.wav") == "hello world"
        slow(process, 103, "say it when seen", save_as="late.wav")
        (root / "late.wav").write_text("a new file of the user")
        (root / "speaking").unlink()  # now the model may answer
        assert answer(process)["result"]["isError"] and (root / "late.wav").read_text() == "a new file of the user"
        slow(process, 102)
        process.stdin.close()
        assert process.wait(timeout=10) == 0 and stopped(), runners()
        assert process.stdout.read() == "" and not list((home / "Downloads").glob("*.part-*"))
        assert not list((root / "tmp").iterdir()), "a finished call leaves files"
    with start() as process:
        slow(process, 1)
        process.terminate()
        assert process.wait(timeout=10) == 0 and stopped() and not list((root / "tmp").iterdir()), runners()
    with start() as process:
        slow(process, 1)
        process.kill()
        assert stopped(), runners()
    print("PASS a model stops when its call is cancelled and when the assistant is gone")


def test_installed(executable, root, backend="cpu"):
    bundle = root / "bundle"
    bin_dir = bundle / "bin"
    bin_dir.mkdir(parents=True)
    installed = bin_dir / "multimodal"
    shutil.copy2(executable, installed)
    shutil.copy(shutil.which("true") or "/bin/true", bin_dir / "ffmpeg")  # copy2 cannot copy macOS system file flags
    shutil.copytree(root / "catalog", bundle / "share" / "multimodal" / "catalog")
    runner_dir = bundle / "libexec" / "multimodal" / "fake-cpu"
    runner_dir.mkdir(parents=True)
    shutil.copy2(root / "multimodal-server", runner_dir / "multimodal-server")
    default_runner = runner_dir.with_name("fake")
    default_runner.mkdir()
    shutil.copy(shutil.which("false") or "/bin/false", default_runner / "multimodal-server")
    runtime = runner_dir.with_name("runtime")
    (runtime / "espeak-ng-data").mkdir(parents=True)
    (runtime / ESPEAK).touch()
    env = dict(os.environ, MULTIMODAL_HOME=str(root / "cache"))
    for name in ("MULTIMODAL_RUNNER_DIR", "MULTIMODAL_CATALOG_DIR", "MULTIMODAL_FFMPEG",
                 "GOMP_SPINCOUNT", "OMP_WAIT_POLICY"):
        env.pop(name, None)
    result = subprocess.run([installed, "run", "voice", "installed", "--device", "cpu", "--stream", "-o", "-", "-q"],
                            cwd=root, env=env, capture_output=True, timeout=15)
    assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
    print("PASS installed CPU companion, catalog, FFmpeg and eSpeak paths")

    # A CPU runner gets a short OpenMP spin; a wait setting of the user's is left alone.
    for setting, spin in (({"GOMP_SPINCOUNT": "7"}, "7"), ({"OMP_WAIT_POLICY": "PASSIVE"}, "")):
        result = subprocess.run([installed, "run", "voice", "installed", "--device", "cpu", "--stream", "-o", "-", "-q"],
                                cwd=root, env=dict(env, TEST_SPINCOUNT=spin, **setting), capture_output=True, timeout=15)
        assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
    voice_path = bundle / "share" / "multimodal" / "catalog" / "voice.json"
    speech = voice_path.read_text(encoding="utf-8")
    for media in ("image", "video"):  # not speech: no spin of ours
        shutil.copytree(runner_dir, runner_dir.with_name(media + "-cpu"))
        voice_path.write_text(json.dumps(dict(json.loads(speech), runner=media)), encoding="utf-8")
        result = subprocess.run([installed, "run", "voice", "installed", "--device", "cpu", "--stream", "-o", "-", "-q"],
                                cwd=root, env=dict(env, TEST_SPINCOUNT=""), capture_output=True, timeout=15)
        assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
    voice_path.write_text(speech, encoding="utf-8")
    print("PASS CPU runner spin setting")

    # Without one in the package, the first FFmpeg on PATH that can run is used.
    other = root / "other"
    other.mkdir()
    (bin_dir / "ffmpeg").replace(other / "ffmpeg")
    for folder, mode in (("not-executable", 0o644), ("first", 0o755), ("second", 0o755)):
        (other / folder).mkdir()
        shutil.copy2(other / "ffmpeg", other / folder / "ffmpeg")
        (other / folder / "ffmpeg").chmod(mode)
    searched = dict(env, TEST_FFMPEG=str(other / "first" / "ffmpeg"), PATH=os.pathsep.join(
        ["", str(other / "missing"), *(str(other / name) for name in ("not-executable", "first", "second")), env["PATH"]]))
    result = subprocess.run([installed, "run", "voice", "installed", "--device", "cpu", "--stream", "-o", "-", "-q"],
                            cwd=root, env=searched, capture_output=True, timeout=15)
    assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
    (other / "ffmpeg").replace(bin_dir / "ffmpeg")
    print("PASS FFmpeg from PATH")

    voice_path = bundle / "share" / "multimodal" / "catalog" / "voice.json"
    voice = json.loads(voice_path.read_text(encoding="utf-8"))
    for key in ("backends", "default_on"):
        voice["precisions"]["f32"][key].append("rocm")
    voice_path.write_text(json.dumps(voice), encoding="utf-8")
    for lib in ("rocblas", "hipblaslt"):
        (runtime / lib / "library").mkdir(parents=True)
    if backend == "rocm":
        shutil.copy2(root / "multimodal-server", default_runner / "multimodal-server")
        result = subprocess.run([installed, "run", "voice", "installed", "--device", "rocm:0", "--stream", "-o", "-", "-q"],
                                cwd=root, env=env, capture_output=True, timeout=15)
        assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
        print("PASS installed ROCm kernel paths")
        # Kitten ASR's GPU runner waits shorter between the CPU graphs of a decode.
        shutil.copytree(default_runner, default_runner.with_name("kitten-asr"))
        voice_path.write_text(json.dumps(dict(voice, runner="kitten-asr")), encoding="utf-8")
        result = subprocess.run([installed, "run", "voice", "installed", "--device", "rocm:0", "--stream", "-o", "-", "-q"],
                                cwd=root, env=env, capture_output=True, timeout=15)
        assert (result.returncode, result.stdout, result.stderr) == (0, PCM, b""), result
        print("PASS Kitten ASR GPU runner spin setting")


if __name__ == "__main__":
    if "--edge-ltx-retake-capability" in sys.argv:
        marker = os.environ.get("TEST_RETAKE_PROBE")
        if marker:
            Path(marker).touch()
        assert os.environ.get("ED_BACKEND") == "cpu", "probe must use the runner's backend environment"
        answer = os.environ.get("TEST_RETAKE_ANSWER", "old")
        if answer == "old":
            raise SystemExit(2)
        if answer == "malformed":
            print("unknown")
        else:
            print(json.dumps({"schema": "multimodal.edge-ltx-retake.v1", "supported": answer == "positive"}))
        raise SystemExit(0)
    if "--port" in sys.argv:
        marker = os.environ.get("TEST_RETAKE_STARTED")
        if marker:
            Path(marker).touch()
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--host", required=True)
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--ffmpeg", type=Path, required=True)
        parser.add_argument("--config", type=Path, required=True)
        args, _ = parser.parse_known_args()
        if os.environ.get("TEST_WEIGHTS_RECEIPT"):
            Runner.config_path = args.config
            private = args.config.parent.parent
            info = private.stat()
            Path(os.environ["TEST_WEIGHTS_RECEIPT"]).write_text(json.dumps({
                "config": json.loads(args.config.read_text()), "directory": str(private),
                "mode": info.st_mode & 0o777, "owner": info.st_uid,
            }))
        runner_dir = Path(sys.argv[0]).parent
        if runner_dir.name in ("image-cpu", "video-cpu"):
            assert os.environ.get("GOMP_SPINCOUNT", "") == os.environ.get("TEST_SPINCOUNT", "")
        if runner_dir.name == "fake-cpu":
            runtime = runner_dir.with_name("runtime")
            assert args.ffmpeg == Path(os.environ.get("TEST_FFMPEG", runner_dir.parents[2] / "bin" / "ffmpeg"))
            assert os.environ["AUDIOCPP_ESPEAK_LIBRARY"] == str(runtime / ESPEAK)
            assert os.environ["AUDIOCPP_ESPEAK_DATA"] == str(runtime / "espeak-ng-data")
            default = "1000" if sys.platform == "linux" and os.uname().machine == "x86_64" else ""
            assert os.environ.get("GOMP_SPINCOUNT", "") == os.environ.get("TEST_SPINCOUNT", default)
        if runner_dir.name == "kitten-asr" and sys.platform == "linux" and os.uname().machine == "x86_64":
            assert os.environ["GOMP_SPINCOUNT"] == "30000"
        if runner_dir.name == "fake":
            runtime = runner_dir.with_name("runtime")
            assert os.environ["ROCBLAS_TENSILE_LIBPATH"] == str(runtime / "rocblas" / "library")
            assert os.environ["HIPBLASLT_TENSILE_LIBPATH"] == str(runtime / "hipblaslt" / "library")
            assert "GOMP_SPINCOUNT" not in os.environ
        try:
            server = HTTPServer((args.host, args.port), Runner)
        except OSError as error:  # as a real runner reports it: the command then starts one on another port
            failed = {"event": "listen_failed", "error": f"listen on {args.host}:{args.port}: {error}"}
            print(json.dumps(failed), file=sys.stderr, flush=True)
            sys.exit(1)
        if os.environ.get("TEST_RUNNER_PID"):
            Path(os.environ["TEST_RUNNER_PID"]).write_text(f"{os.getpid()} {args.port}")
        print('{"event":"ready"}', flush=True)
        server.serve_forever()
    else:
        # CTest captures these flushed milestones even if it terminates this process.
        sys.stdout.reconfigure(line_buffering=True)
        original_run = subprocess.run

        def logged_run(*args, **kwargs):
            caller = inspect.currentframe().f_back
            if caller.f_code.co_name == "cli":
                caller = caller.f_back
            print(f"starting routes subprocess at line {caller.f_lineno}", file=sys.stderr, flush=True)
            return original_run(*args, **kwargs)

        subprocess.run = logged_run
        with tempfile.TemporaryDirectory(prefix="multimodal-cli-routes-") as temp:
            executable = str(Path(sys.argv[1]).resolve())
            root = Path(temp).resolve()  # macOS's temporary folder is a link
            print("starting routes")
            test(executable, root)
            print("starting split upload")
            test_split_upload(executable, root)
            print("starting MCP")
            test_mcp(executable, root)
            print("starting installed package")
            test_installed(executable, root, *sys.argv[2:])
