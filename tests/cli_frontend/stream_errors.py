"""An engine that fails after a stream has started says why, as it does without a stream: in `multimodal run`, alone and
through `multimodal serve`, and over HTTP. The stub models stand in for the engines."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import wave

# The message of the stub engines. It holds what a header would change.
BROKEN = "the stub engine stopped at 100%20 of its limit \u2014 raise max_new_tokens"
# A small pinned file with known content, so that the models count as pulled: the weights layout marker.
FILE = "layout-version.txt"
# 50 ms of 24 kHz s16le for each byte of text.
TEXT = "break after this sound"
AUDIO = len(TEXT) * 2400


def manifest(name, kind, server_model, route, inputs, params, formats, plugin):
    return {"schema": "multimodal.model.v1", "id": name, "name": name, "aliases": [], "kind": kind, "runner": "stub",
            "server_model": server_model, "license": "MIT", "tasks": ["tts" if kind == "speech" else "transcribe"],
            "inputs": inputs, "params": params, "features": {}, "route": route,
            "outputs": {"formats": formats, "default": formats[0], "stream": True, "sample_rate": 24000},
            "precisions": {"f32": {"backends": ["cpu"], "default_on": ["cpu"], "files": [FILE], "memory_gb": 0.1,
                                   "server_config": {"plugin": plugin}}}}


def main(cli, server, release_path):
    release = json.loads(Path(release_path).read_text())
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        (root / "catalog").mkdir()
        speech = manifest("voice", "speech", "stub-tts", "/v1/audio/speech", {"text": {"main": True, "types": ["txt"]}},
                          {}, ["wav", "pcm"], "stub-tts")
        words = manifest("words", "transcription", "stub-asr", "/v1/audio/transcriptions",
                         {"audio": {"main": True, "required": True, "types": ["wav"], "server": "file"}},
                         {"prompt": {"type": "string", "server": "prompt"}}, ["text"], "stub-asr")
        for model in (speech, words):
            (root / "catalog" / f"{model['id']}.json").write_text(json.dumps(model))
        with wave.open(str(root / "ref.wav"), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(32000))
        env = dict(os.environ, MULTIMODAL_HOME=str(root / "home"), MULTIMODAL_CATALOG_DIR=str(root / "catalog"),
                   MULTIMODAL_RUNNER_DIR=str(Path(server).parent))
        pulled = root / "home" / "models" / release["repository"] / release["revision"] / FILE
        pulled.parent.mkdir(parents=True)
        pulled.write_bytes(b"Multimodal.cpp weights layout 2: one folder per model.\n")

        def run(*args, code):
            done = subprocess.run([cli, "run", *args, "--device", "cpu"], env=env, cwd=root, capture_output=True,
                                  timeout=30)
            assert done.returncode == code, (args, done.returncode, done.stdout[:200], done.stderr)
            return done

        def said(done):  # the lines a person reads, without the notes of the progress
            return [line for line in done.stderr.decode().splitlines() if line.startswith(("error:", "hint:"))]

        def check(where):
            # Without a stream, which is what a stream must say too.
            plain = said(run("voice", TEXT, "-o", "plain.wav", code=1))
            assert plain[0] == "error: " + BROKEN and not (root / "plain.wav").exists(), (where, plain)
            for name in ("kept.wav", "kept.pcm"):
                (root / name).write_bytes(b"previous output")
                assert said(run("voice", TEXT, "--stream", "-o", name, code=1)) == plain, (where, name)
                assert (root / name).read_bytes() == b"previous output", (where, name)
            assert not list(root.glob("*.part-*")), (where, list(root.iterdir()))
            piped = run("voice", TEXT, "--stream", "-o", "-", code=1)
            assert len(piped.stdout) == AUDIO and said(piped) == plain, (where, len(piped.stdout), piped.stderr)

            args = ("words", "ref.wav", "--set", "prompt=break")
            plain = said(run(*args, "-o", "plain.txt", code=1))
            assert plain[0] == "error: " + BROKEN, (where, plain)
            (root / "kept.txt").write_bytes(b"previous output")
            assert said(run(*args, "--stream", "-o", "kept.txt", code=1)) == plain, where
            assert (root / "kept.txt").read_bytes() == b"previous output" and not list(root.glob("*.part-*")), where
            piped = run(*args, "--stream", "-o", "-", code=1)
            assert piped.stdout.startswith(b"stub transcript: ") and piped.stdout.endswith(b"\n"), (where, piped.stdout)
            assert said(piped) == plain, (where, piped.stderr)

        check("run")
        print("PASS run: the engine's error after audio and after words", flush=True)

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with (root / "serve.log").open("wb") as log:
            serve = subprocess.Popen([cli, "serve", "--port", str(port), "--device", "cpu"], env=env, cwd=root,
                                     stdout=log, stderr=subprocess.STDOUT)

        def request(method, path, body=None, headers={}):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            connection.request(method, path, body and json.dumps(body),
                               {"Content-Type": "application/json", **headers} if body else headers)
            return connection.getresponse()

        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    assert request("GET", "/health").status == 200
                    break
                except OSError:
                    assert time.monotonic() < deadline and serve.poll() is None, (root / "serve.log").read_text()
                    time.sleep(0.05)
            body = {"model": "voice", "input": TEXT, "stream": True, "response_format": "pcm"}
            refused = request("POST", "/v1/audio/speech", {**body, "stream": False})
            plain = json.loads(refused.read())["error"]
            assert refused.status == 400 and plain["message"] == BROKEN, (refused.status, plain)
            # Any other client sees the audio cut off, never a short answer that looks whole. The server keeps the reason.
            for te in ({}, {"TE": "trailers"}):
                answer = request("POST", "/v1/audio/speech", body, te)
                assert answer.status == 200, answer.status
                try:
                    heard = answer.read()
                    raise AssertionError(f"{te}: {len(heard)} bytes looked like the whole answer")
                except http.client.IncompleteRead as cut:
                    assert len(cut.partial) == AUDIO, len(cut.partial)
                last = json.loads(request("GET", "/v1/requests").read())["data"][0]
                assert last["status"] == 200 and last["error"] == BROKEN, last
                assert (last["code"], last["hint"]) == (plain["code"], plain["hint"]), (last, plain)
            answer = request("POST", "/v1/audio/speech", {**body, "stream_format": "sse"})
            events = [json.loads(line[5:]) for line in answer.read().decode().splitlines() if line.startswith("data:")]
            assert events[-1]["type"] == "error" and events[-1]["error"]["message"] == BROKEN, events[-1]
            assert events[-1]["status"] == 400 and events[0]["type"] == "speech.audio.delta", events[-1]
            print("PASS serve: HTTP streams and the list of requests", flush=True)

            report = run("voice", "all is well", "--stream", "-o", "good.wav", "--json", code=0)
            assert "server" in json.loads(report.stdout), report.stdout  # `run` does go through it
            check("run through serve")
            print("PASS run through serve", flush=True)
        finally:
            serve.terminate()
            serve.wait(timeout=20)


if __name__ == "__main__":
    main(*sys.argv[1:])
