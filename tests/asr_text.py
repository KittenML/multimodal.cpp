"""A transcript in several segments, the last one cut inside a character, comes back whole, plain and streamed. A file
that cannot be decoded and whose name is not UTF-8 gets an error answer, and the server stays up. While ffmpeg reads one
upload, the server answers others, also with one network thread."""

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

WAV = (b"RIFF" + (16036).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") * 2 +
       (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little") + (2).to_bytes(2, "little") +
       (16).to_bytes(2, "little") + b"data" + (16000).to_bytes(4, "little") + bytes(16000))


def post(port, files, status=200, route="transcriptions", **fields):
    body = b"".join(f'--b\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
                    + (value if isinstance(value, bytes) else str(value).encode()) + b"\r\n"
                    for name, value in {"model": "stub-asr", **fields}.items())
    for name, data in files:
        body += b'--b\r\nContent-Disposition: form-data; name="file"; filename="' + name + b'"\r\n\r\n' + data + b"\r\n"
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    client.request("POST", f"/v1/audio/{route}", body + b"--b--\r\n", {"Content-Type": "multipart/form-data; boundary=b"})
    response = client.getresponse()
    raw = response.read().decode()
    assert response.status == status, raw
    return raw


def main(server):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "server.json"
        config.write_text(json.dumps({"engines": {"default": {"device_kind": "cpu"}},
                                      "models": [{"name": "stub-asr", "backend": "multimodal"}]}))
        command = [server, "--config", config, "--host", "127.0.0.1", "--port", str(port), "--threads", "1"]
        ready, ffmpeg = Path(folder) / "ready", Path(folder) / "ffmpeg"  # an ffmpeg that ends when the test says so
        if os.name != "nt":
            ffmpeg.write_text(f"#!/bin/sh\nwhile [ ! -e '{ready}' ]; do sleep 0.05; done\nexit 1\n")
            ffmpeg.chmod(0o755)
            command += ["--ffmpeg", str(ffmpeg)]
        process = subprocess.Popen(command)
        try:
            for _ in range(100):
                assert process.poll() is None, "the server did not start"
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            chinese = "大家好。今天天气很好。\ufffd"
            wav = [(b"a.wav", WAV)]
            if os.name != "nt":
                with ThreadPoolExecutor(max_workers=1) as executor:
                    slow = executor.submit(post, port, [(b"a.mp3", b"not audio")], 400)
                    time.sleep(0.3)
                    try:
                        assert "stub transcript" in post(port, wav) and not slow.done()
                    finally:
                        ready.touch()
                    slow.result()
            # Up to 16 passes the request parser; a model without a beam then refuses it as it does any beam.
            assert "unsupported_parameter" in post(port, wav, status=400, beam_size="16")
            assert "invalid_beam_size" in post(port, wav, status=400, beam_size="17")
            assert json.loads(post(port, wav, prompt="chinese"))["text"] == chinese
            raw = post(port, wav, prompt="chinese", stream="true")
            events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]
            assert events[-1]["type"] == "transcript.text.done" and events[-1]["text"] == chinese, events
            assert "".join(event["delta"] for event in events[:-1]) == chinese, events
            timed = json.loads(post(port, wav, prompt="chinese", response_format="verbose_json"))
            assert [segment["text"] for segment in timed["segments"]] == ["大家好。", "今天天气很好。\ufffd"], timed
            fields = {"prompt": "words", "timestamp_granularities[]": "word"}
            words = json.loads(post(port, wav, response_format="verbose_json", **fields))["words"]
            assert [(word["word"], word["start"], word["end"]) for word in words] == [("a<b", 0.25, 0.5), ("二", 0.5, 0.5), ("c", 1.5, 2)], words
            assert post(port, wav, response_format="srt", **fields) == (
                "1\n00:00:00,250 --> 00:00:00,500\na<b\n\n2\n00:00:00,500 --> 00:00:00,700\n二\n\n3\n00:00:01,500 --> 00:00:02,000\nc\n\n")
            assert post(port, wav, response_format="vtt", **fields) == (
                "WEBVTT\n\n00:00:00.250 --> 00:00:00.500\na&lt;b\n\n00:00:00.500 --> 00:00:00.700\n二\n\n00:00:01.500 --> 00:00:02.000\nc\n\n")
            # A text to align gets the word times without being asked for them, also in a command that only sets it.
            align = {"prompt": "words", "control": '{"align_text":"a b c"}'}
            assert len(json.loads(post(port, wav, response_format="verbose_json", **align))["words"]) == 3
            assert post(port, wav, response_format="srt", **align).count("-->") == 3
            error = json.loads(post(port, wav + wav, status=400, **align))["error"]
            assert error["param"] == "align_text", error
            # Without word times, or when the model returns none, the lines come from the segments.
            line = "\nstub transcript: 8000 samples at 16000 Hz\n\n"
            assert post(port, wav, response_format="srt", prompt="words").endswith(line)
            assert post(port, wav, response_format="srt", **{"timestamp_granularities[]": "word"}).endswith(line)
            error = json.loads(post(port, wav + [(b"caf\xe9.wav", b"not audio")], status=400))["error"]["message"]
            assert "caf\ufffd.wav" in error, error
            # Refused before any file is looked at: the second file would not decode.
            error = json.loads(post(port, wav + [(b"b.mp3", b"not audio")], status=400, control='{"similarity": true}'))["error"]
            assert error["message"] == "similarity needs a speaker embedding model", error
            # As in the engines, 64 levels of JSON are read. Its library copies and writes a value with one call a level.
            deep = lambda levels: '{"a":' + "[" * (levels - 1) + "]" * (levels - 1) + "}"
            # Words that are not UTF-8 are refused. As JSON they would end the server.
            for route, field in (("alignments", "text"), ("transcriptions", "prompt"), ("transcriptions", "language"),
                                 ("transcriptions", "response_format"), ("transcriptions", "model")):
                error = json.loads(post(port, wav, status=400, route=route, **{field: b"caf\xe9"}))["error"]
                assert error["param"] == field and "UTF-8" in error["message"], error
            assert "stub transcript" in post(port, wav)
            assert "stub transcript" in post(port, wav, control=deep(64))
            assert json.loads(post(port, wav, status=400, control=deep(65)))["error"]["param"] == "control"
            assert "stub transcript" in post(port, wav)
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
