"""A transcript in several segments, the last one cut inside a character, comes back whole, plain and streamed. A file
that cannot be decoded and whose name is not UTF-8 gets an error answer, and the server stays up."""

import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

WAV = (b"RIFF" + (16036).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") * 2 +
       (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little") + (2).to_bytes(2, "little") +
       (16).to_bytes(2, "little") + b"data" + (16000).to_bytes(4, "little") + bytes(16000))


def post(port, files, status=200, **fields):
    body = b"".join(f'--b\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
                    for name, value in {"model": "stub-asr", **fields}.items())
    for name, data in files:
        body += b'--b\r\nContent-Disposition: form-data; name="file"; filename="' + name + b'"\r\n\r\n' + data + b"\r\n"
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    client.request("POST", "/v1/audio/transcriptions", body + b"--b--\r\n", {"Content-Type": "multipart/form-data; boundary=b"})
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
        process = subprocess.Popen([server, "--config", config, "--host", "127.0.0.1", "--port", str(port)])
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
            assert json.loads(post(port, wav, prompt="chinese"))["text"] == chinese
            raw = post(port, wav, prompt="chinese", stream="true")
            events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]
            assert events[-1]["type"] == "transcript.text.done" and events[-1]["text"] == chinese, events
            assert "".join(event["delta"] for event in events[:-1]) == chinese, events
            timed = json.loads(post(port, wav, prompt="chinese", response_format="verbose_json"))
            assert [segment["text"] for segment in timed["segments"]] == ["大家好。", "今天天气很好。\ufffd"], timed
            error = json.loads(post(port, wav + [(b"caf\xe9.wav", b"not audio")], status=400))["error"]["message"]
            assert "caf\ufffd.wav" in error, error
            assert "stub transcript" in post(port, wav)
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
