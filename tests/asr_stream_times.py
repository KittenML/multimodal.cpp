"""A streamed transcript ends with segment times when the request asks for them, and without them otherwise."""

import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def wav(samples):
    data = bytes(2 * samples)
    return (b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") +
            (1).to_bytes(2, "little") * 2 + (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little") +
            (2).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(data).to_bytes(4, "little") + data)


def transcribe(port, **fields):
    body = b"".join(f'--b\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
                    for name, value in {"model": "stub-asr", "stream": "true", **fields}.items())
    body += b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n' + wav(8000) + b"\r\n--b--\r\n"
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    client.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": "multipart/form-data; boundary=b"})
    response = client.getresponse()
    raw = response.read().decode()
    assert response.status == 200, raw
    events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]
    assert events[-1]["type"] == "transcript.text.done", events
    return events[-1]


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
            assert "segments" not in transcribe(port)
            timed = transcribe(port, **{"timestamp_granularities[]": "segment"})
            assert [(s["start"], s["end"], s["text"]) for s in timed["segments"]] == [(0, 0.5, timed["text"])], timed
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
