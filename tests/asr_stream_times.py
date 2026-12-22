"""A streamed transcript ends with segment times when the request asks for them, and a recording longer than the model
takes at once comes back as one transcript."""

import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def wav(samples, rate=16000):
    data = bytes(2 * samples)
    return (b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") +
            (1).to_bytes(2, "little") * 2 + rate.to_bytes(4, "little") + (2 * rate).to_bytes(4, "little") +
            (2).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(data).to_bytes(4, "little") + data)


def post(port, sizes, rate=16000, status=200, **fields):
    body = b"".join(f'--b\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
                    for name, value in {"model": "stub-asr", **fields}.items())
    for size in sizes:
        body += b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n' + wav(size, rate) + b"\r\n"
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    client.request("POST", "/v1/audio/transcriptions", body + b"--b--\r\n", {"Content-Type": "multipart/form-data; boundary=b"})
    response = client.getresponse()
    raw = response.read().decode()
    assert response.status == status, raw
    return raw


def transcribe(port, samples=8000, **fields):
    raw = post(port, [samples], stream="true", **fields)
    events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]
    assert events[-1]["type"] == "transcript.text.done", events
    assert "".join(e["delta"] for e in events[:-1]) == events[-1]["text"], events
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
            # The stub takes 20 seconds at once. Silence is equally quiet everywhere, so each cut falls 10 seconds early.
            parts = [f"stub transcript: {n} samples at 16000 Hz" for n in (160000, 160000, 200000)]
            whole = transcribe(port, 520000, **{"timestamp_granularities[]": "segment"})
            assert whole["text"] == " ".join(parts), whole
            assert [(s["start"], s["end"], s["text"]) for s in whole["segments"]] == [
                (0, 10, parts[0]), (10, 20, parts[1]), (20, 32.5, parts[2])], whole
            assert [s["id"] for s in whole["segments"]] == [0, 1, 2], whole
            silent = transcribe(port, 520000, prompt="silence", **{"timestamp_granularities[]": "segment"})
            assert (silent["text"], silent["segments"]) == ("", []), silent
            both = json.loads(post(port, [520000, 8000]))["transcripts"]
            assert [file["text"] for file in both] == [whole["text"], timed["text"]], both
            # 100 samples a second make a small file of a very long recording.
            assert "longer than one hour" in post(port, [360100], rate=100, status=400)
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
