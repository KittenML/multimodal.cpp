"""Check a running server's Nemotron 3.5 ASR answers against the publisher's FP32 transcript.

  python3 tests/test_nemotron_asr.py speech.wav [--url http://127.0.0.1:8000]

speech.wav is the sample from docs/models/nemotron-asr.md. The server batches concurrent requests, so the check also
sends requests of different lengths and lookaheads at once, then uploads beside a live WebSocket stream, and compares
each with the same request sent alone.
"""

import argparse
import array
import base64
import hashlib
import io
import json
import os
import socket
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
# nvidia/nemotron-3.5-asr-streaming-0.6b @ ea30d66d in FP32 (transformers), language auto, lookahead 3.
TEXT = ("And so my fellow Americans ask not what your country can do for you.  "
        "Ask what you can do for your country.")
WORD_STARTS = [0.96, 1.12, 1.6, 1.76, 2.08, 4.0, 4.56, 5.76, 6.08, 6.32, 6.72, 6.88, 7.2, 7.36, 8.72, 8.96, 9.2, 9.36,
               9.6, 9.84, 10.0, 10.24]


def post(url, audio, fields):
    """Uploads one WAV to the transcription route and returns the response body."""
    boundary = "mm-nemotron-golden-fixture"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        return response.read()


def transcribe(url, audio, lookahead=3):
    return json.loads(post(url, audio, {"model": "nemotron-3.5-asr-streaming", "response_format": "verbose_json",
                                        "timestamp_granularities[]": "word",
                                        "control": json.dumps({"num_lookahead_tokens": lookahead})}))


def resized(audio, seconds):
    with wave.open(io.BytesIO(audio)) as source:
        params, frames = source.getparams(), source.readframes(source.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams(params)
        target.writeframes((frames * 6)[:int(seconds * params.framerate) * params.sampwidth * params.nchannels])
    return out.getvalue()


def events(url, audio, session):
    """Sends a 16-bit mono WAV over the live route as fast as it can and yields what the server says up to the final
    transcript."""
    with wave.open(io.BytesIO(audio)) as source:
        pcm = array.array("f", (x / 32768 for x in array.array("h", source.readframes(source.getnframes())))).tobytes()
    target = urllib.parse.urlsplit(url)
    with socket.create_connection((target.hostname, target.port or 80), timeout=360) as sock, sock.makefile("rb") as replies:
        sock.sendall((f"GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: {target.netloc}\r\nUpgrade: websocket\r\n"
                      "Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                      f"Sec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\n\r\n").encode())
        assert b" 101 " in replies.readline()
        while replies.readline() != b"\r\n":
            pass

        def send(opcode, data):  # one client frame, masked as the protocol requires
            n, mask = len(data), os.urandom(4)
            size = bytes([0x80 | n]) if n < 126 else b"\xfe" + n.to_bytes(2, "big") if n < 65536 else b"\xff" + n.to_bytes(8, "big")
            key = (mask * (n // 4 + 1))[:n]
            sock.sendall(bytes([0x80 | opcode]) + size + mask +
                         (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(n, "big"))

        def receive():
            message = b""
            while True:
                first, second = replies.read(2)
                n = second & 0x7F
                if n >= 126:
                    n = int.from_bytes(replies.read(2 if n == 126 else 8), "big")
                data = replies.read(n)
                if first & 0x0F == 9:  # ping
                    send(10, data)
                    continue
                assert first & 0x0F in (0, 1), data
                message += data
                if first & 0x80:
                    return json.loads(message)

        assert receive()["type"] == "session.created"
        send(1, json.dumps({"type": "session.config", "session": session}).encode())
        for start in range(0, len(pcm), 128000):  # 2 s a message
            send(2, pcm[start:start + 128000])
        send(1, json.dumps({"type": "input_audio.done"}).encode())
        while True:
            event = receive()
            assert event["type"] != "error", event
            yield event
            if event["type"] == "transcript.text.done":
                return


def live(url, audio, lookahead):
    """Sends the audio over the live route and returns the closing message, with word times."""
    *_, done = events(url, audio, {"model": "nemotron-3.5-asr-streaming", "control": {"num_lookahead_tokens": lookahead},
                                   "timestamp_granularities": ["word"]})
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    audio = args.sample.read_bytes()
    if hashlib.sha256(audio).hexdigest() != SAMPLE_SHA256:
        parser.exit(1, "not the documented sample\n")
    got = transcribe(args.url, audio)
    assert got["text"].strip() == TEXT, got["text"]
    starts = [word["start"] for word in got["words"]]
    assert len(starts) == len(WORD_STARTS), got["words"]
    # One 80 ms frame of slack: CUDA multiplies in TF32 by default, which moves one word of this sample by a frame.
    assert max(abs(a - b) for a, b in zip(starts, WORD_STARTS)) < 0.09, got["words"]
    clips = {"3 s": resized(audio, 3), "11 s": audio, "25 s": resized(audio, 25)}  # 25 s is more than one block
    jobs = [(length, n) for length in clips for n in (0, 3, 13)]
    alone = {job: transcribe(args.url, clips[job[0]], job[1])["text"] for job in jobs}
    with ThreadPoolExecutor(18) as pool:
        together = list(pool.map(lambda job: (job, transcribe(args.url, clips[job[0]], job[1])["text"]), jobs * 2))
    assert all(text == alone[job] for job, text in together), together
    minute = resized(audio, 60)
    with ThreadPoolExecutor(8) as pool:
        stream = pool.submit(live, args.url, minute, 0)
        uploads = list(pool.map(lambda _: transcribe(args.url, clips["25 s"], 3)["text"], range(6)))
        spoken, upload = stream.result(), transcribe(args.url, minute, 0)
        assert spoken["text"] == upload["text"], spoken["text"]
        assert [w["word"] for w in spoken["words"]] == [w["word"] for w in upload["words"]], spoken["words"]
        assert max(abs(a["start"] - b["start"]) for a, b in zip(spoken["words"], upload["words"])) < 0.09, spoken["words"]
    assert uploads == [alone[("25 s", 3)]] * 6, uploads
    print("Nemotron matches the publisher's transcript and word times, alone, batched and beside a live stream")


if __name__ == "__main__":
    main()
