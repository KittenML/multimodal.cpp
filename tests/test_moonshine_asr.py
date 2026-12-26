"""Check a running server's Moonshine Streaming answers against the publisher's FP32 transcript.

  python3 tests/test_moonshine_asr.py speech.wav [--url http://127.0.0.1:8000] [--model moonshine-streaming-tiny]

speech.wav is the sample from docs/models/moonshine.md. The server batches concurrent requests, so the check also
sends recordings of different lengths at once, then streamed, live and recordings longer than one part, and compares
each with the same request sent alone.
"""

import argparse
import array
import base64
import difflib
import hashlib
import io
import json
import os
import socket
import struct
import urllib.error
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
# moonshine-ai/moonshine-streaming-* in FP32 (transformers, greedy, max_length = 6.5 tokens a second).
TEXT = {
    "moonshine-streaming-tiny": "And so, my fellow Americans, ask not what your country can do for you, "
                                "ask what you can do for your country.",
    "moonshine-streaming-small": "And so my fellow Americans, ask not what your country can do for you, "
                                 "ask what you can do for your country.",
    "moonshine-streaming-medium": "And so my fellow Americans, ask not what your country can do for you, "
                                  "ask what you can do for your country.",
}


def transcribe(url, model, audio, stream=False, **fields):
    boundary = "mm-moonshine-golden-fixture"
    body = bytearray()
    for name, value in {"model": model, **({"stream": "true"} if stream else {}), **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        if not stream:
            answer = json.load(response)
            return answer["segments"] if fields.get("response_format") == "verbose_json" else answer["text"]
        events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                  if line.startswith("data: {")]
    deltas = "".join(e["delta"] for e in events if e["type"] == "transcript.text.delta")
    done = next(e["text"] for e in events if e["type"] == "transcript.text.done")
    assert deltas == done, (deltas, done)
    return done


def resized(audio, seconds):
    with wave.open(io.BytesIO(audio)) as source:
        params, frames = source.getparams(), source.readframes(source.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams(params)
        target.writeframes((frames * 14)[:int(seconds * params.framerate) * params.sampwidth * params.nchannels])
    return out.getvalue()


def overflowing():
    """A float WAV of finite samples far outside [-1, 1]: the model's arithmetic overflows to NaN."""
    data = array.array("f", [3e38, -3e38] * 8000).tobytes()
    header = struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + header + b"data" + struct.pack("<I", len(data)) + data


def live(url, model, audio, finish=True, **fields):
    """Sends a 16-bit mono WAV over the live route as fast as it can and returns the closing message; with
    finish=False the stream stays open and the first text that arrives is returned. `fields` go into the session."""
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
        session = {"model": model, **fields}
        send(1, json.dumps({"type": "session.config", "session": session}).encode())
        for start in range(0, len(pcm), 128000):  # 2 s a message
            send(2, pcm[start:start + 128000])
        if finish:
            send(1, json.dumps({"type": "input_audio.done"}).encode())
        while True:
            event = receive()
            assert event["type"] != "error", event
            if event["type"] == ("transcript.text.done" if finish else "transcript.text.delta"):
                return event


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="moonshine-streaming-tiny", choices=TEXT)
    args = parser.parse_args()
    audio = args.sample.read_bytes()
    if hashlib.sha256(audio).hexdigest() != SAMPLE_SHA256:
        parser.exit(1, "not the documented sample\n")

    def ask(clip, stream=False):
        return transcribe(args.url, args.model, clip, stream)

    assert ask(audio) == TEXT[args.model], ask(audio)
    assert ask(audio, stream=True) == TEXT[args.model]
    # on a CPU 0.8 s is encoded apart from the longer ones, 150 s is more than one part
    clips = {n: resized(audio, n) for n in (0.05, 0.8, 3, 11, 25, 150)}
    alone = {n: ask(clip) for n, clip in clips.items()}
    with ThreadPoolExecutor(16) as pool:
        together = list(pool.map(lambda n: (n, ask(clips[n])), list(clips) * 8))
    # A batched CUDA kernel rounds differently, which can flip a near tie in three parts of repeated speech.
    for n, text in together:
        same = difflib.SequenceMatcher(None, alone[n].split(), text.split()).ratio()
        assert same == 1 if n <= 25 else same > 0.95, (n, alone[n], text)
    assert alone[150].count("fellow Americans") >= 8, alone[150]  # the model itself drops some repeats
    with ThreadPoolExecutor(8) as pool:
        spoken = pool.submit(live, args.url, args.model, clips[25])
        uploads = list(pool.map(lambda _: ask(clips[11]), range(6)))
        assert spoken.result()["text"].count("fellow Americans") >= 2, spoken.result()["text"]
    assert uploads == [alone[11]] * 6, uploads
    with wave.open(io.BytesIO(resized(audio, 2.5))) as source:  # one short phrase, then 2 s of silence
        params, frames = source.getparams(), source.readframes(source.getnframes())
    phrase = io.BytesIO()
    with wave.open(phrase, "wb") as target:
        target.setparams(params)
        target.writeframes(frames + bytes(2 * 2 * params.framerate))
    assert live(args.url, args.model, phrase.getvalue(), finish=False)["delta"]  # written without waiting for more
    with ThreadPoolExecutor(2) as pool:
        broken, fine = pool.submit(ask, overflowing()), pool.submit(ask, audio)
        assert fine.result() == TEXT[args.model], fine.result()
        assert broken.exception() is None or isinstance(broken.exception(), urllib.error.HTTPError), broken.exception()
    assert ask(audio) == TEXT[args.model]

    def limited(clip, limits, **fields):
        return transcribe(args.url, args.model, clip, control=json.dumps(limits), **fields)

    few = limited(audio, {"max_tokens": 4})  # greedy, so fewer tokens are the start of the same text
    assert TEXT[args.model].startswith(few) and 0 < len(few.split()) <= 4, few
    parts = limited(audio, {"max_chunk_sec": 3}, response_format="verbose_json")  # the sample is 11 s
    assert len(parts) >= 4 and all(part["end"] - part["start"] <= 3.001 for part in parts), parts
    assert "country" in " ".join(part["text"] for part in parts), parts
    # Short parts, live. A cut every 3 s can split a word, so only words between cuts are looked for.
    spoken = live(args.url, args.model, clips[25], control={"max_chunk_sec": 3})["text"]
    assert spoken.count("your country") >= 2, spoken
    for wrong in ({"max_tokens": 0}, {"max_tokens": 2.5}, {"max_chunk_sec": 31}, {"temperature": 1}):
        try:
            limited(audio, wrong)
            raise AssertionError(f"{wrong} was accepted")
        except urllib.error.HTTPError as error:
            assert error.code == 400, (wrong, error.code)
    print(f"{args.model} matches the publisher's transcript, alone, batched, streamed and beside a live stream")


if __name__ == "__main__":
    main()
