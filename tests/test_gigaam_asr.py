"""Check a running server's GigaAM answers against the publisher's.

  python3 tests/test_gigaam_asr.py speech.wav [--url http://127.0.0.1:8000] [--model gigaam-v4-rnnt]

speech.wav is the sample from docs/models/gigaam.md. The server batches concurrent requests, so the check also sends
recordings of different lengths at once, then streamed, live, cut at pauses and with a limited look ahead.
"""

import argparse
import array
import base64
import difflib
import hashlib
import io
import json
import os
import re
import socket
import struct
import urllib.error
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_SHA256 = "d8aaaa18a5098d7c6de0595ae7ac1e64cacd0d4022af3595213bdaf23be77e69"
# salute-developers/GigaAM 323ca698 with 32-bit weights and arithmetic; for models with two heads: sentences, then words.
TEXT = {
    "gigaam-v3-e2e-rnnt": ("Ничьих не требуя похвал, Счастлив уж я надеждой сладкой, Что дева с трепетом любви Посмотрит, "
                           "может быть, украдкой На песни грешные мои. У лукоморья дуб зелёный.",),
    "gigaam-v3-e2e-ctc": ("Ничьих, не требуя похвал, счастлив уж я надеждой сладкой, Что дева с трепетом любви посмотрит, "
                          "может быть украдкой На песни грешные мои. У лукоморья дуб зелёный.",),
    "gigaam-v3-rnnt": ("ничьих не требуя похвал счастлив уж я надеждой сладкой что дева с трепетом любви посмотрит может "
                       "быть украдкой на песни грешные мои у лукоморья дуб зеленый",),
    "gigaam-v3-ctc": ("ничьих не требуя похвал счастлив уж я надеждой сладкой что дева с трепетом любви посмотрит может "
                      "быть украдкой на песни грешные мои у лукоморья дуб зеленый",),
    "gigaam-v4-rnnt": ("Ничьих не требуя похвал, Счастлив уж я надежды сладкой, Что дева с трепетом любви Посмотрит, может "
                       "быть, украдкой На песни грешные мои У лукоморья дуб зелёный",
                       "ничьих не требуя похвал счастлив уж я надежды сладкой что дева с трепетом любви посмотрит может "
                       "быть украдкой на песни грешные мои у лукоморья дуб зеленый"),
    "gigaam-v4-ctc": ("Ничьих, не требуя похвал, Счастлив уж я надежды сладкой, Что дева с трепетом любви Посмотрит, может "
                      "быть, украдкой, На песни грешные мои. У лукоморья дуб зелёный",
                      "ничьих не требуя похвал счастлив уж я надежды сладкой что дева с трепетом любви посмотрит может "
                      "быть украдкой на песни грешные мои у лукоморья дуб зеленый"),
    "gigaam-multilingual-v2-rnnt": ("Ничьих не требуя похвал, Счастлив уж я надеждой сладкой, Что дева с трепетом любви "
                                    "Посмотрит, может быть, украдкой На песни грешные мои У лукоморья дуб зелёный",
                                    "ничьих не требуя похвал счастлив уж я надеждой сладкой что дева с трепетом любви "
                                    "посмотрит может быть украдкой на песни грешные мои у лукоморья дуб зелёный"),
}


def transcribe(url, model, audio, **fields):
    boundary = "mm-gigaam-golden-fixture"
    body = bytearray()
    for name, value in {"model": model, "response_format": "json", **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        if "stream" not in fields:
            return json.load(response)["text"]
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


def live(url, model, audio, finish=True, **control):
    """Sends a 16-bit mono WAV over the live route as fast as it can and returns the text its deltas make; with
    finish=False the stream stays open and the first text that arrives is returned."""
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
        session = {"model": model, "control": control}
        send(1, json.dumps({"type": "session.config", "session": session}).encode())
        for start in range(0, len(pcm), 128000):  # 2 s a message
            send(2, pcm[start:start + 128000])
        if finish:
            send(1, json.dumps({"type": "input_audio.done"}).encode())
        text = ""
        while True:
            event = receive()
            if event["type"] == "error":
                raise ValueError(event)
            if event["type"] == "transcript.text.delta":
                text += event["delta"]
                if not finish:
                    return text
            if event["type"] == "transcript.text.done":
                assert " ".join(text.split()) == " ".join(event["text"].split()), (text, event)
                return text


def alike(a, b):
    """How much of the words is the same, without punctuation and capitals."""
    return difflib.SequenceMatcher(None, *(re.findall(r"\w+", x.lower()) for x in (a, b)), autojunk=False).ratio()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="gigaam-v4-rnnt", choices=TEXT)
    args = parser.parse_args()
    audio = args.sample.read_bytes()
    if hashlib.sha256(audio).hexdigest() != SAMPLE_SHA256:
        parser.exit(1, "not the documented sample\n")
    want = TEXT[args.model]
    two_heads = len(want) > 1

    def ask(clip, **fields):
        return transcribe(args.url, args.model, clip, **fields)

    assert ask(audio) == want[0], ask(audio)
    assert ask(audio, stream="true") == want[0]
    for head, text in zip(("e2e", "raw"), want if two_heads else ()):
        assert ask(audio, control=json.dumps({"head": head})) == text
    clips = {n: resized(audio, n) for n in (0.05, 3, 11, 25, 150)}  # 150 s is cut at pauses
    alone = {n: ask(clip) for n, clip in clips.items()}
    with ThreadPoolExecutor(16) as pool:
        together = list(pool.map(lambda n: (n, ask(clips[n])), list(clips) * 8))
    for n, text in together:  # a batched GPU kernel rounds differently, which can flip a near tie
        assert text == alone[n] or alike(alone[n], text) > 0.95, (n, alone[n], text)
    assert alone[150].lower().count("лукоморья") >= 12, alone[150]
    assert ask(clips[150], stream="true") == alone[150]
    assert alike(ask(clips[150], control='{"strict_limit_duration":15}'), alone[150]) > 0.8
    assert alike(ask(audio, vad="true"), want[0]) > 0.8
    for wrong in ({"language": "ja"}, {"control": '{"strict_limit_duration":40}'}, {"control": '{"depth":1}'}):
        try:
            raise AssertionError(f"{wrong} was accepted: {ask(audio, **wrong)}")
        except urllib.error.HTTPError as error:
            assert error.code == 400, (wrong, error.code)
    if two_heads:
        for ahead in (160, 640):
            heard = ask(audio, control=json.dumps({"future_context_ms": ahead}))
            assert alike(heard, want[0]) > 0.7, heard
            with ThreadPoolExecutor(9) as pool:
                spoken = [pool.submit(live, args.url, args.model, audio, future_context_ms=ahead) for _ in range(8)]
                assert alike(ask(clips[11]), alone[11]) > 0.95
                for text in spoken:
                    assert alike(text.result(), heard) > 0.95, (ahead, text.result(), heard)
        assert live(args.url, args.model, clips[25], finish=False)  # written while the stream is open
    else:
        try:
            raise AssertionError(live(args.url, args.model, audio))
        except ValueError as error:
            print("live audio:", error)
    with ThreadPoolExecutor(2) as pool:
        broken, fine = pool.submit(ask, overflowing()), pool.submit(ask, audio)
        assert fine.result() == want[0], fine.result()
        assert broken.exception() is None or isinstance(broken.exception(), urllib.error.HTTPError), broken.exception()
    assert ask(audio) == want[0]
    print(f"{args.model} matches the publisher's transcript, alone, batched and streamed" + (", and live" if two_heads else ""))


if __name__ == "__main__":
    main()
