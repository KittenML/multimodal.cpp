"""[pause:1.5s] in a text for speech leaves that much silence, and [voice:NAME] changes the voice, in every way to ask."""

import base64
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from asr_stream_times import frame

RATE = 24000


def post(port, text, status=200, *, accept=None, **fields):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    body = dict({"model": "stub-tts", "input": text, "response_format": "pcm", "seed": 7}, **fields)
    headers = {"Content-Type": "application/json"}
    if accept:
        headers["Accept"] = accept
    client.request("POST", "/v1/audio/speech", json.dumps(body), headers)
    response = client.getresponse()
    raw = response.read()
    assert response.status == status, raw[:500]
    return raw


def silence(seconds):
    return bytes(2 * round(seconds * RATE))


@contextmanager
def listening(server, config, port, *options):
    process = subprocess.Popen([server, "--config", config, "--host", "127.0.0.1", "--port", str(port), *options])
    try:
        for _ in range(100):
            assert process.poll() is None, "the server did not start"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("the server did not listen")
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)


def speech_socket(port, text, **fields):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn, conn.makefile("rb") as stream:
        conn.sendall(b"GET /v1/audio/speech/stream HTTP/1.1\r\nHost: localhost\r\n"
                     b"Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
                     b"Sec-WebSocket-Key: c2VydmUtdGVzdC1rZXkhIQ==\r\n\r\n")
        assert b"101" in stream.readline()
        while stream.readline() not in (b"\r\n", b""):
            pass
        body = json.dumps(dict({"type": "speech.create", "model": "stub-tts", "input": text, "stream": False}, **fields)).encode()
        header = b"\x81" + (bytes([0x80 | len(body)]) if len(body) < 126 else b"\xfe" + len(body).to_bytes(2, "big"))
        conn.sendall(header + bytes(4) + body)
        while True:
            opcode, payload = frame(stream)
            if opcode == 1:
                event = json.loads(payload)
                if event["type"] in ("error", "speech.done"):
                    return event


def main(server):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "server.json"
        config.write_text(json.dumps({"engines": {name: {"device_kind": "cpu"} for name in ("default", "second", "third", "fourth", "fifth")},
                                      "models": [{"name": "stub-tts", "backend": "multimodal", "max_inflight": 1},
                                                 {"name": "brief", "plugin": "stub-tts", "backend": "multimodal",
                                                  "engine": "third", "max_chunk_chars": 12},
                                                 {"name": "moody", "plugin": "stub-tts", "backend": "multimodal",
                                                  "engine": "fourth", "expression_tags": True},
                                                 {"name": "designed", "plugin": "stub-tts", "backend": "multimodal",
                                                  "engine": "fifth", "max_chunk_chars": 12, "parts_go_on": True},
                                                 {"name": "slow", "plugin": "stub-tts", "backend": "multimodal",
                                                  "engine": "second", "options": {"chunk_delay_ms": 1200}}]}))
        with listening(server, config, port, "--request-timeout-s", "2", "--max-buffered-mb", "1"):
            hello, bye = post(port, "Hello."), post(port, "Bye now.")
            # Even stream=true buffers a complete WAV. If the engine fails after PCM, send its JSON error.
            for stream in (False, True):
                wav = post(port, "Hello.", response_format="wav", stream=stream)
                assert wav[:4] == b"RIFF" and wav[44:] == hello, stream
                failed = post(port, "break after this sound", status=400, response_format="wav", stream=stream)
                assert "raise max_new_tokens" in json.loads(failed)["error"]["message"], failed
            other = post(port, "Bye now.", voice="beta")
            assert other != bye, "the stub's voices differ"
            assert hello != bye and any(hello), "the stub makes sound"
            for text, sound in {
                "Hello. [pause:1.5s] Bye now.": hello + silence(1.5) + bye,
                "Hello.\n[PAUSE: 250ms]\nBye now.": hello + silence(0.25) + bye,
                "[pause:1]Hello.[pause:0.5s] ... [pause:2s]Bye now.[pause:3s]": silence(1) + hello + silence(2.5) + bye + silence(3),
                "Hello.[pause:0s]Bye now.": hello + bye,
                "Hello. [voice:beta] Bye now. [Voice: alpha]Hello.": hello + other + hello,
                "[voice:beta][pause:1s]Bye now.[pause:0.5s]Bye now.": silence(1) + other + silence(0.5) + other,
                "\u3002[pause:1s]Hello.[pause:0.5s]\u00a0\u2022\u060c\U0001f44d[pause:1s]\u200b": silence(1) + hello + silence(1.5),
                "Hello.[pause:1s]\u00e9t\u00e9": hello + silence(1) + post(port, "\u00e9t\u00e9"),
            }.items():
                for stream in (True, False):
                    assert post(port, text, stream=stream) == sound, (text, stream)
                wav = post(port, text, response_format="wav")
                assert wav[:4] == b"RIFF" and wav[44:] == sound, text
                events = [json.loads(line[5:]) for line in post(port, text, stream_format="sse").decode().splitlines()
                          if line.startswith("data: {")]
                assert b"".join(base64.b64decode(e["audio"]) for e in events if e["type"] == "speech.audio.delta") == sound, text
            half_a_minute = 30 * RATE * 2  # more than a client may leave unread, which must not cut off an answer in one piece
            assert len(post(port, "a" * 600, stream=False)) == half_a_minute
            assert len(post(port, "a" * 600, response_format="wav")) == 44 + half_a_minute
            long_text = "[pause:8s] Hello."
            ndjson = post(port, long_text, accept="application/x-ndjson", sample_rate=RATE, channels=1,
                          encoding="pcm_s16le", stream=True, settings={})
            lines = ndjson.splitlines()
            assert max(map(len, lines)) < 350_000, "large PCM must be sent in bounded NDJSON events"
            metadata, *events, final = map(json.loads, lines)
            assert len(events) > 1 and all(event["type"] == "audio" for event in events)
            expected = silence(8) + hello
            assert metadata["type"] == "metadata" and final["sample_count"] == len(expected) // 2
            assert b"".join(base64.b64decode(event["pcm_b64"]) for event in events) == expected
            if Path("/usr/bin/ffmpeg").exists():
                assert len(post(port, "a" * 600, response_format="mp3")) > 100_000
                for text in ("Hello.", "Hello. [pause:1.5s] Bye now."):
                    flac = post(port, text, response_format="flac")  # STREAMINFO ends with its number of samples
                    assert flac[:4] == b"fLaC" and int.from_bytes(flac[21:26], "big") % 2**36 == len(post(port, text)) // 2
            for text in ("Hello [pause] there", "Hello [pause:x] there", "Hello [pause:-1s] there", "[1] Hello", "[pause:1" + " " * 300):
                assert len(post(port, text)) == len(text) * RATE // 20 * 2, "text without a pause changed: " + text
            assert b"no words" in post(port, "[pause:2s] ...", status=400)
            # A model that reads only so much at once gets a long text in pieces: at a sentence, else a comma or a space.
            for text, pieces in {
                "Hello. Bye now.": ["Hello.", "Bye now."],
                " One, two. Three, four five six ": ["One, two.", "Three,", "four five", "six"],
                "abcdefghijklmnop": ["abcdefghijkl", "mnop"],
                "Hello. [pause:1s]Bye now. Hello. ...": ["Hello.", None, "Bye now.", "Hello. ..."],
                "你好。再见了。": ["你好。", "再见了。"],  # Chinese and Japanese: no space after a mark
                "我们，去公园。": ["我们，", "去公园。"],
                "「好。」行こう": ["「好。」", "行こう"],
            }.items():
                sound = b"".join(silence(1) if piece is None else post(port, piece) for piece in pieces)
                assert post(port, text, model="brief", stream=False) == sound, text
            assert post(port, "Hello.", model="brief") == hello
            # VoiceDesign makes its voice up for each text: every later part goes on from the first.
            on = {"continue_audio_b64": "UklGR", "continue_text": "Hello."}
            later = [post(port, piece, control=on) for piece in ("Bye now.", "See you.")]
            assert later[0] != bye, "the stub ignores the control"
            for stream in (True, False):
                assert post(port, "Hello. Bye now. See you.", model="designed", stream=stream) == hello + b"".join(later), stream
            assert post(port, "Hello. [voice:alpha] Bye now.", voice="beta") == post(port, "Hello.", voice="beta") + bye
            # KittenTTS 2: a tag anywhere counts for every part of the text, and a feeling alone is nothing to say.
            def part(text, emotion=True, **fields):
                return post(port, text, model="moody", control={"emotion": emotion}, **fields)

            gap, plain = silence(1), post(port, "Bye now.", model="moody")
            assert part("Bye now.") != plain, "the stub ignores the control"
            for text, sound in {
                "[sad] Hello. [pause:1s] Bye now.": part("[sad] Hello.") + gap + part("Bye now."),
                "Hello. [pause:1s] [SAD] Bye now.": part("Hello.") + gap + part("[SAD] Bye now."),
                "<sigh> [pause:1s] Bye now.": part("<sigh>") + gap + part("Bye now."),
                "(((Hello))) there. [voice:beta] Bye now.": part("(((Hello))) there.") + part("Bye now.", voice="beta"),
                "Hello. [pause:1s] [voice:beta] Bye now. [joyful]": part("Hello.") + gap + part("Bye now. [joyful]", voice="beta"),
                "[sad] [voice:beta] Bye now.": part("Bye now.", voice="beta"),
                "[sad] [pause:1s] Bye now. [pause:1s] [sad]": gap + part("Bye now.") + gap,
                "(((  ))) Hello. [pause:1s] Bye now.": post(port, "(((  ))) Hello.", model="moody") + gap + plain,
            }.items():
                for stream in (True, False):
                    assert post(port, text, model="moody", stream=stream) == sound, (text, stream)
            assert post(port, "[sad] Hello. [pause:1s] Bye now.", model="moody", control={"emotion": False}) == \
                part("[sad] Hello.", False) + gap + part("Bye now.", False), "the client's own choice stands"
            assert post(port, "[sad] Hello. [pause:1s] Bye now.") == post(port, "[sad] Hello.") + gap + bye, "other models"
            assert b"unknown voice 'nobody'" in post(port, "Hello. [voice:nobody] Bye now.", status=400)
            # OpenAI's voice names, which apps send unasked, get the default voice of a model without them.
            assert post(port, "Bye now.", voice="alloy") == post(port, "Bye now.", voice="onyx") == bye
            assert b"deadline" in post(port, "a[pause:1s]b", status=504, model="slow", stream=False), "the second part takes too long"
            # Long text does not override an explicitly configured request limit.
            slow_text = "a" * 25 + "[pause:1s]" + "b" * 25
            assert b"deadline" in post(port, slow_text, status=504, model="slow", stream=False)
            assert speech_socket(port, slow_text, control={"require_short_deadline": True})["type"] == "speech.done"
            # Every model takes 50,000 characters unless --max-input-chars says otherwise.
            assert len(post(port, "a " * 25_000, stream=False)) == half_a_minute
            assert b"longer than 50000" in post(port, "a " * 25_000 + "a", status=413)
            for text in ("a[pause:61s]b", "a[pause:40s][pause:40s]b", "a[pause:60s]" * 11):
                assert b"10 minutes" in post(port, text, status=400), text
        with listening(server, config, port):
            control = {"require_extended_deadline": True}
            assert b"not extended" in post(port, "short text", status=400, control=control, stream=False)
            assert len(post(port, "a " * 10_000, control=control, stream=False)) == half_a_minute
            assert speech_socket(port, "a " * 10_000, control=control)["type"] == "speech.done"
        with listening(server, config, port, "--request-timeout-s", "600"):
            assert b"not extended" in post(port, "a " * 10_000, status=400, control=control, stream=False)


if __name__ == "__main__":
    main(sys.argv[1])
