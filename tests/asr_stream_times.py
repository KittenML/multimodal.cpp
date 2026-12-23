"""A streamed transcript ends with segment times when the request asks for them, a recording longer than the model takes
at once, whole or live, comes back as one transcript, and with vad the model hears only the parts with speech."""

from array import array
import http.client
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def wav(samples, rate=16000):
    """Takes samples, or how many zeros."""
    data = bytes(2 * samples) if isinstance(samples, int) else array("h", samples).tobytes()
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


def frame(stream):
    head = stream.read(2)
    size = head[1] & 127
    size = int.from_bytes(stream.read({126: 2, 127: 8}[size]), "big") if size > 125 else size
    return head[0] & 15, stream.read(size)


def live(port, audio, step, last="input_audio.done", until_closed=False, **session):
    """Sends float samples over the WebSocket and returns the events up to the one that ends the session."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn, conn.makefile("rb") as stream:
        def send(opcode, data):
            size = len(data)
            head = bytes([0x80 | size]) if size < 126 else b"\xfe" + size.to_bytes(2, "big") if size < 65536 else \
                b"\xff" + size.to_bytes(8, "big")
            conn.sendall(bytes([0x80 | opcode]) + head + bytes(4) + data)

        conn.sendall(b"GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: a\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
                     b"Sec-WebSocket-Key: c2VydmUtdGVzdC1rZXkhIQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
        while stream.readline() != b"\r\n":
            pass
        send(1, json.dumps({"type": "session.config", "session": {
            "model": "stub-asr", "timestamp_granularities": ["segment"], **session}}).encode())
        events = []
        for at in range(0, len(audio), step):
            send(2, audio[at:at + step].tobytes())
            while session.get("prompt") == "early" and not any("delta" in event for event in events):
                events.append(json.loads(frame(stream)[1]))
        if last == "cancel":  # when the first part is over
            while not events or events[-1]["type"] != "transcript.text.snapshot":
                events.append(json.loads(frame(stream)[1]))
        send(1, json.dumps({"type": last}).encode())
        while not events or events[-1]["type"] not in ("transcript.text.done", "transcript.cancelled", "error"):
            events.append(json.loads(frame(stream)[1]))
        assert frame(stream)[0] == 8
        if until_closed:
            try:
                assert stream.read() == b""
            except ConnectionResetError:  # Windows drops a client that did not answer the close with a reset
                assert sys.platform == "win32"
        return events


def check_live(port):
    # A client that does not answer the close does not hold the model for long. The socket's own limit is 10 seconds.
    live(port, array("f", bytes(4 * 1600)), 1600, until_closed=True)
    def parts(*sizes):
        return [f"stub transcript: {n} samples at 16000 Hz" for n in sizes]

    def spans(event):
        return [(s["start"], s["end"], s["text"]) for s in event["segments"]]

    def rising(seconds):  # every moment is louder than the ones before it
        return array("f", (i / 1e6 * (1 if i % 2 else -1) for i in range(seconds * 16000)))

    done = live(port, array("f", bytes(4 * 144000)), 1600)[-1]
    assert spans(done) == [(0, 9, *parts(144000))], done
    # Silence ends a part after 10 of the 20 seconds, and the next one starts 0.2 seconds before that.
    silence = array("f", bytes(4 * 720000))
    texts = parts(160000, 160000, 160000, 160000, 92800)
    for step in (1600, 3700, 250000):
        events = live(port, silence, step)
        done = events[-1]
        assert done["text"] == " ".join(texts) and done["effective"]["audio_duration_s"] == 45, done
        assert spans(done) == list(zip((0, 9.8, 19.6, 29.4, 39.2), (10, 19.8, 29.6, 39.4, 45), texts)), done
        shown = [(e["text"], e["audio_end_ms"]) for e in events if e["type"] == "transcript.text.snapshot"]
        assert shown == [(" ".join(texts[:n]), (9800 * n) + 200) for n in range(1, 5)], events
    pause = rising(24)
    pause[224000:232000] = array("f", bytes(4 * 8000))  # half a second, 14 seconds in
    assert live(port, pause, 1600)[-1]["text"] == " ".join(parts(228800, 158400))
    assert live(port, rising(25), 1600)[-1]["text"] == " ".join(parts(320000, 83200)), "no quiet moment"
    done = live(port, silence, 1600, prompt="silence")[-1]
    assert (done["text"], done["segments"]) == ("", []), done
    for _ in range(40):  # some of them come while the next part starts
        assert live(port, silence, 1600, last="cancel")[-1]["type"] == "transcript.cancelled"
    for step in (1600, 3700, 250000):  # the client still sends when the second part is refused
        refused = live(port, silence, step, prompt="busy")[-1]
        assert refused["type"] == "error" and refused["error"]["message"] == "too many requests", refused
    assert live(port, silence[:16000], 1600)[-1]["text"] == parts(16000)[0], "the cancelled session is over"
    # A model that takes 40 seconds gets shorter parts too, unless it shows text while the audio comes.
    assert live(port, silence, 1600, model="stub-long")[-1]["text"].startswith(texts[0] + " ")
    behind = live(port, silence, 250000, model="stub-long", prompt="slow")  # longer ones when more than 20 seconds wait
    assert behind[-1]["text"] == " ".join(parts(160000, 240000, 240000, 89600)), behind
    shown = live(port, silence, 1600, model="stub-long", prompt="early")
    assert shown[-1]["text"] == " ".join(parts(400000, 323200)), shown


def voice(seconds, wander=0):
    """A buzz through two resonances that open and close four times a second, which the detector takes for speech. For
    more than a few seconds of it, everything has to wander."""
    phase, sound, ringing = 0, [], [(0, 0), (0, 0)]
    for i in range(seconds * 16000):
        t = i / 16000
        phase += (120 + 20 * math.sin(3 * math.pi * t) + wander * 40 * math.sin(0.74 * math.pi * t)) / 16000
        pulse = int(phase)
        phase -= pulse
        mouth, drift = 0.5 - 0.5 * math.cos(8 * math.pi * t), wander * math.sin(1.22 * math.pi * t)
        for n, pitch in enumerate((300 + 500 * mouth + 120 * drift, 2200 - 900 * mouth + 300 * drift)):
            ring, (last, older) = math.exp(-90 * math.pi / 16000), ringing[n]
            ringing[n] = pulse + 2 * ring * math.cos(math.pi * pitch / 8000) * last - ring * ring * older, last
        sound.append(round(1966 * mouth * (ringing[0][0] + ringing[1][0])))
    return sound


def check_subtitles(port):
    """One long segment becomes lines that fit on a screen, and the pause in the recording tells when the next begins."""
    first, second = ("The first sentence takes as long\nas the one that comes after it.",
                     "The second sentence takes as long\nas the one that came before it.")
    recording = [0] * 8000 + voice(4) + [0] * 16000 + voice(4) + [0] * 8000
    raw = post(port, [recording], response_format="vtt", prompt="read " + f"{first} {second}".replace("\n", " "))
    head, *lines = raw.strip().split("\n\n")
    times = [[float(at[6:]) for at in line.split("\n")[0].split(" --> ")] for line in lines]
    assert head == "WEBVTT" and [line.split("\n", 1)[1] for line in lines] == [first, second], raw
    assert all(abs(a - b) < 0.3 for a, b in zip(sum(times, []), (0.5, 4.5, 5.5, 9.5))), raw


def check_speech_only(port):
    def ask(samples, form="verbose_json", **fields):
        raw = post(port, [samples], response_format=form, vad="true", **fields)
        return json.loads(raw) if form == "verbose_json" else raw

    speech = voice(2)
    recording = [0] * 48000 + speech + [0] * 80000 + speech + [0] * 16000
    heard = ask(recording)
    assert [(s["start"], s["end"]) for s in heard["segments"]] == [(2.608, 5.456), (9.616, 12.432)], heard
    texts = [f"stub transcript: {n} samples at 16000 Hz" for n in (45568, 45056)]
    assert heard["text"] == " ".join(texts) and heard["duration"] == 13, heard
    assert transcribe(port, recording, vad="true")["text"] == " ".join(texts)
    assert json.loads(post(port, [recording], vad="false"))["text"] == "stub transcript: 208000 samples at 16000 Hz"
    # A pause of less than two seconds stays in, and more speech than the model takes at once is still cut.
    assert len(ask(speech + [0] * 24000 + speech)["segments"]) == 1
    assert len(ask([0] * 160000 + speech * 12)["segments"]) == 2
    nothing = ask(160000)
    assert (nothing["text"], nothing["segments"], nothing["duration"]) == ("", [], 10), nothing
    assert (ask(160000, "text").strip(), ask(160000, "srt").strip()) == ("", "")
    assert transcribe(port, 160000, vad="true")["text"] == ""
    row = "stub transcript: {} samples at 16000 Hz\n\n"
    assert ask(recording, "srt") == ("1\n00:00:02,608 --> 00:00:05,456\n" + row.format(45568) +
                                     "2\n00:00:09,616 --> 00:00:12,432\n" + row.format(45056))
    both = json.loads(post(port, [160000, recording], vad="true"))["transcripts"]
    assert [file["text"] for file in both] == ["", " ".join(texts)], both
    assert json.loads(post(port, [8000], vad="maybe", status=400))["error"]["param"] == "vad"
    # A text to align belongs to the whole recording.
    refused = json.loads(post(port, [recording], vad="true", control='{"align_text": "Hello."}', status=400))
    assert refused["error"]["param"] == "align_text", refused


def check_turns(port):
    """With vad, live audio is written down turn by turn, and the model hears nothing in between."""
    speech = [sample / 32768 for sample in voice(2)]
    audio = array("f", [0] * 48000 + speech + [0] * 80000 + speech + [0] * 32000)
    texts = [f"stub transcript: {n} samples at 16000 Hz" for n in (45568, 45056)]
    audio[100], audio[90000] = float("nan"), 1e30  # broken samples change nothing
    for step in (1600, 3700, 250000):
        events = live(port, audio, step, vad=True)
        told = [(e["type"].split(".")[1], e.get("audio_start_ms", e.get("audio_end_ms"))) for e in events
                if e["type"].startswith("input_audio.")]
        assert told == [("speech_started", 2608), ("speech_stopped", 5456),
                        ("speech_started", 9616), ("speech_stopped", 12432)], events
        turns = [(e["start"], e["end"], e["text"]) for e in events if e["type"] == "transcript.text.turn"]
        assert turns == [(2.608, 5.456, texts[0]), (9.616, 12.432, texts[1])], events
        done = events[-1]
        assert (done["text"], done["effective"]["audio_duration_s"]) == (" ".join(texts), 14), done
        assert [(s["start"], s["end"]) for s in done["segments"]] == [(2.608, 5.456), (9.616, 12.432)], done
    # The client stops in the middle of a word, or before anybody spoke, or gives up.
    cut = live(port, audio[:64000], 1600, vad=True)
    assert [e["type"] for e in cut if "speech_" in e["type"]] == ["input_audio.speech_started", "input_audio.speech_stopped"], cut
    assert [(e["start"], e["end"]) for e in cut if e["type"] == "transcript.text.turn"] == [(2.608, 4)], cut
    nobody = live(port, array("f", bytes(4 * 48000)), 1600, vad=True)
    assert [e["type"] for e in nobody if e["type"] != "session.updated" and e["type"] != "session.created"] == ["transcript.text.done"], nobody
    assert (nobody[-1]["text"], nobody[-1]["segments"]) == ("", []), nobody
    # A shorter pause ends no turn, unless the client asks for that. A long turn still comes in parts, as one turn.
    pause = array("f", speech + [0] * 9600 + speech + [0] * 32000)
    turns = lambda events: sum(e["type"] == "transcript.text.turn" for e in events)
    assert (turns(live(port, pause, 1600, vad=True)), turns(live(port, pause, 1600, vad=True, silence_ms=300))) == (1, 2)
    long = live(port, array("f", [sample / 32768 for sample in voice(18, 1)] + [0] * 96000 + speech), 1600, vad=True,
                silence_ms=5000)
    assert (turns(long), len(long[-1]["segments"])) == (2, 3), long
    # A turn that begins with a short word before a pause has that word, however the audio comes.
    word = array("f", [0] * 48000 + speech[:3040] + [0] * 48000 + speech + [0] * 32000)
    begins = [[e["start"] for e in live(port, word, step, vad=True, silence_ms=5000) if e["type"] == "transcript.text.turn"]
              for step in (1600, 16000, len(word))]
    assert begins == [begins[-1]] * 3 and begins[0][0] < 3.2, begins
    for wrong in ({"vad": "yes"}, {"vad": True, "silence_ms": 5}) * 10:  # one error, whatever the client still sends
        assert live(port, audio[:16000], 160, **wrong)[-1]["error"]["code"].startswith("invalid_"), wrong


def check_memory(port, process):
    """A recording whose second part is refused does not stay in memory."""
    def resident():
        status = Path(f"/proc/{process.pid}/status")
        return int(status.read_text().split("VmRSS:")[1].split()[0]) if status.exists() else 0  # KiB

    before = 0
    for n in range(10):  # each is 10 minutes, 37 MiB of samples
        assert "too many requests" in post(port, [9600000], prompt="busy", status=429)
        before = before or resident()
    assert resident() - before < 150_000, f"{before} KiB, then {resident()} KiB"


def main(server):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "server.json"
        config.write_text(json.dumps({"engines": {"default": {"device_kind": "cpu"}, "second": {"device_kind": "cpu"}},
                                      "models": [{"name": "stub-asr", "backend": "multimodal", "max_inflight": 1},
                                                 {"name": "stub-long", "plugin": "stub-asr", "backend": "multimodal",
                                                  "engine": "second", "options": {"max_audio_s": 40}}]}))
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
            check_live(port)
            check_subtitles(port)
            check_speech_only(port)
            check_turns(port)
            check_memory(port, process)
            # 100 samples a second make a small file of a very long recording.
            assert "longer than 4 hours" in post(port, [1440100], rate=100, status=400)
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
