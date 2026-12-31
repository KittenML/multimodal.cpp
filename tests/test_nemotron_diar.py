"""Check a running server's Nemotron 3 Diarization answers against the publisher's FP32 speaker turns.

  python3 tests/test_nemotron_diar.py meeting.wav [--url http://127.0.0.1:8000]

meeting.wav is 100.015 s of the AMI Meeting Corpus recording EN2002a (headset mix, starting at 300 s), as
16 kHz mono 16-bit PCM WAV: four people talking. The check covers an upload (chunked, long enough to compress the
speaker cache), the same upload as a stream of events, frame probabilities and embeddings, the attention setting, the
post-processing order, two files in one request, a live stream at low latency, and eight requests at once.
"""

import argparse
import array
import base64
import hashlib
import io
import json
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_nemotron_asr import events, post

MODEL = "nemotron-3-diarization"
PCM_SHA256 = "416b3ce8f89448ae6e49e3784f6619e3341c1ff30d35aed80d294af1864e09f8"  # of the samples, not the file
# (start, end, speaker) from nvidia/Nemotron-3-Diarization @ 52a43267 in FP32 with exact attention (transformers):
# the offline pass, and streaming at low latency.
UPLOADED = [(0.0, 2.42, 0), (0.98, 3.92, 1), (1.64, 1.78, 2), (2.08, 2.37, 2), (3.36, 8.17, 2), (8.69, 12.86, 2),
            (13.13, 13.52, 2), (14.02, 15.12, 2), (15.48, 17.13, 2), (16.58, 19.78, 1), (17.88, 18.16, 2),
            (19.21, 19.46, 2), (21.37, 22.2, 1), (22.39, 26.79, 1), (25.98, 26.21, 2), (27.32, 32.28, 1),
            (32.74, 33.52, 2), (33.84, 34.17, 0), (34.07, 35.54, 1), (35.35, 35.7, 0), (36.52, 40.28, 0),
            (40.66, 41.59, 0), (41.8, 43.57, 0), (43.86, 46.01, 0), (46.27, 47.11, 0), (47.49, 47.94, 0),
            (48.4, 48.78, 0), (49.01, 51.08, 0), (52.12, 54.4, 0), (54.74, 59.25, 1), (54.95, 56.3, 0),
            (58.85, 59.86, 0), (59.5, 59.91, 3), (59.52, 64.24, 1), (64.42, 68.9, 3), (66.96, 67.28, 1),
            (67.36, 67.84, 2), (67.87, 68.41, 1), (69.34, 71.92, 1), (74.73, 74.98, 3), (75.51, 76.34, 3),
            (76.27, 76.42, 0), (76.29, 77.21, 2), (77.91, 81.76, 2), (77.92, 78.28, 1), (78.11, 79.43, 3),
            (82.33, 87.33, 2), (85.69, 86.05, 1), (86.86, 87.35, 1), (87.56, 89.92, 1), (87.7, 87.87, 2),
            (90.24, 92.54, 1), (92.99, 96.68, 1), (96.92, 97.62, 1), (97.67, 97.84, 2), (98.1, 98.23, 2),
            (98.15, 98.42, 0), (98.6, 98.85, 1), (99.03, 99.17, 2), (99.55, 100.01, 1)]
LIVE = [(0.0, 1.14, 0), (0.97, 3.92, 1), (1.35, 1.44, 2), (1.44, 2.43, 0), (1.65, 1.74, 2), (2.08, 2.35, 2),
        (3.37, 8.17, 2), (8.69, 12.87, 2), (13.13, 13.51, 2), (14.03, 15.12, 2), (15.48, 17.13, 2),
        (16.58, 19.78, 1), (17.88, 18.16, 2), (19.21, 19.46, 2), (21.37, 22.19, 1), (22.4, 26.79, 1),
        (25.99, 26.21, 2), (27.32, 32.28, 1), (32.73, 33.19, 3), (33.3, 33.52, 2), (33.84, 34.17, 0),
        (34.07, 35.53, 1), (35.34, 35.71, 0), (36.51, 40.28, 0), (40.66, 41.58, 0), (41.78, 43.57, 0),
        (43.86, 46.02, 0), (46.27, 47.11, 0), (47.5, 47.94, 0), (48.4, 48.77, 0), (49.01, 51.08, 0),
        (52.12, 54.4, 0), (54.73, 59.26, 1), (54.95, 56.31, 0), (58.84, 59.86, 0), (59.51, 64.24, 1),
        (59.51, 59.88, 3), (64.43, 68.9, 3), (66.94, 67.3, 1), (67.35, 68.32, 2), (67.87, 68.37, 1),
        (69.34, 71.93, 1), (74.73, 74.97, 3), (75.51, 76.34, 3), (76.27, 76.44, 0), (76.28, 77.21, 2),
        (77.91, 81.76, 2), (77.93, 78.29, 1), (78.11, 79.43, 3), (82.33, 87.33, 2), (85.69, 86.06, 1),
        (86.86, 87.35, 1), (87.56, 89.92, 1), (87.7, 87.86, 2), (90.24, 92.54, 1), (92.99, 96.68, 1),
        (96.92, 97.63, 1), (97.67, 97.84, 2), (98.1, 98.23, 2), (98.16, 98.42, 0), (98.6, 98.85, 1),
        (99.03, 99.18, 2), (99.55, 100.01, 1)]


def differing(got, want):
    """10 ms speaker frames that one list of turns has and the other lacks."""
    def frames(turns):
        return {(speaker, t) for start, end, speaker in turns for t in range(round(start * 100), round(end * 100))}
    return len(frames(got) ^ frames(want))


def turn(segment):
    assert segment["speaker"].startswith("speaker_"), segment
    return segment["start"], segment["end"], int(segment["speaker"].removeprefix("speaker_"))


def upload(url, audio, control=None, **fields):
    fields = {"model": MODEL, "response_format": "verbose_json", **fields}
    if control:
        fields["control"] = json.dumps(control)
    return post(url, audio, fields)


def two_files(url, audio, **fields):
    """The same WAV twice in one request."""
    boundary = "mm-diar-two-files"
    body = bytearray()
    for name, value in {"model": MODEL, **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name in ("a.wav", "b.wav"):
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                    'Content-Type: audio/wav\r\n\r\n'.encode() + audio + b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        return json.loads(response.read())["transcripts"]


def vectors(url, audio, **control):
    found = json.loads(upload(url, audio, {"frame_embeddings": True, **control}))["frame_embeddings"]
    values = array.array("f", base64.b64decode(found["data"]))  # little-endian, as every supported platform
    assert (found["frames"], found["dim"], found["frame_ms"]) == (1250, 512, 80) and len(values) == 1250 * 512
    return values


def check(name, got, want):
    # Half a second of slack over 100 s: F16 attention and TF32 on a GPU move a boundary by a frame or two.
    off = differing(got, want)
    print(f"{name}: {len(got)} turns, {off} speaker frames of 10 ms differ from the publisher's")
    assert off <= 50, got


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    audio = args.sample.read_bytes()
    with wave.open(io.BytesIO(audio)) as source:
        pcm = source.readframes(source.getnframes())
    if hashlib.sha256(pcm).hexdigest() != PCM_SHA256:
        parser.exit(1, "not the documented sample\n")

    try:  # vad would send the recording in parts, and each part would number its speakers again
        upload(args.url, audio, vad="true")
        raise AssertionError("vad was accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 400, error.code

    answer = json.loads(upload(args.url, audio))
    segments = [turn(s) for s in answer["segments"]]
    assert segments == sorted(segments, key=lambda s: (s[0], s[2])), "turns are not in order"
    check("upload", segments, UPLOADED)

    # The same turns as an RTTM file, one line of ten fields each.
    rttm = [line.split() for line in upload(args.url, audio, response_format="rttm").decode().splitlines()]
    assert all(len(f) == 10 and f[0] == "SPEAKER" and f[2] == "1" for f in rttm), rttm[:3]
    lines = [(float(f[3]), float(f[3]) + float(f[4]), int(f[7].removeprefix("speaker_"))) for f in rttm]
    assert len(lines) == len(segments) and differing(lines, segments) == 0, "rttm gives different turns"

    streamed = [json.loads(line[6:]) for line in upload(args.url, audio, stream="true").decode().splitlines()
                if line.startswith("data: ")]
    assert streamed[-1]["type"] == "transcript.text.done", streamed[-1]
    assert {e["type"] for e in streamed[:-1]} == {"transcript.text.segment"}, streamed
    assert sorted(turn(e) for e in streamed[:-1]) == sorted(segments), "stream=true gives different turns"

    probabilities = json.loads(upload(args.url, audio, {"frame_probabilities": True, "frame_ms": 80}))
    rows = probabilities["frame_probabilities"]
    assert len(rows) == 1251 and all(len(row) == 8 and all(0 <= p <= 1 for p in row) for row in rows)

    # One vector for each whole 80 ms of audio, from the pre-encoder, which looks at its own 80 ms only: the latency
    # setting does not change them.
    offline, in_steps = vectors(args.url, audio), vectors(args.url, audio, latency="low")
    assert any(offline) and max(abs(a - b) for a, b in zip(offline, in_steps)) < 0.01

    # filter_speech_first=false joins turns across short gaps before it drops short ones, so it keeps more speech.
    lengths = {"min_duration_on": 0.5, "min_duration_off": 0.5}
    first, after = (json.loads(upload(args.url, audio, {**lengths, "filter_speech_first": order}))["segments"]
                    for order in (True, False))
    assert differing([turn(s) for s in first], [turn(s) for s in after]) > 0
    assert sum(s["end"] - s["start"] for s in after) > sum(s["end"] - s["start"] for s in first)

    # Several files in one request, and one with response_format=json, carry each file's turns.
    for response_format in ({}, {"response_format": "json"}):
        both = two_files(args.url, audio, **response_format)
        assert [f["file"] for f in both] == ["a.wav", "b.wav"], both
        for found in both:
            check("two files in one request", [turn(s) for s in found["segments"]], UPLOADED)
    alone = json.loads(upload(args.url, audio, response_format="json"))["segments"]
    assert [turn(s) for s in alone] == segments, "response_format=json gives different turns"

    for attention in ("flash", "exact"):  # --set attention= and the API's control; the server's default is one of them
        chosen = json.loads(upload(args.url, audio, {"attention": attention}))
        check(f"upload, {attention} attention", [turn(s) for s in chosen["segments"]], UPLOADED)
    try:
        upload(args.url, audio, {"attention": "fast"})
        raise AssertionError("attention=fast was accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 400, error.code

    # One 80 ms frame a step, chosen by name or by the settings it stands for.
    lowest = json.loads(upload(args.url, audio, {"latency": "asr_la0"}))["segments"]
    by_hand = json.loads(upload(args.url, audio, {"latency": "low", "chunk_length": 1, "right_context": 0}))["segments"]
    assert lowest == by_hand and len(lowest) > len(segments), "asr_la0 is not one frame a step"
    try:
        upload(args.url, audio, {"cache_length": 8})
        raise AssertionError("cache_length=8 was accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 400, error.code

    live = list(events(args.url, audio, {"model": MODEL}))
    assert any(e["type"] == "transcript.text.segment.partial" for e in live), "no turn was shown while it was open"
    assert not any(e["type"] == "transcript.text.delta" for e in live)
    # Each step says how far the turns are known. The words of a speech model beside this one wait for that.
    known = [e["audio_end_ms"] for e in live if e["type"] == "transcript.text.progress"]
    assert known == sorted(known) and known[-1] >= 100000, known[-3:]
    check("live stream", [turn(e) for e in live if e["type"] == "transcript.text.segment"], LIVE)
    try:  # the pre-encoded vectors are for whole recordings
        list(events(args.url, audio, {"model": MODEL, "control": {"frame_embeddings": True}}))
        raise RuntimeError("a live session took frame_embeddings")
    except AssertionError as refused:
        assert "whole recording" in str(refused), refused

    # Requests that run together share forward passes (the "batch" option) and must not see each other.
    with ThreadPoolExecutor(8) as pool:
        # The two attentions never share a pass.
        uploads = [pool.submit(upload, args.url, audio, {"attention": ("flash", "exact")[i % 2]}) for i in range(5)]
        streams = [pool.submit(lambda: list(events(args.url, audio, {"model": MODEL}))) for _ in range(3)]
    for request in uploads:
        check("concurrent upload", [turn(s) for s in json.loads(request.result())["segments"]], UPLOADED)
    for request in streams:
        final = [turn(e) for e in request.result() if e["type"] == "transcript.text.segment"]
        check("concurrent live stream", final, LIVE)
    print("Nemotron diarization matches the publisher's speaker turns, uploaded and live")


if __name__ == "__main__":
    main()
