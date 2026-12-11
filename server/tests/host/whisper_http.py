#!/usr/bin/env python3
"""Check Whisper HTTP controls against the upstream JFK WAV and a configured Silero VAD model.

Pass an already running server, its Whisper model ID and the upstream samples/jfk.wav.
The model must have options.vad_model set. Use --no-vad-model to check an additional model
registered without options.vad_model.
"""

import argparse
import json
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid
import wave
from io import BytesIO
from pathlib import Path


REFERENCE = ("And so my fellow Americans ask not what your country can do for you "
             "ask what you can do for your country")


def word_error_rate(text):
    ref = REFERENCE.lower().split()
    hyp = re.findall(r"[a-z]+", text.lower())
    row = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, actual in enumerate(hyp, 1):
            current = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (expected != actual))
            previous = current
    return row[-1] / len(ref)


def request(url, wav, **fields):
    boundary = uuid.uuid4().hex
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    )
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="jfk.wav"\r\n'
             f'Content-Type: audio/wav\r\n\r\n').encode() + wav + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        return urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as error:
        return error


def multi_window(wav):
    with wave.open(BytesIO(wav)) as src:
        frames = src.readframes(src.getnframes())
        out = BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(frames * 4)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--no-vad-model")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/v1/audio/transcriptions"
    wav = args.wav.read_bytes()
    fields = {"model": args.model, "language": "en"}
    failed = False

    cases = [
        ("greedy", {"beam_size": 1, "vad": "false"}),
        ("beam 5", {"beam_size": 5, "vad": "false"}),
        ("greedy + VAD", {"beam_size": 1, "vad": "true"}),
    ]
    times = {label: [] for label, _ in cases}
    with request(url, wav, **fields, **cases[0][1]) as response:
        response.read()  # unmeasured warm-up
    for round_no in range(len(cases)):
        for label, knobs in cases[round_no:] + cases[:round_no]:
            start = time.perf_counter()
            try:
                with request(url, wav, **fields, **knobs) as response:
                    body = response.read()
                    status = response.code
            except OSError as error:
                failed = True
                print(f"{label:<14} round {round_no + 1}  NOT RUN  {error}", flush=True)
                continue
            elapsed = time.perf_counter() - start
            times[label].append(elapsed)
            try:
                result = json.loads(body)
            except ValueError:
                result = {"error": body[:200].decode(errors="replace")}
            wer = word_error_rate(result.get("text", ""))
            ok = status == 200 and wer <= 0.25
            failed |= not ok
            print(f"{label:<14} round {round_no + 1}  {elapsed:7.3f} s  HTTP {status}  "
                  f"WER {wer:6.1%}  {'PASS' if ok else 'FAIL'}  {result.get('text', result)}", flush=True)
    for label, laps in times.items():
        if laps:
            print(f"{label:<14} median   {statistics.median(laps):7.3f} s", flush=True)

    rejected = [(args.model, "beam_size", "9"), (args.model, "beam_size", "1.5"),
                (args.model, "vad", "maybe")]
    if args.no_vad_model:
        rejected.append((args.no_vad_model, "vad", "true"))
    for model, key, value in rejected:
        with request(url, wav, model=model, language="en", **{key: value}) as response:
            result = json.load(response)
            status = response.code
        ok = status == 400 and result.get("error", {}).get("param") == key
        failed |= not ok
        print(f"{model} {key}={value}  HTTP {status}  {'PASS' if ok else 'FAIL'}  {result}", flush=True)

    long_wav = multi_window(wav)
    first = 0
    deltas = []
    final = ""
    start = time.perf_counter()
    with request(url, long_wav, **fields, beam_size=1, vad="false", stream="true") as response:
        status = response.code
        content_type = response.headers.get_content_type()
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "transcript.text.delta" and event["delta"].strip():
                if not deltas:
                    first = time.perf_counter() - start
                deltas.append(event["delta"])
            elif event["type"] == "transcript.text.done":
                final = event["text"]
    elapsed = time.perf_counter() - start
    # The clip spans multiple inference windows. A measurable gap rules out a post-decode event burst.
    ok = (status == 200 and content_type == "text/event-stream" and len(deltas) >= 2 and
          final.split() == "".join(deltas).split() and elapsed - first >= 0.05)
    failed |= not ok
    print(f"SSE            {len(deltas)} deltas  first {first:.3f} s  done {elapsed:.3f} s  "
          f"HTTP {status}  {'PASS' if ok else 'FAIL'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
