"""Check a Cohere Transcribe 2.0 pack through the installed CLI or running HTTP server."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


def request(url, model, audio, **fields):
    boundary = "mm-cohere-golden-fixture"
    body = bytearray()
    for name, value in {"model": model, **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    return urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body, {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })


def post(url, model, audio, **fields):
    with urllib.request.urlopen(request(url, model, audio, **fields), timeout=360) as response:
        return json.load(response)


def post_stream(url, model, audio, **fields):
    """Returns the text deltas, the final event and the seconds to the first delta of a stream=true request."""
    start = time.perf_counter()
    deltas, first = [], None
    with urllib.request.urlopen(request(url, model, audio, stream="true", **fields), timeout=360) as response:
        if not response.headers.get("Content-Type", "").startswith("text/event-stream"):
            raise AssertionError(f"stream=true returned {response.headers.get('Content-Type')!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if event["type"] == "transcript.text.delta":
                first = first if first is not None else time.perf_counter() - start
                deltas.append(event["delta"])
            elif event["type"] == "transcript.text.done":
                return deltas, event, first
            else:
                raise AssertionError(f"unexpected stream event {event!r}")
    raise AssertionError("stream ended without transcript.text.done")


def check_stream_words(url, model, audio, **fields):
    """stream=true with word timestamps streams the text and ends with the words of the request without it."""
    fields["timestamp_granularities[]"] = "word"
    plain = post(url, model, audio, response_format="verbose_json", **fields)
    deltas, done, _ = post_stream(url, model, audio, **fields)
    if not done.get("words") or "".join(deltas).lstrip() != done["text"]:
        raise AssertionError(f"deltas {deltas!r} do not add up to {done['text']!r}, or no words: {done!r}")
    # A long recording is batched differently when streamed, which can move a punctuation mark.
    bare = lambda result: [(re.sub(r"\W", "", w["word"]), w["start"], w["end"]) for w in result["words"]]
    if bare(done) != bare(plain) or len(done["segments"]) != len(plain["segments"]):
        raise AssertionError(f"streaming changed the words: {plain['words']!r}, {done['words']!r}")


def check_long_words(url, model, audio, **fields):
    """Word times of a recording that takes more than one group of chunks run along the whole recording."""
    with wave.open(io.BytesIO(audio)) as clip:
        layout, frames = clip.getparams(), clip.readframes(clip.getnframes())
    seconds = layout.nframes / layout.framerate
    repeats = int(300 / seconds) + 1  # a group is at most 8 chunks of 35 seconds
    joined = io.BytesIO()
    with wave.open(joined, "wb") as out:
        out.setparams(layout)
        out.writeframes(frames * repeats)
    plain = post(url, model, joined.getvalue(), **fields)
    timed = post(url, model, joined.getvalue(), response_format="verbose_json",
                 **{"timestamp_granularities[]": "word"}, **fields)
    if timed["text"] != plain["text"]:
        raise AssertionError(f"word timestamps changed the transcript: {plain['text']!r}, {timed['text']!r}")
    starts = [word["start"] for word in timed["words"]]
    if starts != sorted(starts) or not seconds * (repeats - 1) < starts[-1] < seconds * repeats:
        raise AssertionError(f"word times do not run along {seconds * repeats:.2f} seconds: {starts!r}")
    check_stream_words(url, model, joined.getvalue(), **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--model", choices=["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"],
                        default="cohere-transcribe-2.0")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--lanes", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--server")
    parser.add_argument("--device-kind", choices=["cpu", "cuda", "hip", "metal", "vulkan"], default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lane")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--language", choices=["en", "es"], action="append")
    parser.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    parser.add_argument("--auto", action="store_true", help="omit request language")
    parser.add_argument("--stream", action="store_true", help="request stream=true and check the text deltas")
    parser.add_argument("--long-words", action="store_true", help="also check the word timestamps of a long recording")
    args = parser.parse_args()
    if bool(args.cli) == bool(args.server) or (args.cli and not args.pack):
        parser.error("provide --server, or --cli together with --pack")
    if (args.stream or args.long_words) and not args.server:
        parser.error("--stream and --long-words need --server")
    samples = json.loads((args.fixtures / "transcripts.json").read_text(encoding="utf-8"))["samples"]
    for language, filename in {"en": "english.wav", "es": "spanish.wav"}.items():
        if args.language and language not in args.language:
            continue
        fixture = args.fixtures / filename
        audio = fixture.read_bytes()
        digest = hashlib.sha256(audio).hexdigest()
        sample = next(row for row in samples if row["audio_sha256"] == digest and row["language"] == language)
        expected = sample["outputs"][args.mode]["transcript"]
        control = json.dumps({"transcript_mode": args.mode})
        start = time.perf_counter()
        if args.cli:
            command = [args.cli, "--model", args.model, "--device-kind", args.device_kind, "--device", str(args.device),
                       "--pack", args.pack, "--audio", fixture, "--control", control,
                       "--options", json.dumps({"threads": args.threads})]
            if args.lanes:
                command += ["--lanes", args.lanes]
            if args.lane:
                command += ["--lane", args.lane]
            if not args.auto:
                command += ["--language", language]
            result = subprocess.run(command, capture_output=True, text=True, timeout=420, check=True)
            match = re.fullmatch(r"\[0-\d+ ms\] (.*)\n", result.stdout)
            if not match:
                raise AssertionError(f"Invalid native CLI transcript: {result.stdout!r}")
            got = match[1]
        elif args.stream:
            fields = {} if args.auto else {"language": language}
            deltas, done, first = post_stream(args.server, args.model, audio, control=control, **fields)
            got = done["text"]
            # The deltas arrive while the transcript is decoded and add up to it.
            if len(deltas) < 2 or "".join(deltas).lstrip() != got:
                raise AssertionError(f"{len(deltas)} deltas {deltas!r} do not add up to {got!r}")
        else:
            fields = {} if args.auto else {"language": language}
            got = post(args.server, args.model, audio, control=control, **fields)["text"]
        elapsed = time.perf_counter() - start
        print(json.dumps({"fixture": sample["sample_id"], "sha256": digest, "language": language,
                          "mode": args.mode, "auto": args.auto, "seconds": elapsed,
                          "exact": got == expected, "text": got,
                          **({"first_delta_seconds": first, "deltas": len(deltas)} if args.stream else {})},
                         ensure_ascii=False), flush=True)
        if got != expected:
            raise AssertionError(f"{sample['sample_id']}: expected {expected!r}, got {got!r}")
        if args.server:
            check_stream_words(args.server, args.model, audio, control=control, **fields)
        if args.long_words:
            check_long_words(args.server, args.model, audio, control=control, **fields)
    if args.server:
        fixture = args.fixtures / "english.wav"
        try:
            post(args.server, args.model, fixture.read_bytes(), language="invalid")
        except urllib.error.HTTPError as error:
            if error.code != 400 or "invalid_language" not in error.read().decode():
                raise
        else:
            raise AssertionError("invalid language was accepted")


if __name__ == "__main__":
    main()
