"""Check a Cohere Transcribe 2.0 pack through the installed CLI or running HTTP server."""

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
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
    """Returns the text deltas, the final transcript and the seconds to the first delta of a stream=true request."""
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


def check_word_formats(url, model, audio, **fields):
    fields = {**fields, "timestamp_granularities[]": "word"}
    verbose = post(url, model, audio, response_format="verbose_json", **fields)
    words = verbose["words"]
    assert len(words) > 1
    plain = post(url, model, audio, response_format="json", **fields)
    assert plain["text"] == verbose["text"] and plain["words"] == words
    deltas, final, _ = post_stream(url, model, audio, **fields)
    assert "".join(deltas).lstrip() == final["text"] == verbose["text"] and final["words"] == words
    for fmt, separator in (("srt", ","), ("vtt", ".")):
        with urllib.request.urlopen(request(url, model, audio, response_format=fmt, **fields), timeout=360) as reply:
            text = reply.read().decode()
        if fmt == "vtt":
            assert text.startswith("WEBVTT\n\n")
            text = text.removeprefix("WEBVTT\n\n")
        cues = text.rstrip("\n").split("\n\n")
        assert len(cues) == len(words)
        for i, (cue, word) in enumerate(zip(cues, words), start=1):
            lines = cue.splitlines()
            if fmt == "srt":
                assert lines.pop(0) == str(i)
            stamps, label = lines
            assert label == word["word"]
            for ts, key in zip(stamps.split(" --> "), ("start", "end"), strict=True):
                h, m, s = ts.replace(separator, ".").split(":")
                assert abs(3600 * int(h) + 60 * int(m) + float(s) - word[key]) < 0.0005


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
    parser.add_argument("--word-formats", action="store_true", help="check words in JSON, subtitles and SSE")
    args = parser.parse_args()
    if bool(args.cli) == bool(args.server) or (args.cli and not args.pack):
        parser.error("provide --server, or --cli together with --pack")
    if (args.stream or args.word_formats) and not args.server:
        parser.error("--stream and --word-formats need --server")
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
            deltas, final, first = post_stream(args.server, args.model, audio, control=control, **fields)
            got = final["text"]
            # The deltas arrive while the transcript is decoded and add up to it.
            if len(deltas) < 2 or "".join(deltas).lstrip() != got:
                raise AssertionError(f"{len(deltas)} deltas {deltas!r} do not add up to {got!r}")
        else:
            fields = {} if args.auto else {"language": language}
            got = post(args.server, args.model, audio, control=control, **fields)["text"]
        elapsed = time.perf_counter() - start
        if args.word_formats:
            check_word_formats(args.server, args.model, audio, control=control, **fields)
        print(json.dumps({"fixture": sample["sample_id"], "sha256": digest, "language": language,
                          "mode": args.mode, "auto": args.auto, "seconds": elapsed,
                          "exact": got == expected, "text": got,
                          **({"first_delta_seconds": first, "deltas": len(deltas)} if args.stream else {})},
                         ensure_ascii=False), flush=True)
        if got != expected:
            raise AssertionError(f"{sample['sample_id']}: expected {expected!r}, got {got!r}")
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
