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


def post(url, model, audio, **fields):
    boundary = "mm-cohere-golden-fixture"
    body = bytearray()
    for name, value in {"model": model, **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body, {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with urllib.request.urlopen(request, timeout=360) as response:
        return json.load(response)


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
    args = parser.parse_args()
    if bool(args.cli) == bool(args.server) or (args.cli and not args.pack):
        parser.error("provide --server, or --cli together with --pack")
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
        else:
            fields = {} if args.auto else {"language": language}
            got = post(args.server, args.model, audio, control=control, **fields)["text"]
        elapsed = time.perf_counter() - start
        print(json.dumps({"fixture": sample["sample_id"], "sha256": digest, "language": language,
                          "mode": args.mode, "auto": args.auto, "seconds": elapsed,
                          "exact": got == expected, "text": got}, ensure_ascii=False), flush=True)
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
