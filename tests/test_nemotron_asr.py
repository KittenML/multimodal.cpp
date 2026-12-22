"""Check a running server's Nemotron 3.5 ASR answers against the publisher's FP32 transcript.

  python3 tests/test_nemotron_asr.py speech.wav [--url http://127.0.0.1:8000]

speech.wav is the sample from docs/models/nemotron-asr.md. The server batches concurrent requests, so the check also
sends requests with different lookaheads at once and compares each with the same request sent alone.
"""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
# nvidia/nemotron-3.5-asr-streaming-0.6b @ ea30d66d in FP32 (transformers), language auto, lookahead 3.
TEXT = ("And so my fellow Americans ask not what your country can do for you.  "
        "Ask what you can do for your country.")
WORD_STARTS = [0.96, 1.12, 1.6, 1.76, 2.08, 4.0, 4.56, 5.76, 6.08, 6.32, 6.72, 6.88, 7.2, 7.36, 8.72, 8.96, 9.2, 9.36,
               9.6, 9.84, 10.0, 10.24]


def transcribe(url, audio, lookahead=3):
    boundary = "mm-nemotron-golden-fixture"
    body = bytearray()
    fields = {"model": "nemotron-3.5-asr-streaming", "response_format": "verbose_json",
              "timestamp_granularities[]": "word", "control": json.dumps({"num_lookahead_tokens": lookahead})}
    for name, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        return json.load(response)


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
    alone = {n: transcribe(args.url, audio, n)["text"] for n in (0, 3, 13)}
    with ThreadPoolExecutor(12) as pool:
        together = list(pool.map(lambda n: (n, transcribe(args.url, audio, n)["text"]), [0, 3, 13] * 4))
    assert all(text == alone[n] for n, text in together), together
    print("Nemotron matches the publisher's transcript and word times, alone and batched")


if __name__ == "__main__":
    main()
