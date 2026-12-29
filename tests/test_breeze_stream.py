"""Check that streamed BreezeTTS speech matches buffered speech of the same seed, to rounding.

A streamed chunk decodes only its new frames and carries the decoder's history, so for clips under 24 s (one buffered
decoder window) the two differ by rounding only: 20 dB or better. Decoding each chunk after 25 old frames gave under
10 dB. Needs a build that streams BreezeTTS and `multimodal serve` with breeze pulled: python3 tests/test_breeze_stream.py [--url http://127.0.0.1:8000]
"""

import argparse
import array
import io
import json
import math
import urllib.request
import wave

TEXT = ("Every morning the old lighthouse keeper climbed the narrow stairs to check the great lamp. "
        "He had done this for many years, and he knew every creak of the wooden steps.")


def speak(url, model, **fields):
    body = json.dumps({"model": model, "input": TEXT, "seed": 7, **fields}).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/speech", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--model", default="breeze")
args = parser.parse_args()

with wave.open(io.BytesIO(speak(args.url, args.model, response_format="wav"))) as clip:
    buffered = array.array("h", clip.readframes(clip.getnframes()))
streamed = array.array("h", speak(args.url, args.model, response_format="pcm", stream=True))
assert len(buffered) == len(streamed) > 24000, (len(buffered), len(streamed))
worst = math.inf
for start in range(0, len(buffered), 48000):  # 2 s windows
    pairs = list(zip(buffered[start:start + 48000], streamed[start:start + 48000]))
    signal, noise = sum(a * a for a, _ in pairs), sum((a - b) ** 2 for a, b in pairs)
    if noise:
        worst = min(worst, 10 * math.log10(max(signal, 1) / noise))
assert worst >= 20, f"streamed speech differs from buffered: {worst:.1f} dB in the worst 2 s"
print(f"PASS ({len(buffered) / 24000:.1f} s, worst 2 s window {worst:.1f} dB)")
