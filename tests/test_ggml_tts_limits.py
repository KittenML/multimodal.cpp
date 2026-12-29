"""Check that a running server refuses a BreezeTTS max_tokens outside its range, and still speaks after.

Needs `multimodal serve` with breeze pulled: python3 tests/test_ggml_tts_limits.py [--url http://127.0.0.1:8000]
"""

import argparse
import json
import urllib.error
import urllib.request

LIMIT = 16384


def speak(url, model, **fields):
    body = json.dumps({"model": model, "input": "Hello there.", "response_format": "wav", **fields}).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/speech", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, None
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)["error"].get("param")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--model", default="breeze")
args = parser.parse_args()

# Refused values first.
for fields in ({"control": {"max_tokens": LIMIT + 1}}, {"control": {"max_tokens": "100000"}},
               {"control": {"max_tokens": 0}}, {"control": {"max_tokens": 2.5}},
               {"max_tokens": LIMIT + 1}, {"max_new_tokens": 100000}, {"max_tokens": -1}):
    got = speak(args.url, args.model, **fields)
    assert got == (400, "max_tokens"), f"{fields}: expected 400 on max_tokens, got {got}"
for fields in ({"control": {"max_tokens": LIMIT}}, {"max_tokens": LIMIT}, {}):
    got = speak(args.url, args.model, **fields)
    assert got == (200, None), f"{fields}: expected speech, got {got}"
print("PASS")
