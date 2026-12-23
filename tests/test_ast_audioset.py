"""Check that a running server gives the publisher's top five AST AudioSet classes for one recording, logits within 0.05.

  python3 tests/test_ast_audioset.py speech.wav [--url http://127.0.0.1:8000]

speech.wav is the sample from docs/models/ast.md.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

SAMPLE_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
# (class index, logit) of the top five from MIT/ast-finetuned-audioset-10-10-0.4593 @ f826b80d in FP32.
EXPECTED = [(0, 2.6770), (1, 1.8135), (5, 1.6950), (7, -2.2253), (4, -3.0590)]


def classify(url, audio, attention=None):
    boundary = "mm-ast-golden-fixture"
    body = bytearray()
    fields = {"model": "ast-audioset", "response_format": "verbose_json"}
    if attention:
        fields["control"] = json.dumps({"attention": attention})
    for name, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/transcriptions", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=360) as response:
        return json.load(response)["segments"][0]["labels"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    audio = args.sample.read_bytes()
    if hashlib.sha256(audio).hexdigest() != SAMPLE_SHA256:
        parser.exit(1, "not the documented sample\n")
    for attention in (None, "flash", "exact"):
        got = classify(args.url, audio, attention)
        assert [row["index"] for row in got] == [index for index, _ in EXPECTED], (attention, got)
        worst = max(abs(row["logit"] - logit) for row, (_, logit) in zip(got, EXPECTED))
        assert worst < 0.05, f"{attention}: largest logit difference {worst}"
        print(f"AST AudioSet matches the publisher's top five, attention {attention or 'default'} "
              f"(largest logit difference {worst:.4f})")

if __name__ == "__main__":
    main()
