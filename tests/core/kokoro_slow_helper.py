"""A stand-in for kokoro-g2p that needs 50 ms for each 100 characters, and never answers the text "hang"."""

import json
import struct
import sys
import time


def send(answer):
    body = json.dumps(answer).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(body)) + body)
    sys.stdout.buffer.flush()


send({"id": 0, "ready": True})
while header := sys.stdin.buffer.read(4):
    request = json.loads(sys.stdin.buffer.read(struct.unpack("<I", header)[0]))
    time.sleep(3600 if request["text"] == "hang" else len(request["text"]) * 0.0005)
    send({"id": request["id"], "chunks": [str(len(request["text"]))], "error": None})
