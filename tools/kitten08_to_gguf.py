#!/usr/bin/env python3
"""Put a Kitten TTS 0.8 model into one GGUF for the native Lite engine.

Inputs are the engine's architecture JSON (kitten-inference tts08/model_defs), its W1X1 weights file and the model's
voice pack (.tar or directory with kitten.json, vocab.json, voices/N.f32). Tensor bytes and names are unchanged.

  python3 tools/kitten08_to_gguf.py ARCH.json WEIGHTS.bin PACK(.tar|dir) OUT.gguf \
      --model kitten-tts-{mini,micro,nano}-0.8 --precision fp32|int8
"""

import argparse
import json
import struct
import tarfile
from pathlib import Path

ALIGN = 32
# bytes per value -> ggml type (I8, F16, F32)
GGML = {1: 24, 2: 1, 4: 0}


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def w1x1(path):
    blob = path.read_bytes()
    magic, _, count = struct.unpack_from("<4sII", blob)
    if magic != b"W1X1":
        raise SystemExit(f"{path}: not a W1X1 file")
    for i in range(count):
        name, offset, nbytes, _ = struct.unpack_from("<64sQII", blob, 12 + 80 * i)
        _, _, ndim = struct.unpack_from("<BBH", blob, offset)
        shape = struct.unpack_from(f"<{ndim}i", blob, offset + 4)
        yield name.split(b"\0")[0].decode(), list(shape), blob[offset + 4 + 4 * ndim:offset + nbytes]


def pack_files(path):
    if path.is_dir():
        return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    with tarfile.open(path) as tar:
        return {m.name.removeprefix("./"): tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def write(out, kv, tensors):
    """tensors: (name, logical shape, data bytes)."""
    head = [b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1),
            string("general.alignment") + struct.pack("<II", 4, ALIGN)]
    head += [string(key) + struct.pack("<I", 8) + string(value) for key, value in kv.items()]
    data = bytearray()
    for name, shape, raw in tensors:
        shape = shape or [1]
        count = 1
        for d in shape:
            count *= d
        width = len(raw) // count
        if len(raw) != count * width or width not in GGML or len(shape) > 4:
            raise SystemExit(f"{name}: unsupported tensor ({len(raw)} bytes, shape {shape})")
        head.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), GGML[width], len(data)))
        data += raw + bytes(-len(raw) % ALIGN)
    head = b"".join(head)
    out.write_bytes(head + bytes(-len(head) % ALIGN) + data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("arch", "weights", "pack", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--model", required=True, choices=[f"kitten-tts-{n}-0.8" for n in ("mini", "micro", "nano")])
    ap.add_argument("--precision", required=True, choices=("fp32", "int8"))
    a = ap.parse_args()
    files = pack_files(a.pack)
    config = json.loads(files["kitten.json"])
    config.update(runtime="kitten_native", model=a.model, precision=a.precision)
    tensors = list(w1x1(a.weights))
    for i in range(len(config["voices"])):
        raw = files[f"voices/{i}.f32"]
        if len(raw) % 1024:
            raise SystemExit(f"voices/{i}.f32 is not rows of 256 float32 values")
        tensors.append((f"voices.{i}", [len(raw) // 1024, 256], raw))
    write(a.out, {"general.architecture": "kitten-tts", "general.name": a.model,
                  "kitten.arch": json.dumps(json.loads(a.arch.read_text()), separators=(",", ":")),
                  "kitten.json": json.dumps(config, ensure_ascii=False),
                  "kitten.vocab": files["vocab.json"].decode()}, tensors)
    print(f"{a.out.name}: {len(tensors)} tensors, {a.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
