#!/usr/bin/env python3
"""Rewrap the .kt2n files of a prepared Kitten TTS 2 GPU bundle as GGUF.

The metadata JSON becomes the KV kt2n.meta, every segment it lists becomes a GGUF tensor, and the data area is
copied byte for byte, so weights, segment offsets and segment hashes do not change. config.json is rewritten with
the new names, sizes and hashes. Reader: models/kitten_tts/kt2n/src/core/container.h.

  python3 tools/kt2n_to_gguf.py BUNDLE_DIR OUT_DIR
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

ALIGN = 4096
# .kt2n dtype -> ggml type. Types ggml lacks use the signed type of the same width; the JSON keeps the real one.
GGML = {"f32": 0, "f16": 1, "i8": 24, "u8": 24, "bool": 24, "i16": 25, "u16": 25, "i32": 26, "u32": 26,
        "i64": 27, "u64": 27, "f64": 28, "bf16": 30}
WIDTH = {0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2}


def string(s):
    b = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<Q", len(b)) + b


def segments(meta):
    for t in meta["tensors"]:
        for key in ("codes", "scales", "zero_signs", "data"):
            if key in t:
                yield (t["name"] if key == "data" else f"{t['name']}.{key}"), t[key]


def convert(src, dst):
    blob = src.read_bytes()
    magic, version, flags, meta_off, meta_len, data_off, data_len, file_len = struct.unpack_from("<8sIIQQQQQ", blob)
    if magic[:4] != b"KT2N" or version != 1 or flags or file_len != len(blob) or data_off + data_len != file_len:
        raise SystemExit(f"{src}: not a .kt2n file")
    raw_meta = blob[meta_off:meta_off + meta_len]
    data = memoryview(blob)[data_off:]
    # offset order, empty segments first at a shared offset: what ggml's reader expects
    segs = sorted(segments(json.loads(raw_meta)), key=lambda s: (s[1]["off"], s[1]["len"]))

    kv = [string("general.architecture") + struct.pack("<I", 8) + string("kt2n"),
          string("general.alignment") + struct.pack("<II", 4, ALIGN),
          string("kt2n.format") + struct.pack("<I", 8) + string(magic),
          string("kt2n.meta") + struct.pack("<I", 8) + string(raw_meta)]
    head = [b"GGUF" + struct.pack("<IQQ", 3, len(segs), len(kv))] + kv
    end = 0
    for name, seg in segs:
        kind = GGML[seg["dtype"].lower()]
        shape = seg["shape"] or [1]
        count = 1
        for d in shape:
            count *= d
        if seg["off"] != end or seg["len"] != count * WIDTH[kind] or len(shape) > 4:
            raise SystemExit(f"{src}: {name}: segment is not packed as expected (offset {seg['off']}, next {end})")
        if hashlib.sha256(data[seg["off"]:seg["off"] + seg["len"]]).hexdigest() != seg["sha256"]:
            raise SystemExit(f"{src}: {name}: sha256 mismatch")
        end = seg["off"] + (seg["len"] + ALIGN - 1) // ALIGN * ALIGN
        head.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, seg["off"]))
    if end != data_len:
        raise SystemExit(f"{src}: data area is {data_len} bytes, tensors end at {end}")
    head = b"".join(head)
    with dst.open("wb") as f:
        f.write(head + bytes(-len(head) % ALIGN))
        f.write(data)
    print(f"{dst.name}: {len(segs)} tensors, {dst.stat().st_size} bytes")


def rewrite(node, src, out):
    if isinstance(node, dict):
        if str(node.get("file", "")).endswith(".kt2n"):
            name = node["file"][:-len(".kt2n")] + ".gguf"
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            convert(src / node["file"], out / name)
            node.update(file=name, size=(out / name).stat().st_size, sha256=hashlib.sha256((out / name).read_bytes()).hexdigest())
        for v in node.values():
            rewrite(v, src, out)
    elif isinstance(node, list):
        for v in node:
            rewrite(v, src, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.out.resolve() == a.bundle.resolve():
        raise SystemExit("OUT_DIR must differ from BUNDLE_DIR")
    config = json.loads((a.bundle / "config.json").read_text())
    rewrite(config, a.bundle, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
