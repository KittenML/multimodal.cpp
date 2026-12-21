#!/usr/bin/env python3
"""Split a Mithi CPU pack into one GGUF of weights and a zip of everything else.

The GGUF holds mithi_small.msw as "small/<name>" and the decoder's W1X1 tensors as "decoder/<name>", tensor bytes
unchanged. The zip keeps the text front end, architecture and manifest.

  python3 tools/mithi_pack_to_gguf.py PACK(.zip|dir) OUT_DIR
"""

import argparse
import json
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ALIGN = 64
# ggml types: F32, BF16
F32, BF16 = 0, 30
WEIGHTS = ("mithi_small.msw", "mithi_decoder_fp32.bin")


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def w1x1(blob):
    magic, _, count = struct.unpack_from("<4sII", blob)
    if magic != b"W1X1":
        raise SystemExit("mithi_decoder_fp32.bin is not a W1X1 file")
    for i in range(count):
        name, offset, nbytes, _ = struct.unpack_from("<64sQII", blob, 12 + 80 * i)
        _, _, ndim = struct.unpack_from("<BBH", blob, offset)
        shape = struct.unpack_from(f"<{ndim}i", blob, offset + 4)
        yield name.split(b"\0")[0].decode(), shape, F32, blob[offset + 4 + 4 * ndim:offset + nbytes]


def msw1(blob):
    magic, count = struct.unpack_from("<4sI", blob)
    if magic != b"MSW1":
        raise SystemExit("mithi_small.msw is not an MSW1 file")
    at = 8
    for _ in range(count):
        length, = struct.unpack_from("<H", blob, at)
        name = blob[at + 2:at + 2 + length].decode()
        dtype, ndim = struct.unpack_from("<BB", blob, at + 2 + length)
        at += 4 + length
        shape = struct.unpack_from(f"<{ndim}i", blob, at)
        at += 4 * ndim
        size = 2 if dtype == 1 else 4
        for d in shape:
            size *= d
        yield name, shape, BF16 if dtype == 1 else F32, blob[at:at + size]
        at += size


def write_gguf(out, tensors):
    head = [b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2),
            string("general.alignment") + struct.pack("<II", 4, ALIGN),
            string("general.architecture") + struct.pack("<I", 8) + string("mithi")]
    data = []
    offset = 0
    for name, shape, kind, raw in tensors:
        count = 1
        for d in shape:
            count *= d
        if not 1 <= len(shape) <= 4 or len(raw) != count * (2 if kind == BF16 else 4):
            raise SystemExit(f"{name}: unsupported tensor ({len(raw)} bytes, shape {list(shape)})")
        head.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
        data += [raw, bytes(-len(raw) % ALIGN)]
        offset += len(raw) + len(data[-1])
    head = b"".join(head)
    with out.open("wb") as stream:
        stream.write(head + bytes(-len(head) % ALIGN))
        stream.writelines(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pack", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.pack.is_dir():
        files = {p.relative_to(a.pack).as_posix(): p.read_bytes() for p in a.pack.rglob("*") if p.is_file()}
    else:
        with ZipFile(a.pack) as source:
            files = {i.filename: source.read(i) for i in source.infolist() if not i.is_dir()}
    tensors = [("small/" + n, *rest) for n, *rest in msw1(files[WEIGHTS[0]])]
    tensors += [("decoder/" + n, *rest) for n, *rest in w1x1(files[WEIGHTS[1]])]
    a.out.mkdir(parents=True, exist_ok=True)
    gguf = a.out / "mithi-v1-flash-cpu.gguf"
    write_gguf(gguf, tensors)
    if "release-files.json" in files:
        listing = json.loads(files["release-files.json"])
        for name in WEIGHTS:
            listing.pop(name, None)
        files["release-files.json"] = (json.dumps(listing, indent=2) + "\n").encode()
    data = a.out / "mithi-v1-flash-cpu-data.zip"
    with ZipFile(data, "w") as target:  # fixed order and timestamps: the same pack gives the same bytes
        for name in sorted(set(files) - set(WEIGHTS)):
            target.writestr(ZipInfo(name), files[name], compress_type=ZIP_DEFLATED)
    for out in (gguf, data):
        print(f"{out.name}: {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
