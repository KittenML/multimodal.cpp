#!/usr/bin/env python3
"""Copy BF16/F16/F32 safetensors tensors into one GGUF file, bit for bit (no dependencies).

  safetensors_to_gguf.py OUT.gguf SOURCE [--prefix P ...] [--tokenizer tokenizer.json]

SOURCE is a .safetensors file or a model.safetensors.index.json. --prefix keeps only tensors whose
names start with one of the prefixes. --tokenizer stores the file's text as tokenizer.huggingface.json.
"""
import argparse
import json
import math
import struct
from pathlib import Path

ALIGN = 32
# I64: bookkeeping tensors such as bn.num_batches_tracked. NVFP4 is no safetensors type: it marks tensors already in
# ggml's block layout (64 values in 36 bytes), which the FLUX.2 converter writes.
TYPES = {"F32": 0, "F16": 1, "BF16": 30, "I64": 27, "F8_E4M3": 43, "NVFP4": 40}
# Bytes per element; Q8_0 is 34 per 32, Q4_0 18 per 32 and Q4_K 144 per 256.
SIZES = {"F32": 4, "F64": 8, "BF16": 2, "I32": 4, "I64": 8, "F16": 2, "Q8_0": 34 / 32, "Q4_0": 18 / 32, "Q4_K": 144 / 256,
         "F8_E4M3": 1, "NVFP4": 36 / 64}


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tensors(source):
    shards = [source] if source.suffix == ".safetensors" else sorted(
        {source.parent / name for name in json.loads(source.read_text())["weight_map"].values()})
    for shard in shards:
        with shard.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        for name, spec in header.items():
            if name != "__metadata__":
                yield name, spec, shard, 8 + size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    chosen = [t for t in tensors(args.source) if not args.prefix or t[0].startswith(tuple(args.prefix))]
    validate_dtypes(chosen)
    kv = [("general.alignment", 4, struct.pack("<I", ALIGN))]
    if args.tokenizer:
        kv.append(("tokenizer.huggingface.json", 8, string(args.tokenizer.read_text(encoding="utf-8"))))
    write_gguf(args.out, chosen, kv)


def validate_dtypes(chosen, types=TYPES):
    for name, spec, *_ in chosen:
        if spec["dtype"] not in types:
            raise SystemExit(f"{name}: unsupported dtype {spec['dtype']}")
        begin, end = spec["data_offsets"]
        if end - begin != math.prod(spec["shape"]) * SIZES[spec["dtype"]]:
            raise SystemExit(f"{name}: {end - begin} bytes do not match {spec['dtype']} shape {spec['shape']}")


def write_gguf(output, chosen, kv, types=TYPES):
    validate_dtypes(chosen, types)
    info, offset = b"", 0
    for name, spec, *_ in chosen:
        begin, end = spec["data_offsets"]
        ne = list(reversed(spec["shape"])) or [1]
        info += string(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        info += struct.pack("<IQ", types[spec["dtype"]], offset)
        offset += end - begin
        offset += -offset % ALIGN
    head = b"GGUF" + struct.pack("<IQQ", 3, len(chosen), len(kv))
    head += b"".join(string(k) + struct.pack("<I", t) + v for k, t, v in kv) + info
    tmp = output.with_suffix(".part")
    with tmp.open("wb") as out:
        out.write(head + b"\0" * (-len(head) % ALIGN))
        for name, spec, shard, base in chosen:
            begin, end = spec["data_offsets"]
            with shard.open("rb") as f:
                f.seek(base + begin)
                remaining = end - begin
                while remaining:
                    block = f.read(min(remaining, 64 << 20))
                    if not block:
                        raise SystemExit(f"{name}: truncated shard {shard}")
                    out.write(block)
                    remaining -= len(block)
            out.write(b"\0" * (-(end - begin) % ALIGN))
    tmp.replace(output)
    print(f"{output}: {len(chosen)} tensors, {offset} data bytes")


if __name__ == "__main__":
    main()
