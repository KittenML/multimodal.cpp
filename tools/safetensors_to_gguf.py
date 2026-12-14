#!/usr/bin/env python3
"""Copy BF16/F32 safetensors tensors into one GGUF file, bit for bit (no dependencies).

  safetensors_to_gguf.py OUT.gguf SOURCE [--prefix P ...] [--tokenizer tokenizer.json]

SOURCE is a .safetensors file or a model.safetensors.index.json. --prefix keeps only tensors whose
names start with one of the prefixes. --tokenizer stores the file's text as tokenizer.huggingface.json.
"""
import argparse
import json
import struct
from pathlib import Path

ALIGN = 32
TYPES = {"F32": 0, "BF16": 30, "I64": 27}  # I64: bookkeeping tensors such as bn.num_batches_tracked


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tensors(source):
    shards = [source] if source.suffix == ".safetensors" else sorted(
        {source.parent / name for name in json.loads(source.read_text())["weight_map"].values()})
    for shard in shards:
        with shard.open("rb") as f:
            length = f.read(8)
            if len(length) != 8:
                raise SystemExit(f"{shard}: missing safetensors header length")
            size, = struct.unpack("<Q", length)
            if size > min(100 << 20, shard.stat().st_size - 8):
                raise SystemExit(f"{shard}: invalid safetensors header length")
            header = json.loads(f.read(size))
        for name, spec in header.items():
            if name != "__metadata__":
                yield name, spec, shard, 8 + size


def validate_kyutai_aux(source, chosen):
    expected = {"lm.initial_tokens": ("I64", [33], 33 * 8)}
    expected.update({f"mimi.codebook.{i}": ("F32", [2048, 256], 2048 * 256 * 4)
                     for i in range(32)})
    if len(chosen) != len(expected) or {t[0] for t in chosen} != expected.keys():
        raise SystemExit("Kyutai auxiliary source must contain all 33 expected tensors")
    end = 0
    for name, spec, _, base in sorted(chosen, key=lambda t: t[1]["data_offsets"]):
        dtype, shape, size = expected[name]
        if (spec["dtype"], spec["shape"], spec["data_offsets"]) != (dtype, shape, [end, end + size]):
            raise SystemExit(f"{name}: invalid Kyutai auxiliary tensor schema or extent")
        end += size
    if base + end != source.stat().st_size:
        raise SystemExit("Kyutai auxiliary source payload size mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--kyutai-aux", action="store_true", help="validate the Kyutai TTS 1.6B auxiliary component")
    args = parser.parse_args()
    if args.kyutai_aux and (args.source.suffix != ".safetensors" or args.out.suffix != ".gguf"
                            or args.prefix or args.tokenizer):
        parser.error("--kyutai-aux requires a single .safetensors input and .gguf output")
    chosen = [t for t in tensors(args.source) if not args.prefix or t[0].startswith(tuple(args.prefix))]
    if args.kyutai_aux:
        validate_kyutai_aux(args.source, chosen)
    for name, spec, *_ in chosen:
        if spec["dtype"] not in TYPES:
            raise SystemExit(f"{name}: unsupported dtype {spec['dtype']}")
    kv = [("general.alignment", 4, struct.pack("<I", ALIGN))]
    if args.tokenizer:
        kv.append(("tokenizer.huggingface.json", 8, string(args.tokenizer.read_text(encoding="utf-8"))))
    info, offset = b"", 0
    for name, spec, *_ in chosen:
        begin, end = spec["data_offsets"]
        ne = list(reversed(spec["shape"])) or [1]
        info += string(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        info += struct.pack("<IQ", TYPES[spec["dtype"]], offset)
        offset += end - begin
        offset += -offset % ALIGN
    head = b"GGUF" + struct.pack("<IQQ", 3, len(chosen), len(kv))
    head += b"".join(string(k) + struct.pack("<I", t) + v for k, t, v in kv) + info
    tmp = args.out.with_suffix(".part")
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
    tmp.rename(args.out)
    print(f"{args.out}: {len(chosen)} tensors, {offset} data bytes")


if __name__ == "__main__":
    main()
