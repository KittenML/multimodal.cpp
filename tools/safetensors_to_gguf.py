#!/usr/bin/env python3
"""Copy BF16/F32 safetensors tensors into one GGUF file, bit for bit (no dependencies).

  safetensors_to_gguf.py OUT.gguf SOURCE [--prefix P ...] [--tokenizer tokenizer.json] [--tensor-name-map names.json]

SOURCE is a .safetensors file or a model.safetensors.index.json. --prefix keeps only tensors whose
names start with one of the prefixes. --tokenizer stores the file's text as tokenizer.huggingface.json.
--tensor-name-map renames selected tensors without changing their shapes or payloads.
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
                raise SystemExit(f"{shard}: truncated Safetensors header")
            size, = struct.unpack("<Q", length)
            header = json.loads(f.read(size), object_pairs_hook=unique_json_object)
        for name, spec in header.items():
            if name != "__metadata__":
                yield name, spec, shard, 8 + size


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def gguf_tensor_names(chosen, mapping_path):
    source_names = [name for name, *_ in chosen]
    if len(set(source_names)) != len(source_names):
        raise ValueError("selected source tensor names must be unique")
    if mapping_path is None:
        return source_names
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"),
                         object_pairs_hook=unique_json_object)
    if not isinstance(mapping, dict) or any(not isinstance(value, str) for value in mapping.values()):
        raise ValueError("tensor name map must be a JSON object of source names to GGUF names")
    unknown = mapping.keys() - set(source_names)
    if unknown:
        raise ValueError(f"tensor name map refers to unselected tensor: {min(unknown)}")
    output_names = [mapping.get(name, name) for name in source_names]
    for name in output_names:
        if not name or "\0" in name or len(name.encode("utf-8")) >= 64:
            raise ValueError(f"GGUF tensor name must contain 1 to 63 UTF-8 bytes and no NUL: {name!r}")
    if len(set(output_names)) != len(output_names):
        raise ValueError("GGUF tensor names must be unique")
    return output_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tensor-name-map", type=Path,
                        help="JSON object mapping selected source tensors to GGUF names")
    args = parser.parse_args()
    try:
        chosen = [t for t in tensors(args.source) if not args.prefix or t[0].startswith(tuple(args.prefix))]
        output_names = gguf_tensor_names(chosen, args.tensor_name_map)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        shards = {shard for _, _, shard, _ in chosen}
        shard_sizes = {shard: shard.stat().st_size for shard in shards}
        for name, spec, shard, data_start in chosen:
            if spec["dtype"] not in TYPES:
                raise SystemExit(f"{name}: unsupported dtype {spec['dtype']}")
            begin, end = spec["data_offsets"]
            if not isinstance(begin, int) or not isinstance(end, int) or not 0 <= begin <= end:
                raise ValueError(f"{name}: invalid tensor offsets")
            if data_start + end > shard_sizes[shard]:
                raise SystemExit(f"{name}: truncated shard {shard}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    kv = [("general.alignment", 4, struct.pack("<I", ALIGN))]
    if args.tokenizer:
        kv.append(("tokenizer.huggingface.json", 8, string(args.tokenizer.read_text(encoding="utf-8"))))
    info, offset = b"", 0
    for name, source_tensor in zip(output_names, chosen):
        _, spec, _, _ = source_tensor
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
