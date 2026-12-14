#!/usr/bin/env python3
"""Write the MiniMax-H3-Image GGUF pack from the publisher Safetensors checkpoint.

Lossless: every BF16/F32 payload is copied byte for byte (no dtype change), with tensors of
more than four axes folded into GGML's fourth axis exactly as the native Safetensors loader does.
Usage: minimax-h3-gguf.py PUBLISHER_ROOT NEW_PACK_ROOT
"""
from hashlib import sha256
from pathlib import Path
import json
from math import prod
import shutil
import struct
import sys
from tempfile import TemporaryDirectory

COMPONENTS = (("text_encoder", "model.safetensors.index.json"),
              ("transformer_diffusers", "diffusion_pytorch_model.safetensors.index.json"),
              ("vae_diffusers", "diffusion_pytorch_model.safetensors"))
CONFIGS = ("tokenizer/tokenizer.json", "vae_diffusers/config.json", "transformer_diffusers/config.json",
           "text_encoder/config.json", "model_index.json")
GGML_TYPES = {"BF16": (30, 2), "F32": (0, 4)}
ALIGNMENT = 32


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Safetensors field {key!r}")
        result[key] = value
    return result


def tensors(directory, entry):
    shards = {}
    if entry.endswith(".json"):
        weight_map = json.loads((directory / entry).read_text(encoding="utf-8"),
                                object_pairs_hook=unique_fields)["weight_map"]
        for key, name in weight_map.items():
            if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".safetensors"):
                raise ValueError(f"{directory / entry}: invalid shard name {name!r}")
            shards.setdefault(name, set()).add(key)
    else:
        shards[entry] = None
    if not shards:
        raise ValueError(f"{directory / entry}: empty weight map")
    for name, expected in sorted(shards.items()):
        path = directory / name
        with path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError(f"{path}: truncated Safetensors header")
            size, = struct.unpack("<Q", prefix)
            file_size = path.stat().st_size
            if not 0 < size <= min(100_000_000, file_size - 8):
                raise ValueError(f"{path}: invalid Safetensors header size {size}")
            header = json.loads(source.read(size), object_pairs_hook=unique_fields)
        header.pop("__metadata__", None)
        if not header:
            raise ValueError(f"{path}: no tensors")
        if expected is not None and header.keys() != expected:
            missing = sorted(expected - header.keys())
            extra = sorted(header.keys() - expected)
            raise ValueError(f"{path}: shard/index mismatch (missing {missing[:3]}, extra {extra[:3]})")
        spans = []
        for key, info in header.items():
            dtype = info["dtype"]
            if dtype not in GGML_TYPES:
                raise ValueError(f"{path}: unsupported dtype {dtype} for {key}")
            kind, width = GGML_TYPES[dtype]
            shape = info["shape"]
            if not shape or any(type(extent) is not int or extent < 1 for extent in shape):
                raise ValueError(f"{path}: invalid shape for {key}")
            start, end = info["data_offsets"]
            if (type(start) is not int or type(end) is not int or
                    not 0 <= start < end <= file_size - 8 - size or end - start != prod(shape) * width):
                raise ValueError(f"{path}: invalid payload span for {key}")
            spans.append((start, end))
            if len(shape) > 4:
                shape = [prod(shape[:-3]), *shape[-3:]]
            yield key, kind, shape[::-1], path, 8 + size + start, end - start
        previous = 0
        for start, end in sorted(spans):
            if start != previous:
                raise ValueError(f"{path}: overlapping or gapped tensor payload")
            previous = end
        if previous != file_size - 8 - size:
            raise ValueError(f"{path}: unindexed tensor payload")


def write(rows, output, component):
    kv = [("general.architecture", "minimax-h3-image"), ("minimax_h3.component", component)]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(kv))
    for key, value in kv:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, kind, ne, _, _, nbytes in rows:
        header += text(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        header += struct.pack("<IQ", kind, offset)
        offset += nbytes + (-nbytes % ALIGNMENT)
    header += b"\0" * (-len(header) % ALIGNMENT)
    digest = sha256(header)
    with output.open("wb") as target:
        target.write(header)
        buffer = bytearray(64 << 20)
        for name, _, _, path, start, nbytes in rows:
            with path.open("rb") as source:
                source.seek(start)
                remaining = nbytes
                while remaining:
                    view = memoryview(buffer)[:min(remaining, len(buffer))]
                    read = source.readinto(view)
                    if not read:
                        raise ValueError(f"truncated tensor {name} in {path}")
                    target.write(view[:read])
                    digest.update(view[:read])
                    remaining -= read
            padding = b"\0" * (-nbytes % ALIGNMENT)
            target.write(padding)
            digest.update(padding)
    return {"component": component, "tensors": len(rows), "bytes": output.stat().st_size,
            "sha256": digest.hexdigest()}


def main():
    source, pack = (Path(arg) for arg in sys.argv[1:3])
    if pack.exists() or pack.is_symlink():
        raise FileExistsError(f"{pack}: pack destination already exists; choose a new path")
    for name in CONFIGS:
        path = source / name
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"{path}: expected a JSON object")
        if name == "tokenizer/tokenizer.json":
            model = config.get("model")
            if not isinstance(model, dict) or model.get("type") != "BPE":
                raise ValueError(f"{path}: expected a BPE model")
            vocab = model.get("vocab")
            if not isinstance(vocab, dict) or not vocab or not isinstance(model.get("merges"), list):
                raise ValueError(f"{path}: expected a nonempty model.vocab and a model.merges array")
            pre_tokenizer = config.get("pre_tokenizer")
            if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "Sequence":
                raise ValueError(f"{path}: expected a pre_tokenizer Sequence")
            steps = pre_tokenizer.get("pretokenizers")
            if not isinstance(steps, list) or len(steps) != 2:
                raise ValueError(f"{path}: expected two pre_tokenizer steps")
    rows = {component: sorted(tensors(source / component, entry)) for component, entry in COMPONENTS}

    report = []
    pack.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".minimax-h3-", dir=pack.parent) as staging:
        staged = Path(staging) / "pack"
        for component, component_rows in rows.items():
            output = staged / component / "model.gguf"
            output.parent.mkdir(parents=True)
            report.append(write(component_rows, output, component))
        for name in CONFIGS:
            (staged / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, staged / name)
        staged.rename(pack)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
