#!/usr/bin/env python3
"""Write the MiniMax-H3-Image GGUF pack from the publisher Safetensors checkpoint.

Lossless: every BF16/F32 payload is copied byte for byte (no dtype change), with tensors of
more than four axes folded into GGML's fourth axis exactly as the native Safetensors loader does.
Usage: minimax-h3-gguf.py PUBLISHER_ROOT PACK_ROOT
"""
from pathlib import Path
import json
import shutil
import struct
import sys

COMPONENTS = (("text_encoder", "model.safetensors.index.json"),
              ("transformer_diffusers", "diffusion_pytorch_model.safetensors.index.json"),
              ("vae_diffusers", "diffusion_pytorch_model.safetensors"))
CONFIGS = ("tokenizer/tokenizer.json", "vae_diffusers/config.json", "transformer_diffusers/config.json",
           "text_encoder/config.json", "model_index.json")
GGML_TYPES = {"BF16": 30, "F32": 0}
ALIGNMENT = 32
REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tensors(directory, entry):
    if entry.endswith(".json"):
        files = sorted(set(json.loads((directory / entry).read_text())["weight_map"].values()))
    else:
        files = [entry]
    for name in files:
        path = directory / name
        with path.open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(size))
        for key, info in header.items():
            if key == "__metadata__" or info["dtype"] not in GGML_TYPES:
                continue  # the native loader ignores other dtypes too
            shape = info["shape"]
            assert shape, f"scalar tensor {key}"
            if len(shape) > 4:
                folded = 1
                for extent in shape[:-3]:
                    folded *= extent
                shape = [folded, *shape[-3:]]
            start, end = info["data_offsets"]
            yield key, GGML_TYPES[info["dtype"]], shape[::-1], path, 8 + size + start, end - start


def write(directory, entry, output, component):
    rows = sorted(tensors(directory, entry))
    assert len({row[0] for row in rows}) == len(rows), "duplicate tensor names"
    kv = [("general.architecture", "minimax-h3-image"), ("minimax_h3.component", component),
          ("minimax_h3.source_revision", REVISION)]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(kv))
    for key, value in kv:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, kind, ne, _, _, nbytes in rows:
        header += text(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        header += struct.pack("<IQ", kind, offset)
        offset += nbytes + (-nbytes % ALIGNMENT)
    partial = output.with_suffix(".partial")
    with partial.open("wb") as target:
        target.write(header + b"\0" * (-len(header) % ALIGNMENT))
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
                    remaining -= read
            target.write(b"\0" * (-nbytes % ALIGNMENT))
    partial.rename(output)
    return {"component": component, "tensors": len(rows), "bytes": output.stat().st_size}


def check_configs(source):
    """Name a file that is missing or cut off before the long conversion, not when the model loads."""
    for name in CONFIGS:
        try:
            config = json.loads((source / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            sys.exit(f"{source / name}: {error}; download it again")
        if name.startswith("tokenizer/"):
            config = config.get("model", {}).get("vocab") if isinstance(config, dict) else None
        if not config or not isinstance(config, dict):
            sys.exit(f"{source / name}: incomplete; download it again")


def main():
    source, pack = (Path(arg) for arg in sys.argv[1:3])
    check_configs(source)
    report = []
    for component, entry in COMPONENTS:
        (pack / component).mkdir(parents=True, exist_ok=True)
        output = pack / component / "model.gguf"
        if not output.exists():
            report.append(write(source / component, entry, output, component))
    for name in CONFIGS:
        (pack / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, pack / name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
