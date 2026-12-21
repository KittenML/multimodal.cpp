#!/usr/bin/env python3
"""Rewrap .safetensors files as GGUF: same tensor names, bytes and __metadata__ strings, only the container changes.

  python3 tools/kyutai_to_gguf.py IN.safetensors OUT.gguf
  python3 tools/kyutai_to_gguf.py KYUTAI_PACK_DIR OUT_DIR   # every weight file, pack and release manifests
"""

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

ALIGN = 64  # every safetensors dtype used in place (BF16, F32, I64) stays naturally aligned
# safetensors dtype -> (ggml type, bytes per value)
GGML = {"F32": (0, 4), "F16": (1, 2), "I8": (24, 1), "I32": (26, 4), "I64": (27, 8), "BF16": (30, 2)}


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def convert(src, dst):
    with src.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        meta = header.pop("__metadata__", {})
        infos, order, offset = [], [], 0
        for name, t in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            shape = t["shape"] or [1]
            if t["dtype"] not in GGML or len(shape) > 4:
                raise SystemExit(f"{src}: {name}: unsupported tensor ({t['dtype']}, shape {shape})")
            kind, width = GGML[t["dtype"]]
            begin, end = t["data_offsets"]
            count = 1
            for d in shape:
                count *= d
            if end - begin != count * width:
                raise SystemExit(f"{src}: {name}: {end - begin} bytes for shape {shape}")
            infos.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
            order.append((begin, end - begin))
            offset += (end - begin + ALIGN - 1) // ALIGN * ALIGN
        kv = [string("general.alignment") + struct.pack("<II", 4, ALIGN),
              string("general.architecture") + struct.pack("<I", 8) + string("safetensors")]
        kv += [string(k) + struct.pack("<I", 8) + string(v) for k, v in meta.items() if not k.startswith("general.")]
        head = b"".join([b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))] + kv + infos)
        with dst.open("wb") as out:
            out.write(head + bytes(-len(head) % ALIGN))
            for begin, size in order:
                f.seek(8 + length + begin)
                left = size
                while left:
                    chunk = f.read(min(left, 1 << 24))
                    if not chunk:
                        raise SystemExit(f"{src}: truncated")
                    out.write(chunk)
                    left -= len(chunk)
                out.write(bytes(-size % ALIGN))
    print(f"{dst.name}: {len(infos)} tensors, {dst.stat().st_size} bytes")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def kyutai_pack(src, out):
    """Copy a Kyutai TTS pack (the published folder layout) with every .safetensors rewrapped as GGUF."""
    pack = json.loads((src / "kyutai_pack.json").read_text())
    renamed = {}
    # Weights layout 2 names: <model>-<precision>.gguf, one flat folder, no ".safetensors" in any name.
    names = {pack["files"]["lm"]: "kyutai-tts-1.6b-bf16.gguf", pack["files"]["mimi"]: "kyutai-tts-1.6b-mimi.gguf",
             pack["files"]["aux"]: "kyutai-tts-1.6b-aux.gguf", pack["files"]["tokenizer"]: "kyutai-tts-1.6b-tokenizer.model",
             "model/config.json": "config.json"}
    names.update({v["file"]: f"voices/kyutai-tts-1.6b-voice-{v['alias']}.gguf" for v in pack["voices"]})
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        name = path.relative_to(src).as_posix()
        if name in ("kyutai_pack.json", "release-files.json"):
            continue
        target = names.get(name) or (name.removesuffix(".safetensors") + ".gguf" if name.endswith(".safetensors") else name)
        renamed[name] = target
        (out / target).parent.mkdir(parents=True, exist_ok=True)
        convert(path, out / target) if name.endswith(".safetensors") else shutil.copyfile(path, out / target)
    pack["files"] = {key: renamed.get(value, value) for key, value in pack["files"].items()}
    pack["file_sha256"]["aux"] = sha256(out / pack["files"]["aux"])
    for voice in pack["voices"]:
        voice["file"] = renamed[voice["file"]]
        voice["sha256"] = sha256(out / voice["file"])
    (out / "kyutai_pack.json").write_text(json.dumps(pack, indent=1))
    files = {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)}
             for name in sorted([*renamed.values(), "kyutai_pack.json"])}
    (out / "release-files.json").write_text(json.dumps(files, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    if source.is_dir():
        if source.resolve() == target.resolve():
            raise SystemExit("OUT_DIR must differ from KYUTAI_PACK_DIR")
        kyutai_pack(source, target)
    else:
        convert(source, target)
