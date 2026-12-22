#!/usr/bin/env python3
"""Convert the published VieNeu-TTS-v3-Turbo weight packs to GGUF, tensor bytes unchanged.

  python3 tools/vieneu_to_gguf.py VIENEU_FOLDER OUT_DIR

VIENEU_FOLDER is a copy of the release's VieNeu-TTS-v3-Turbo/ folder; only the files found in it are converted.
cpu/manifest.json and cpu/release-files.json are rewritten with the new names, sizes and hashes.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

ALIGN = 64
# ggml types
F32, I8, I32, BF16 = 0, 24, 26, 30
WIDTH = {F32: 4, I8: 1, I32: 4, BF16: 2}


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(out, kv, tensors):
    """tensors: (name, logical shape, ggml type, data bytes)."""
    head = [b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 2),
            string("general.alignment") + struct.pack("<II", 4, ALIGN),
            string("general.architecture") + struct.pack("<I", 8) + string("vieneu")]
    head += [string(key) + struct.pack("<I", 8) + string(value) for key, value in kv.items()]
    data, offset = [], 0
    for name, shape, kind, raw in tensors:
        shape = list(shape) or [1]
        count = 1
        for d in shape:
            count *= d
        if len(shape) > 4 or len(raw) != count * WIDTH[kind]:
            raise SystemExit(f"{name}: unsupported tensor ({len(raw)} bytes, shape {shape})")
        head.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
        data += [raw, bytes(-len(raw) % ALIGN)]
        offset += len(raw) + len(data[-1])
    head = b"".join(head)
    with out.open("wb") as stream:
        stream.write(head + bytes(-len(head) % ALIGN))
        stream.writelines(data)


def vcpk(blob):
    if blob[:8] != b"VCPKv001":
        raise SystemExit("not a VCPK pack")
    for i in range(struct.unpack_from("<Q", blob, 8)[0]):
        name, dtype, ndim, *shape, offset, nbytes = struct.unpack_from("<64sII4QQQ", blob, 16 + 120 * i)
        shape = shape[:ndim]
        count = 1
        for d in shape:
            count *= d
        # dtype 0 is float32 and 2 is int8; 1 is bf16 in the CPU LM pack and int32 elsewhere
        kind = F32 if dtype == 0 else I8 if dtype == 2 else BF16 if nbytes == 2 * count else I32
        yield name.split(b"\0")[0].decode(), shape, kind, blob[offset:offset + nbytes]


def convert_vcpk(source, out):
    write_gguf(out, {}, list(vcpk(source.read_bytes())))


def convert_cuda(source, out):
    """VNPK: the JSON header (without its tensor table) becomes the KV vieneu.header."""
    blob = source.read_bytes()
    if blob[:4] != b"VNPK":
        raise SystemExit(f"{source}: not a VNPK pack")
    length = struct.unpack_from("<Q", blob, 8)[0]
    header = json.loads(blob[16:16 + length])
    base = (16 + length + 255) // 256 * 256
    kinds = {"f32": F32, "bf16": BF16, "i32": I32}
    tensors = [(name, t["shape"], kinds[t["dtype"]], blob[base + t["offset"]:base + t["offset"] + t["nbytes"]])
               for name, t in sorted(header.pop("tensors").items(), key=lambda item: item[1]["offset"])]
    write_gguf(out, {"vieneu.header": json.dumps(header, ensure_ascii=False, separators=(",", ":"))}, tensors)


def convert_perth(source, out):
    """VNPT: layer<i>.w [out, in, k] and layer<i>.b [out]; vieneu.perth.act has one 0 or 1 per layer."""
    blob = source.read_bytes()
    magic, version, count = struct.unpack_from("<4sII", blob)
    if magic != b"VNPT" or version != 1:
        raise SystemExit(f"{source}: not a VNPT file")
    at, act, tensors = 12, "", []
    for i in range(count):
        out_ch, in_ch, k, activation = struct.unpack_from("<iiii", blob, at)
        at += 16
        for name, shape in ((f"layer{i}.w", [out_ch, in_ch, k]), (f"layer{i}.b", [out_ch])):
            size = 4
            for d in shape:
                size *= d
            tensors.append((name, shape, F32, blob[at:at + size]))
            at += size
        act += "1" if activation else "0"
    kv = {"vieneu.perth.act": act}
    if at < len(blob):
        length = struct.unpack_from("<I", blob, at)[0]
        kv["vieneu.perth.hp"] = blob[at + 4:at + 4 + length].decode()
    write_gguf(out, kv, tensors)


def convert_hip(source, out):
    """safetensors: each __metadata__ string becomes the KV vieneu.meta.<key>."""
    blob = source.read_bytes()
    length = struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8:8 + length])
    meta = header.pop("__metadata__", {})
    base = 8 + length
    kinds = {"F32": F32, "BF16": BF16, "I32": I32}
    tensors = [(name, t["shape"], kinds[t["dtype"]], blob[base + t["data_offsets"][0]:base + t["data_offsets"][1]])
               for name, t in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])]
    write_gguf(out, {f"vieneu.meta.{k}": v for k, v in meta.items()}, tensors)


CONVERT = {
    "cpu/vieneu-cpu.vcpk": convert_vcpk,
    "cpu/moss-codec.vcpk": convert_vcpk,
    "cpu/voices.vcpk": convert_vcpk,
    "perth.vcpk": convert_vcpk,
    "cuda/vieneu-cuda.bin": convert_cuda,
    "cuda/perth.bin": convert_perth,
    "rocm/vieneu-hip.safetensors": convert_hip,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    renamed = {}  # old file name -> (new name, bytes, sha256)
    for relative, convert in CONVERT.items():
        source = a.source / relative
        if not source.is_file():
            continue
        out = a.out / Path(relative).with_suffix(".gguf")
        out.parent.mkdir(parents=True, exist_ok=True)
        convert(source, out)
        data = out.read_bytes()
        renamed[source.name] = (out.name, len(data), hashlib.sha256(data).hexdigest())
        print(f"{out.relative_to(a.out).as_posix()}: {len(data)} bytes")
    manifest = a.source / "cpu/manifest.json"
    if manifest.is_file():
        pack = json.loads(manifest.read_text(encoding="utf-8"))
        files = {}
        for name, digest in pack["files"].items():
            new = renamed.get(name)
            files[new[0] if new else name] = new[2] if new else digest
        pack["files"] = files
        text = (json.dumps(pack, indent=1) + "\n").encode()
        (a.out / "cpu").mkdir(parents=True, exist_ok=True)
        (a.out / "cpu/manifest.json").write_bytes(text)
        listing = a.source / "cpu/release-files.json"
        if listing.is_file():
            entries = {}
            for name, entry in json.loads(listing.read_text(encoding="utf-8")).items():
                if name == "manifest.json":
                    entry = {"bytes": len(text), "sha256": hashlib.sha256(text).hexdigest()}
                elif name in renamed:
                    name, size, digest = renamed[name]
                    entry = {"bytes": size, "sha256": digest}
                entries[name] = entry
            (a.out / "cpu/release-files.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
