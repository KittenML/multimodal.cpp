#!/usr/bin/env python3
"""Build the Kokoro GGUF pack: the one weight file every Kokoro route reads (offline tool; Python is never used at
inference).

  python3 kokoro_gguf.py --sdk AUDIO_CPP_CHECKOUT --publisher KOKORO_SNAPSHOT --out kokoro-f32.gguf [--multilingual]

For a fine-tune, replace --publisher KOKORO_SNAPSHOT with --local path/to/checkpoint.pth.
Put config.json and voices/*.pt beside the checkpoint. Its SHA-256 identifies the local revision.

It runs audio.cpp's own converter (tools/gguf/kokoro_tts_convert.py at the SDK checkout, unmodified on disk) with
every tensor kept in FP32, so the kokoro-ggml route (audio.cpp kokoro_tts GGUF loader) reads it as is, and the
hand-kernel fast paths (models/kokoro/gguf_pack.cc) derive their layouts from the same publisher tensors. Contents:
all publisher voices, config/vocab, the Chinese and Japanese G2P tables when jieba/pypinyin/misaki are installed,
eSpeak-ng data and UniDic with --multilingual, and "multimodal/revision". Every tensor is checked equal to the
checkpoint. Writes <out>.sha256 (the plugin's integrity check) and <out>.provenance.json.
"""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
from subprocess import check_output
import sys

import numpy as np

REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"


def gguf_tensors(path):
    """name -> (ggml type, numpy view). Minimal GGUF v3 reader: gguf.GGUFReader expands the embedded-file byte array
    into one Python object per byte (tens of GB for the zh/ja tables)."""
    import struct
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, buf, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def string():
        nonlocal pos
        n = take("Q")
        pos += n
        return bytes(buf[pos - n:pos]).decode()

    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(kind):
        nonlocal pos
        if kind == 8:
            string()
        elif kind == 9:
            sub, n = take("I"), take("Q")
            if sub in size:
                pos += size[sub] * n
            else:
                for _ in range(n):
                    skip(sub)
        else:
            pos += size[kind]

    assert bytes(buf[:4]) == b"GGUF" and take("4xI") == 3
    n_tensors, n_kv = take("Q"), take("Q")
    alignment = 32
    for _ in range(n_kv):
        key, kind = string(), take("I")
        if key == "general.alignment":
            alignment = take("I")
        else:
            skip(kind)
    infos = []
    for _ in range(n_tensors):
        name, nd = string(), take("I")
        dims = [take("Q") for _ in range(nd)]
        kind, offset = take("I"), take("Q")
        infos.append((name, dims, kind, offset))
    base = (pos + alignment - 1) // alignment * alignment
    out = {}
    for name, dims, kind, offset in infos:
        count = int(np.prod(dims)) if dims else 1
        out[name] = (kind, np.frombuffer(buf, np.float32, count, base + offset) if kind == 0 else None)
    return out


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--sdk", type=Path, required=True)
    source_group = ap.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--publisher", type=Path)
    source_group.add_argument("--local", type=Path, help="Kokoro-82M checkpoint beside config.json and voices/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--multilingual", action="store_true", help="embed eSpeak-ng data and UniDic (Japanese)")
    a = ap.parse_args()
    checksum = Path(str(a.out) + ".sha256")
    receipt_file = a.out.with_suffix(".provenance.json")
    if a.local:
        # The SDK writes this temporary sibling before renaming it to the requested output.
        for path in (a.out, a.out.with_suffix(".gguf.partial"), checksum, receipt_file):
            if path.exists() or path.is_symlink():
                ap.error(f"{path} already exists, choose a new --out path")
    directory = a.local.parent if a.local else a.publisher
    revision = digest(a.local) if a.local else REVISION
    source = a.sdk / "tools/gguf/kokoro_tts_convert.py"
    sdk_hash = check_output(["git", "-C", str(a.sdk), "rev-parse", "HEAD"], text=True).strip()
    original = source.read_text()
    block = "if array.ndim >= 2 and all(d > 1 for d in array.shape):"
    if original.count(block) != 1:
        raise ValueError("unrecognized stock Kokoro converter storage precision branch")
    adapted = original.replace(block, "if precision != 'f32' and array.ndim >= 2 and all(d > 1 for d in array.shape):")
    ns = {"__name__": "stock_kokoro_converter_for_export", "__file__": str(source)}
    exec(compile(adapted, str(source), "exec"), ns)
    tables = "zh+ja"
    try:
        ns["load_g2p_tables"]()
    except Exception as e:  # noqa: BLE001 - the tables are optional; English and eSpeak languages need none
        print(f"kokoro_gguf: no zh/ja G2P tables ({type(e).__name__}: {e}); Chinese and Japanese stay unavailable",
              file=sys.stderr)
        ns["load_g2p_tables"] = dict
        tables = "none"
    stock_source = ns["load_official_source"]

    def with_revision(*args, **kw):
        config, voices, files, weights = stock_source(*args, **kw)
        files["multimodal/revision"] = revision.encode()
        return config, voices, files, weights

    ns["load_official_source"] = with_revision
    if a.out.exists() and not a.local:
        a.out.unlink()
    checkpoint = (a.local.name,) if a.local else ()
    ns["convert"](directory, a.out, "f32", False, a.sdk / "model_specs/kokoro_tts.json", a.multilingual, *checkpoint)
    saved = gguf_tensors(a.out)
    model = ns["load_official_weights"](directory, *checkpoint)
    if len(saved) != len(model):
        raise ValueError("different source and export tensor counts")
    for index, name in enumerate(sorted(model)):
        kind, data = saved[f"kokoro.{index}"]
        tensor = model[name].float().numpy()
        if kind != 0 or not np.array_equal(data.reshape(tensor.shape), tensor):
            raise ValueError(f"FP32 exported tensor differs: {name}")
    pack = digest(a.out)
    checksum.write_text(pack + "\n")
    receipt = {"publisher": None if a.local else "hexgrad/Kokoro-82M", "revision": revision, "engine_source": sdk_hash,
               "stock_converter_sha256": digest(source), "export_converter_sha256": sha256(adapted.encode()).hexdigest(),
               "pack_sha256": pack, "f32_tensors_equal": len(model), "voices": len(list((directory / "voices").glob("*.pt"))),
               "g2p_tables": tables, "multilingual_resources": a.multilingual}
    receipt_file.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
