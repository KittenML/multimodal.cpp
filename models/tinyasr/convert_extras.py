#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert the publisher's two helper models to GGUF, without changing a weight value:

    convert_extras.py tinylid.bin tinyasr-lid.gguf --revision HF_COMMIT          language identification
    convert_extras.py tinypar.tpar tinyasr-paragraphs.gguf --revision HF_COMMIT  paragraph breaks

4-bit weights become Q4_0 (the same codes and fp16 scales, in ggml's order). The file is read back and every tensor is
compared with the source before the program succeeds.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

SOURCE = "https://huggingface.co/TelegramMessenger/TinyASR"
RENAMED = {"ckb": "ku-Sorani", "kmr": "ku-Kurmanji"}


class Four:
    """A 4-bit matrix: codes 0..15 (value + 8), and one fp16 scale per `group` consecutive values."""

    def __init__(self, rows, cols, group, packed, scales):
        both = np.frombuffer(packed, np.uint8)
        self.codes = np.stack([both & 15, both >> 4], 1).reshape(-1)[: rows * cols].reshape(rows, cols)
        self.scales = np.frombuffer(scales, np.float16)
        self.rows, self.cols, self.group = rows, cols, group

    def f32(self):
        scale = self.scales[np.arange(self.rows * self.cols) // self.group].reshape(self.rows, self.cols)
        return (self.codes.astype(np.float32) - 8) * scale.astype(np.float32)

    def fits_q4_0(self):
        """Every run of 32 values in a row has one scale."""
        return self.cols % 32 == 0 and self.group % 32 == 0

    def q4_0(self):
        """rows x (cols / 32 blocks of fp16 scale and 16 bytes): value i in the low half of byte i, value 16 + i high."""
        codes = self.codes.reshape(self.rows, self.cols // 32, 32)
        out = np.zeros((self.rows, self.cols // 32, 18), np.uint8)
        first = np.arange(self.rows)[:, None] * self.cols + np.arange(self.cols // 32)[None, :] * 32
        out[:, :, :2] = self.scales[first // self.group].reshape(self.rows, -1, 1).view(np.uint8)
        out[:, :, 2:] = codes[:, :, :16] | (codes[:, :, 16:] << 4)
        return out.reshape(self.rows, -1)


def read_lid(data):
    at = 0

    def take(n):
        nonlocal at
        piece = data[at:at + n]
        if len(piece) != n:
            raise ValueError("tinylid file is truncated")
        at += n
        return piece

    def u32():
        return struct.unpack("<I", take(4))[0]

    def f32s(n):
        return np.frombuffer(take(4 * n), np.float32)

    def mat(rows, cols):
        kind = take(1)[0]
        if (u32(), u32()) != (rows, cols):
            raise ValueError("unexpected tensor shape")
        if kind == 0:
            return f32s(rows * cols).reshape(rows, cols)
        if kind != 1:
            raise ValueError("unknown tensor kind")
        group, n = u32(), rows * cols
        scales = take(n // group * 2)
        return Four(rows, cols, group, take(n // 2), scales)

    def vec(n):
        value = mat(n, 1)
        return (value.f32() if isinstance(value, Four) else value).reshape(n)

    if take(4) != b"TLID" or u32() != 1:
        raise ValueError("not a tinylid v1 file")
    mels, dim, heads, layers, languages = (u32() for _ in range(5))
    ffn = [u32() for _ in range(layers)]
    codes, sisters = [], []
    for _ in range(languages):
        code, _, close = take(take(1)[0]).decode().partition("\0")
        codes.append(RENAMED.get(code, code))
        sisters.append(",".join(RENAMED.get(c, c) for c in close.split(",") if c))
    tensors = {"mel_filters": f32s(mels * 201).reshape(mels, 201)}

    def linear(name, rows, cols):
        tensors[name + ".weight"] = mat(rows, cols)
        tensors[name + ".bias"] = vec(rows)

    def norm(name):
        tensors[name + ".weight"] = vec(dim)
        tensors[name + ".bias"] = vec(dim)

    linear("conv1", dim, mels * 3)
    linear("conv2", dim, dim * 3)
    for i, hidden in enumerate(ffn):
        p = f"blk.{i}."
        norm(p + "ln1")
        q, q_bias, k, v, v_bias = mat(dim, dim), vec(dim), mat(dim, dim), mat(dim, dim), vec(dim)
        # q, k, v as one matrix of rows; q's 1 / sqrt(head size) is applied in the graph
        if not all(isinstance(x, Four) and x.group == q.group for x in (q, k, v)):
            raise ValueError("unexpected q, k, v layout")
        qkv = Four(3 * dim, dim, q.group, bytes(3 * dim * dim // 2), np.concatenate([q.scales, k.scales, v.scales]).tobytes())
        qkv.codes = np.concatenate([q.codes, k.codes, v.codes])
        tensors[p + "qkv.weight"] = qkv
        tensors[p + "qkv.bias"] = np.concatenate([q_bias, np.zeros(dim, np.float32), v_bias])
        linear(p + "o", dim, dim)
        norm(p + "ln2")
        linear(p + "fc1", hidden, dim)
        linear(p + "fc2", dim, hidden)
    norm("ln_out")
    pool = mat(1, dim)
    tensors["pool.weight"] = (pool.f32() if isinstance(pool, Four) else pool).reshape(dim)
    tensors["pool.bias"] = vec(1)
    norm("norm")
    linear("head", languages, dim)
    if at != len(data):
        raise ValueError("trailing bytes in the tinylid file")
    meta = {"n_mels": mels, "dim": dim, "heads": heads, "layers": layers, "languages": codes, "sisters": sisters}
    return "tinyasr-lid", "tinyasr_lid", meta, tensors


def read_paragraphs(data):
    if data[:8] != b"TPAR4\0\0\0":
        raise ValueError("not a TPAR4 file")
    size = struct.unpack_from("<I", data, 8)[0]
    header = json.loads(data[12:12 + size])
    at, tensors = 12 + size, {}
    for spec in header["tensors"]:
        shape, n = spec["shape"], int(np.prod(spec["shape"]))
        if spec["dtype"] == "q4g64":
            packed = data[at:at + spec["n_packed"]]
            scales = data[at + spec["n_packed"]:at + spec["n_packed"] + spec["n_scales"]]
            at += spec["n_packed"] + spec["n_scales"]
            rows, cols = (shape[0], shape[1]) if len(shape) == 2 else (1, n)
            value = Four(rows, cols, 64, packed, scales)
            if len(shape) != 2:
                value = value.f32().reshape(n)
        else:
            value = np.frombuffer(data[at:at + spec["n_bytes"]], np.float16).reshape(shape)
            at += spec["n_bytes"]
        tensors[spec["name"]] = value
    if at != len(data):
        raise ValueError("trailing bytes in the paragraph file")
    meta = header["meta"]
    meta = {"languages": meta["lang_list"], "tau_paragraph": float(meta.get("tau_pp", 0.34)),
            "tau_line": float(meta.get("tau_nl", 0.45))}
    return "tinyasr-paragraphs", "tinyasr_para", meta, tensors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--revision", required=True, help="the publisher's Hugging Face commit the source came from")
    args = ap.parse_args()

    import gguf
    T = gguf.GGMLQuantizationType
    data = args.source.read_bytes()
    arch, prefix, meta, tensors = (read_lid if data[:4] == b"TLID" else read_paragraphs)(data)
    w = gguf.GGUFWriter(str(args.out), arch)
    w.add_string("general.license", "apache-2.0")
    w.add_string("general.source.url", SOURCE)
    w.add_string(prefix + ".source_revision", args.revision)
    for name, value in meta.items():
        add = w.add_uint32 if isinstance(value, int) else w.add_float32 if isinstance(value, float) else w.add_array
        add(f"{prefix}.{name}", value)
    for name, value in tensors.items():
        if isinstance(value, Four) and value.fits_q4_0():
            w.add_tensor(name, value.q4_0(), raw_dtype=T.Q4_0)
        else:
            w.add_tensor(name, np.ascontiguousarray(value.f32() if isinstance(value, Four) else value))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    written = {t.name: t for t in gguf.GGUFReader(str(args.out)).tensors}
    if written.keys() != tensors.keys():
        raise ValueError("the written file has other tensors than the source")
    for name, value in tensors.items():
        t = written[name]
        want = value.f32() if isinstance(value, Four) else value
        got = gguf.quants.dequantize(t.data, t.tensor_type) if t.tensor_type == T.Q4_0 else t.data
        if not np.array_equal(np.asarray(got).reshape(want.shape), want):
            raise ValueError(f"tensor {name} differs from the source")
    print(f"{args.out}: {len(tensors)} tensors equal to the source, {args.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
