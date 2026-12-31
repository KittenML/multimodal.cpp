#!/usr/bin/env python3
"""Rewrite a GGUF at another weight precision: f32, bf16, f16, q8_0 or q4_k.

  gguf_retype.py IN.gguf OUT.gguf --type q8_0      write OUT at the new precision
  gguf_retype.py --info FILE.gguf                  print the tensor type histogram (header check)

The key/value block and every non-weight tensor (norms, biases, convolutions, embeddings, tables, embedded files) are
copied byte for byte. "Weights" are the 2-D matmul matrices (no norm/embedding/table/bias word in the name); only
those and the Whisper token embedding move to bf16, f16, q8_0 or q4_k (--conv adds the 16-bit float convolutions).
Target f32 also widens every other float or quantised tensor. A row length that
is not a multiple of the block size stays as it is. --include REGEX adds tensors the name filter would skip. Q8_0 and Q4_K use ggml's block layouts (Q4_K follows
quantize_row_q4_K_ref: 20-step scale search per 32 values, 6-bit scales and minimums). Needs numpy; a quantised
source also needs `pip install gguf`.
"""
import argparse
import multiprocessing
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, BF16 = 0, 1, 2, 6, 8, 12, 30
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q4_0: (32, 18), Q5_0: (32, 22), Q8_0: (32, 34), Q4_K: (256, 144)}
RAW = {24: 1, 25: 2, 26: 4, 27: 8, 28: 8}  # integer and F64 tensors are copied as they are
TARGETS = {"f32": F32, "bf16": BF16, "f16": F16, "q8_0": Q8_0, "q4_k": Q4_K}
# ggml_ftype (whisper.ftype) and llama file type (general.file_type) of each target.
FTYPE = {"f32": (0, 0), "f16": (1, 1), "q8_0": (7, 7), "q4_k": (12, 14), "bf16": (24, 32)}
SKIP = re.compile(r"norm|emb|position|pos_|_pos|table|vocab|mel|filter|rope|bias|scale|gamma|beta|running|\bbn\b")
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Gguf:
    def __init__(self, path):
        self.buf = np.memmap(path, dtype=np.uint8, mode="r")
        self.pos = 0
        assert bytes(self.buf[:4]) == b"GGUF" and self.take("4xI") == 3, "not a GGUF v3 file"
        n_tensors, n_kv = self.take("Q"), self.take("Q")
        self.kv_start, self.alignment, self.int_keys = self.pos, 32, {}
        for _ in range(n_kv):
            key, kind = self.string(), self.take("I")
            if kind in (4, 5):  # 32-bit integer keys the rewrite may patch
                self.int_keys[key] = self.pos
            if key == "general.alignment":
                self.alignment = self.take("I")
            else:
                self.skip(kind)
        self.kv_end = self.pos
        self.tensors = []
        for _ in range(n_tensors):
            name, nd = self.string(), self.take("I")
            dims = [self.take("Q") for _ in range(nd)]
            kind, offset = self.take("I"), self.take("Q")
            self.tensors.append((name, dims, kind, offset))
        self.base = -(-self.pos // self.alignment) * self.alignment

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q")
        self.pos += n
        return bytes(self.buf[self.pos - n:self.pos]).decode()

    def skip(self, kind):
        if kind == 8:
            self.string()
        elif kind == 9:
            sub, n = self.take("I"), self.take("Q")
            if sub in SIZE:
                self.pos += SIZE[sub] * n
            else:
                for _ in range(n):
                    self.skip(sub)
        else:
            self.pos += SIZE[kind]

    def raw(self, dims, kind, offset):
        elements = int(np.prod(dims)) if dims else 1
        block, size = BLOCK.get(kind, (1, RAW.get(kind)))
        return self.buf[self.base + offset:self.base + offset + elements // block * size]


def to_f32(raw, kind, dims):
    if kind == F32:
        return raw.view("<f4")
    if kind == F16:
        return raw.view("<f2").astype(np.float32)
    if kind == BF16:
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    import gguf  # quantised source
    return gguf.quants.dequantize(raw.reshape(-1, BLOCK[kind][1]), gguf.GGMLQuantizationType(kind)).reshape(-1)


def pack_bf16(x):
    u = x.view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)  # round to nearest even
    return (u >> 16).astype("<u2").view(np.uint8)


def pack_q8_0(x):
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=1) / 127
    q = np.rint(blocks / np.where(d == 0, 1, d)[:, None]).astype(np.int8)
    out = np.empty((len(blocks), 34), np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def pack_q4_k(x):
    rmin, rdelta = -1.0, 0.1  # quantize_row_q4_K_ref: make_qkx2_quants(32, 15, ..., -1, 0.1, 20)
    sb = x.reshape(-1, 256)
    x = sb.reshape(-1, 8, 32)
    av = np.sqrt((sb * sb).mean(axis=1))[:, None, None]
    w = av + np.abs(x)  # quantize_row_q4_K_ref weights
    lo = np.minimum(x.min(axis=2), 0)
    hi = x.max(axis=2)
    span = hi - lo
    flat = span == 0
    sw, sx = w.sum(2), (w * x).sum(2)

    def rms(scale, mn, levels):
        return (w * (scale[..., None] * levels + mn[..., None] - x) ** 2).sum(2)

    iscale = 15 / np.where(flat, 1, span)
    best_l = np.clip(np.rint(iscale[..., None] * (x - lo[..., None])), 0, 15)
    best_scale, best_min = 1 / iscale, lo.copy()
    best = rms(best_scale, best_min, best_l)
    for step in range(21):
        iscale = (rmin + rdelta * step + 15) / np.where(flat, 1, span)
        l = np.clip(np.rint(iscale[..., None] * (x - lo[..., None])), 0, 15)
        sl, sl2, sxl = (w * l).sum(2), (w * l * l).sum(2), (w * l * x).sum(2)
        d = sw * sl2 - sl * sl
        ok = d > 0
        d1 = np.where(ok, d, 1)
        scale = (sw * sxl - sx * sl) / d1
        mn = (sl2 * sx - sl * sxl) / d1
        pos = mn > 0
        mn = np.where(pos, 0, mn)
        scale = np.where(pos, sxl / np.where(sl2 == 0, 1, sl2), scale)
        err = rms(scale, mn, l)
        better = ok & (err < best)
        best = np.where(better, err, best)
        best_l = np.where(better[..., None], l, best_l)
        best_scale = np.where(better, scale, best_scale)
        best_min = np.where(better, mn, best_min)
    best_scale = np.where(flat, 0, best_scale)
    mins = -best_min
    max_scale, max_min = best_scale.max(1), mins.max(1)
    ls = np.minimum(np.rint(np.where(max_scale > 0, 63 / np.where(max_scale > 0, max_scale, 1), 0)[:, None] * best_scale), 63).astype(np.uint8)
    lm = np.minimum(np.rint(np.where(max_min > 0, 63 / np.where(max_min > 0, max_min, 1), 0)[:, None] * mins), 63).astype(np.uint8)
    out = np.zeros((len(sb), 144), np.uint8)
    d16, m16 = (max_scale / 63).astype("<f2"), (max_min / 63).astype("<f2")
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m16.view(np.uint8).reshape(-1, 2)
    sc = out[:, 4:16]
    sc[:, 0:4] = ls[:, :4] | ((ls[:, 4:] >> 4) << 6)
    sc[:, 4:8] = lm[:, :4] | ((lm[:, 4:] >> 4) << 6)
    sc[:, 8:12] = (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4)
    d = d16.astype(np.float32)[:, None] * ls
    dm = m16.astype(np.float32)[:, None] * lm
    levels = np.clip(np.rint((x + dm[..., None]) / np.where(d == 0, 1, d)[..., None]), 0, 15).astype(np.uint8)
    levels = np.where((d == 0)[..., None], 0, levels).reshape(-1, 4, 2, 32)  # (superblock, 64-value group, lo/hi, 32)
    out[:, 16:] = (levels[:, :, 0] | (levels[:, :, 1] << 4)).reshape(-1, 128)
    return out.reshape(-1)


def eligible(name, dims, include=None):
    return len(dims) == 2 and dims[0] * dims[1] >= 4096 and \
        (not SKIP.search(name.lower()) or include is not None and re.search(include, name))


def plan(kind, name, dims, target, widen, include=None, conv=None):
    """The type a tensor is written as."""
    if kind not in BLOCK:
        return kind  # integers, embedded files
    if widen:
        return F32
    if conv and len(dims) >= 3 and int(np.prod(dims)) >= 4096 and kind in (F32, F16, BF16):
        return TARGETS[conv]  # convolution weights, for packs whose runtime reads them as 16-bit floats
    if not eligible(name, dims, include):
        return kind
    if BLOCK[target][0] > 1 and dims[0] % BLOCK[target][0]:
        return kind
    return target


def encode(x, kind):
    if kind == F32:
        return x.astype("<f4").view(np.uint8)
    if kind == F16:
        return x.astype("<f2").view(np.uint8)
    return {BF16: pack_bf16, Q8_0: pack_q8_0, Q4_K: pack_q4_k}[kind](np.ascontiguousarray(x, np.float32))


def retype(source, output, precision, include=None, conv=None, like=None):
    g = Gguf(source)
    shape = {n: k for n, _, k, _ in Gguf(like).tensors} if like else None
    # whisper.cpp sizes the token embedding from whisper.ftype. Match the get_model.py recipe.
    embedding = "decoder.token_embedding.weight" if "whisper.ftype" in g.int_keys else None
    target = TARGETS[precision]
    widen = target == F32
    types = [plan(kind, name, dims, target, widen, ".*" if name == embedding else include, conv)
             for name, dims, kind, _ in g.tensors]
    if shape and target in (Q8_0, Q4_K):  # only the tensors the template holds at a block type
        types = [t if shape.get(n, F32) in (Q8_0, Q4_K, Q4_0, Q5_0) or t == k else k for (n, _, k, _), t in zip(g.tensors, types)]
    if shape and target == BF16:  # keep tensors the model's F16 layout requires in F32
        types = [t if shape.get(n) == F16 else k for (n, _, k, _), t in zip(g.tensors, types)]
    pad = lambda n: -n % g.alignment
    infos, offset, offsets = bytearray(), 0, []
    for (name, dims, _, _), kind in zip(g.tensors, types):
        encoded = name.encode()
        infos += struct.pack("<Q", len(encoded)) + encoded + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, offset)
        block, size = BLOCK.get(kind, (1, RAW.get(kind)))
        offsets.append(offset)
        offset += (int(np.prod(dims)) // block * size + pad(int(np.prod(dims)) // block * size))
    kv = bytearray(g.buf[g.kv_start:g.kv_end])
    for key, value in (("whisper.ftype", FTYPE[precision][0]), ("general.file_type", FTYPE[precision][1])):
        if key in g.int_keys:
            struct.pack_into("<I", kv, g.int_keys[key] - g.kv_start, value)
    with open(output, "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(g.tensors), struct.unpack_from("<Q", g.buf, 16)[0]))
        out.write(kv)
        out.write(infos)
        out.write(b"\0" * pad(out.tell()))
        # Tensors are independent, so the encoding (Q4_K is slow in numpy) runs in a process pool; output order is kept.
        with multiprocessing.Pool(min(os.cpu_count() or 1, 48), _open, (source, types)) as pool:
            for index, data in enumerate(pool.imap(_encode, range(len(types)))):
                out.write(data)
                out.write(b"\0" * pad(len(data)))
    return histogram(output)


def _open(source, types):
    global _G, _TYPES
    _G, _TYPES = Gguf(source), types


def _encode(index):
    name, dims, kind, off = _G.tensors[index]
    raw = _G.raw(dims, kind, off)
    data = raw if _TYPES[index] == kind else encode(to_f32(raw, kind, dims), _TYPES[index])
    return np.ascontiguousarray(data).tobytes()


def histogram(path):
    names = {F32: "F32", F16: "F16", BF16: "BF16", Q8_0: "Q8_0", Q4_K: "Q4_K", Q4_0: "Q4_0", Q5_0: "Q5_0"}
    counts = {}
    for _, dims, kind, _ in Gguf(path).tensors:
        label = names.get(kind, f"type{kind}")
        counts[label] = counts.get(label, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--type", choices=TARGETS)
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--conv", choices=("bf16", "f16"), help="also store 3-D and 4-D float weights (convolutions) as this type")
    parser.add_argument("--like", help="same-model GGUF template for block quantization or F16-to-BF16 tensor placement")
    parser.add_argument("--include", help="regex of extra tensor names to retype (names with norm/embedding words are skipped)")
    args = parser.parse_args()
    if args.info:
        print(histogram(args.files[0]))
    elif args.type and len(args.files) == 2:
        print(retype(*args.files, args.type, args.include, args.conv, args.like))
    else:
        parser.error("give IN OUT --type, or --info FILE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
