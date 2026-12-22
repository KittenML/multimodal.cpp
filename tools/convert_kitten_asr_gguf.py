#!/usr/bin/env python3
# Copyright 2026 KittenML. Apache-2.0.
"""Offline conversion of a pinned KittenASR snapshot to its native GGUF pair.

Adapted from KittenML's asr/_gguf.py at cd23b0394cfbf24f8e2c7698f1dda302184f3483.
The original published affine and codebook codes, scales and zero points are
preserved for packed matrices. Conversion requires NumPy but runtime inference
does not. A pinned source inventory is required by the CLI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

CONVERTER_VERSION = 2

# ggml tensor types and GGUF value types used here
F32, F16, Q4_1, Q8_0, BF16, KASR_Q8 = 0, 1, 3, 8, 30, 44
KASR_Q4, KASR_IQ2, KASR_IQ4 = 45, 46, 47
_TYPE_NAME = {F32: "f32", F16: "f16", Q4_1: "q4_1", Q8_0: "q8_0", BF16: "bf16",
              KASR_Q8: "kasr_q8", KASR_Q4: "kasr_q4", KASR_IQ2: "kasr_iq2", KASR_IQ4: "kasr_iq4"}
_BLOCKS = {Q4_1: (32, 20), Q8_0: (32, 34), KASR_Q8: (32, 36), KASR_Q4: (32, 20),
           KASR_IQ2: (128, 34), KASR_IQ4: (128, 66)}
_PUBLISHED = ("int2", "int4", "int8")
_SOURCE_CODEBOOKS = {
    2: "c8ac734bf84c7ad3b8e7ec0e717e98e286110076727d6063c43e83ff20af5ae6",
    4: "d761caa26dbe10e6f176ed771e5759b3673213239dc52ff91d60891b38187efe",
}
U8, I8, U16, I16, U32, I32, F32V, BOOL, STR, ARR, U64, I64, F64 = range(13)
_ALIGN = 32
_QK8_0 = 32

# token types (llama.cpp)
_NORMAL, _UNUSED, _CONTROL, _USER_DEFINED = 1, 5, 3, 4


# ------------------------------------------------------------------ safetensors (numpy)
class SafeTensors:
    """Every tensor of a folder's *.safetensors files, memory-mapped: name -> (dtype, shape, raw array)."""

    _DT = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}

    def __init__(self, folder: str, precision=None):
        self.items: Dict[str, Tuple[str, Tuple[int, ...], str, int, int]] = {}
        self.packed = {}
        self.codebooks = {}
        self.parts = set()
        if precision is not None and precision not in _PUBLISHED:
            raise ValueError(f"invalid published precision {precision!r}")
        packed = os.path.join(folder, precision) if precision else None
        if packed and not all(os.path.isfile(os.path.join(packed, name))
                              for name in ("quant_meta.json", "quantized.safetensors")):
            raise FileNotFoundError(f"{packed} requires quant_meta.json and quantized.safetensors")
        dtypes = {**self._DT, "U8": np.uint8} if packed else self._DT
        files = [os.path.join(packed, "quantized.safetensors")] if packed else sorted(
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.startswith("model") and f.endswith(".safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {folder}")
        for path in files:
            with open(path, "rb") as fh:
                size = os.fstat(fh.fileno()).st_size
                length = fh.read(8)
                n = struct.unpack("<Q", length)[0] if len(length) == 8 else 0
                if not 2 <= n <= min(size - 8, 100_000_000):
                    raise ValueError(f"{path}: invalid safetensors header length {n}")
                header = json.loads(fh.read(n), object_pairs_hook=_unique_dict)
            base = 8 + n
            ranges = []
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                code, shape = meta["dtype"], tuple(meta["shape"])
                if code not in dtypes:
                    raise ValueError(f"{path}: tensor {name} has unsupported dtype {code}")
                a, b = meta["data_offsets"]
                if any(type(d) is not int or d < 0 for d in shape):
                    raise ValueError(f"{path}: tensor {name} has an invalid shape {shape}")
                if not 0 <= a <= b <= size - base or b - a != math.prod(shape) * np.dtype(dtypes[code]).itemsize:
                    raise ValueError(f"{path}: tensor {name} has invalid data offsets")
                if name in self.items:
                    raise ValueError(f"{path}: duplicated tensor {name}")
                ranges.append((a, b))
                self.items[name] = (code, shape, path, base + a, b - a)
            end = 0
            for start, stop in sorted(ranges):
                if start != end:
                    raise ValueError(f"{path}: overlapping or non-contiguous tensor data offsets")
                end = stop
            if end != size - base:
                raise ValueError(f"{path}: unclaimed tensor data")
        if packed:
            self._read_packed(os.path.join(packed, "quant_meta.json"), int(precision[3:]))

    def _read_packed(self, path, bits):
        meta = _json(path)
        tensors = meta.get("tensors") if isinstance(meta, dict) else None
        if not isinstance(tensors, dict) or not tensors:
            raise ValueError(f"{path}: expected a nonempty tensors object")
        for name, entry in tensors.items():
            try:
                shape = tuple(entry["shape"])
                cols, group, tensor_bits = entry["cols"], entry["group"], entry["bits"]
                if (type(cols) is not int or type(group) is not int or type(entry["bits"]) is not int or
                        tensor_bits not in ((2, 4) if bits == 2 else (bits,)) or
                        len(shape) < 2 or any(type(d) is not int or d <= 0 for d in shape)
                        or cols != math.prod(shape[1:]) or group <= 0 or (bits != 2 and cols % group)):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{path}: invalid {bits}-bit metadata for tensor {name}") from None
            if name in self.items:
                raise ValueError(f"{path}: tensor {name} is both packed and dense")
            n_groups = (cols + group - 1) // group
            padded = n_groups * group
            components = [
                ("q", ("U8", (shape[0], (padded * tensor_bits + 7) // 8))),
                ("scale", ("F16", (shape[0], n_groups))),
            ]
            if bits == 2:
                book = entry.get("codebook")
                if (group != 128 or not isinstance(book, list) or len(book) != 1 << tensor_bits or
                        hashlib.sha256(struct.pack(f"<{len(book)}f", *book)).hexdigest()
                        != _SOURCE_CODEBOOKS[tensor_bits]):
                    raise ValueError(f"{path}: unsupported publisher codebook for {name}")
                self.codebooks[name] = np.asarray(book, dtype="<f4")
            else:
                components.append(("zero", ("F16", (shape[0], n_groups))))
            for suffix, spec in components:
                component = f"{name}.{suffix}"
                if self.items.get(component, ())[:2] != spec:
                    raise ValueError(f"{path}: tensor {component} must have dtype {spec[0]} and shape {spec[1]}")
                self.parts.add(component)
            self.packed[name] = (shape, cols, group, tensor_bits)
        if any(info[0] == "U8" and name not in self.parts for name, info in self.items.items()):
            raise ValueError(f"{path}: weight file has packed tensors without metadata")

    def has(self, name: str) -> bool:
        return name in self.packed or name in self.items

    def shape(self, name: str) -> tuple:
        return self.packed[name][0] if name in self.packed else self.items[name][1]

    def names(self):
        return self.packed.keys() | (self.items.keys() - self.parts)

    def raw(self, name: str) -> np.ndarray:
        dt, shape, path, off, _ = self.items[name]
        dtype = np.uint8 if dt == "U8" else self._DT[dt]
        return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape if shape else (1,))

    def ggml_packed_type(self, name):
        meta = self.packed.get(name)
        if meta is None or len(meta[0]) != 2:
            return None
        if name in self.codebooks and meta[1] % meta[2]:
            return None
        if name in self.codebooks:
            return KASR_IQ2 if meta[3] == 2 else KASR_IQ4
        if meta[2] % _QK8_0:
            return None
        return KASR_Q4 if meta[3] == 4 else KASR_Q8

    @staticmethod
    def _rows(rows, cols):
        step = max(1, (1 << 20) // max(1, cols))
        for start in range(0, rows, step):
            yield slice(start, min(start + step, rows))

    def ggml_packed_chunks(self, name, kind):
        """Reblock packed publisher parameters without dequantizing matrices."""
        shape, cols, group, bits = self.packed[name]
        if kind != self.ggml_packed_type(name):
            raise ValueError(f"invalid packed storage {kind} for {name}")
        q, scale = (self.raw(f"{name}.{part}") for part in ("q", "scale"))
        if kind in (KASR_IQ2, KASR_IQ4):
            # Codebook blocks store the original group scale and MSB-first indices.
            width = group * bits // 8
            for rows in self._rows(shape[0], cols):
                s = np.ascontiguousarray(scale[rows], dtype="<f2")
                if not np.isfinite(s).all():
                    raise ValueError(f"{name}: non-finite codebook scales")
                blocks = np.empty((*s.shape, 2 + width), dtype=np.uint8)
                blocks[..., :2] = s.view(np.uint8).reshape(*s.shape, 2)
                blocks[..., 2:] = q[rows].reshape(*s.shape, width)
                yield blocks.tobytes()
            return

        zero = self.raw(f"{name}.zero")
        per_group = group // _QK8_0
        width = 16 if kind == KASR_Q4 else 32
        for rows in self._rows(shape[0], cols):
            s = np.ascontiguousarray(scale[rows], dtype="<f2")
            z = np.ascontiguousarray(zero[rows], dtype="<f2")
            if not np.isfinite(s).all() or not np.isfinite(z).all():
                raise ValueError(f"{name}: non-finite affine parameters")
            blocks = np.empty((*s.shape, per_group, 4 + width), dtype=np.uint8)
            blocks[..., :2] = s.view(np.uint8).reshape(*s.shape, 1, 2)
            # Keep the publisher's zero point. Converting it into a Q4_1 minimum
            # would round (-zero * scale) to FP16 and change the original affine values.
            blocks[..., 2:4] = z.view(np.uint8).reshape(*z.shape, 1, 2)
            if kind == KASR_Q4:
                values = q[rows].reshape(*blocks.shape[:-1], 16)
                codes = np.empty((*values.shape[:-1], 32), dtype=np.uint8)
                codes[..., ::2], codes[..., 1::2] = values >> 4, values & 15
                blocks[..., 4:] = codes[..., :16] | (codes[..., 16:] << 4)
            else:
                blocks[..., 4:] = q[rows].reshape(*blocks.shape[:-1], 32) ^ 128
            yield blocks.tobytes()

    def ggml_packed(self, name, kind):
        """Small-array convenience used by numerical fixtures."""
        return b"".join(self.ggml_packed_chunks(name, kind))

    def _unpacked_chunks(self, name: str):
        """Decode source values in bounded row batches for dense-only operators."""
        shape, cols, group, bits = self.packed[name]
        q, scale = (self.raw(f"{name}.{suffix}") for suffix in ("q", "scale"))
        book = self.codebooks.get(name)
        zero = None if book is not None else self.raw(f"{name}.zero")
        n_groups = (cols + group - 1) // group
        padded = n_groups * group
        for rows in self._rows(shape[0], padded):
            data = _unpack_codes(q[rows], bits, padded).reshape(-1, n_groups, group)
            if book is not None:
                values = book[data] * scale[rows, :, None].astype(np.float32)
                values = _inverse_wht(values, group)
            else:
                values = data.astype(np.float32)
                values -= zero[rows, :, None]
                values *= scale[rows, :, None]
            yield values.reshape(-1, padded)[:, :cols]

    def f32_chunks(self, name):
        if name in self.packed:
            yield from self._unpacked_chunks(name)
            return
        dt = self.items[name][0]
        data = self.raw(name).reshape(-1)
        for subset in self._rows(data.size, 1):
            part = data[subset]
            if dt == "BF16":
                yield (part.astype(np.uint32) << 16).view(np.float32)
            else:
                yield part.astype(np.float32)

    def dense_chunks(self, name, kind, rounding=None):
        if kind not in (BF16, F16, F32):
            raise ValueError(kind)
        if kind == BF16 and name not in self.packed and self.items[name][0] == "BF16":
            data = self.raw(name).reshape(-1)
            for subset in self._rows(data.size, 1):
                yield data[subset].tobytes()
            return
        for part in self.f32_chunks(name):
            if kind == BF16:
                result = _f32_to_bf16(part).astype("<u2", copy=False)
                if rounding is not None:
                    reconstructed = (result.astype(np.uint32) << 16).view(np.float32)
            else:
                result = part.astype("<f2" if kind == F16 else "<f4", copy=False)
                if rounding is not None:
                    reconstructed = result.astype(np.float32)
            if rounding is not None:
                if not np.isfinite(part).all() or not np.isfinite(reconstructed).all():
                    raise ValueError(f"{name}: dense conversion produced non-finite values")
                rounding["changed_elements"] += int(np.count_nonzero(reconstructed != part))
                rounding["max_abs_error"] = max(rounding["max_abs_error"], float(np.abs(reconstructed - part).max()))
            yield result.tobytes()


def _unique_dict(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def _unpack_codes(q, bits, cols):
    if bits == 8:
        return q
    count = 8 // bits
    unpacked = np.empty((q.shape[0], cols), dtype=np.uint8)
    for i in range(count):
        target = unpacked[:, i::count]
        target[:] = (q[:, :target.shape[1]] >> (8 - bits * (i + 1))) & ((1 << bits) - 1)
    return unpacked


def _inverse_wht(values, group):
    # Matches the publisher's normalized inverse Walsh-Hadamard transform.
    shape = values.shape
    width = 1
    while width < group:
        pairs = values.reshape(-1, 2, width)
        values = np.stack((pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), axis=1)
        width *= 2
    return values.reshape(shape) * np.float32(group ** -0.5)


def _f32_to_bf16(x: np.ndarray) -> np.ndarray:
    # round to nearest even, NaN kept quiet, as gguf-py and ggml do
    u = x.astype(np.float32).view(np.uint32)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + (0x7FFF + ((u >> 16) & 1))) >> 16).astype(np.uint16)
    return np.where(nan, ((u >> 16) | 64).astype(np.uint16), r)


# ------------------------------------------------------------------ GGUF writer
class _Writer:
    def __init__(self):
        self.kv: List[Tuple[str, int, object, Optional[int]]] = []
        self.tensors: List[Tuple[str, int, List[int], Callable[[], Iterable[bytes]], int]] = []
        self.sources = set()
        self.dense_fallbacks = []

    def add(self, key: str, vtype: int, value, sub: Optional[int] = None):
        self.kv.append((key, vtype, value, sub))

    def tensor(self, name: str, ttype: int, shape: Tuple[int, ...], data: Callable[[], Iterable[bytes]]):
        """shape in numpy order (outermost first); GGUF stores it innermost first."""
        ne = [int(d) for d in reversed(shape)]
        if not ne or len(ne) > 4 or any(d <= 0 for d in ne):
            raise ValueError(f"{name}: invalid GGUF shape {shape}")
        if any(entry[0] == name for entry in self.tensors):
            raise ValueError(f"{name}: duplicate GGUF tensor")
        n = math.prod(ne)
        if ttype == F32:
            nbytes = 4 * n
        elif ttype in (F16, BF16):
            nbytes = 2 * n
        elif ttype in _BLOCKS:
            block, size = _BLOCKS[ttype]
            if ne[0] % block:
                raise ValueError(f"{name}: row of {ne[0]} is not divisible by block size {block}")
            nbytes = n // block * size
        else:
            raise ValueError(ttype)
        self.tensors.append((name, ttype, ne, data, nbytes))

    def source_tensor(self, st: SafeTensors, dst, src, force=None, shape=None):
        if not st.has(src):
            raise ValueError(f"missing source tensor {src}")
        source_shape = st.shape(src)
        shape = shape or source_shape
        if math.prod(shape) != math.prod(source_shape):
            raise ValueError(f"{src}: incompatible reshape")
        self.sources.add(src)
        native = st.ggml_packed_type(src)
        if native is not None and force is None and shape == source_shape:
            self.tensor(dst, native, shape, lambda: st.ggml_packed_chunks(src, native))
            return

        if force is not None:
            kind = force
        elif len(source_shape) == 1 or src in st.packed:
            # Non-matrix packed weights which cannot use native blocks retain their
            # decoded F32 values unless the operator explicitly requires F16.
            kind = F32
        else:
            kind = {"F32": F32, "F16": F16, "BF16": BF16}[st.items[src][0]]
        rounding = None
        if src in st.packed or (kind == F16 and st.items[src][0] != "F16"):
            rounding = {"source": src, "tensor": dst, "stored_type": _TYPE_NAME[kind],
                        "elements": math.prod(shape), "changed_elements": 0, "max_abs_error": 0.0}
            self.dense_fallbacks.append(rounding)
        self.tensor(dst, kind, shape, lambda: st.dense_chunks(src, kind, rounding))

    def type_counts(self):
        return dict(sorted(Counter(_TYPE_NAME[entry[1]] for entry in self.tensors).items()))

    @staticmethod
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _value(self, vtype: int, value, sub) -> bytes:
        if vtype == STR:
            return self._str(value)
        if vtype == ARR:
            out = [struct.pack("<IQ", sub, len(value))]
            if sub == STR:
                out.extend(self._str(v) for v in value)
            else:
                fmt = {U8: "B", I8: "b", U32: "I", I32: "i", F32V: "f", BOOL: "?", U64: "Q", I64: "q", F64: "d"}[sub]
                out.append(struct.pack(f"<{len(value)}{fmt}", *value))
            return b"".join(out)
        fmt = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32V: "f", BOOL: "?", U64: "Q",
               I64: "q", F64: "d"}[vtype]
        return struct.pack("<" + fmt, value)

    def write(self, path: str):
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
            for key, vtype, value, sub in self.kv:
                f.write(self._str(key) + struct.pack("<I", vtype) + self._value(vtype, value, sub))
            offset = 0
            for name, ttype, ne, _, nbytes in self.tensors:
                f.write(self._str(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
                        + struct.pack("<IQ", ttype, offset))
                offset += (nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
            f.write(b"\0" * (-f.tell() % _ALIGN))
            for name, ttype, ne, data, nbytes in self.tensors:
                written = 0
                for part in data():
                    written += len(part)
                    if written > nbytes:
                        raise RuntimeError(f"{name}: wrote more than {nbytes} bytes")
                    f.write(part)
                if written != nbytes:
                    raise RuntimeError(f"{name}: {written} bytes, expected {nbytes}")
                f.write(b"\0" * (-nbytes % _ALIGN))
        os.replace(tmp, path)


# ------------------------------------------------------------------ model folder
def _json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_unique_dict)


def _configs(folder: str) -> Tuple[dict, dict, dict]:
    cfg = _json(os.path.join(folder, "config.json"))
    if cfg.get("model_type") != "kitten_asr":
        raise ValueError(f"{folder}: expected KittenASR model config")
    th = cfg.get("thinker_config", cfg)
    tc, ac = th.get("text_config"), th.get("audio_config")
    if not isinstance(tc, dict) or not isinstance(ac, dict):
        raise ValueError(f"{folder}/config.json has no thinker_config.text_config / audio_config")
    if ac.get("output_dim") != tc.get("hidden_size") or ac.get("activation_function") != "gelu":
        raise ValueError(f"{folder}: unsupported KittenASR audio projector configuration")
    preprocessor = _json(os.path.join(folder, "preprocessor_config.json"))
    expected = {"sampling_rate": 16000, "hop_length": 160, "n_fft": 400, "dither": 0.0,
                "padding_value": 0.0, "feature_size": ac["num_mel_bins"]}
    for key, value in expected.items():
        if preprocessor.get(key) != value:
            raise ValueError(f"{folder}: unsupported audio preprocessing value {key}={preprocessor.get(key)!r}")
    return cfg, tc, ac


def _vocab(folder: str, vocab_size: int):
    """tokens, token types and merges, as llama.cpp's converter makes them from the Hugging Face tokenizer."""
    tj = _json(os.path.join(folder, "tokenizer.json"))
    model = tj["model"]
    if model.get("type") != "BPE":
        raise ValueError("expected a byte-level BPE tokenizer")
    vocab = dict(model["vocab"])
    added = {t["content"]: t for t in tj.get("added_tokens", [])}
    for content, t in added.items():
        vocab[content] = t["id"]
    reverse = {i: s for s, i in vocab.items()}
    if max(reverse) >= vocab_size:
        raise ValueError(f"token id {max(reverse)} is outside the vocabulary ({vocab_size})")
    tokens, types = [], []
    for i in range(vocab_size):
        tok = reverse.get(i)
        if tok is None:
            tokens.append(f"[PAD{i}]")
            types.append(_UNUSED)
        elif tok in added:
            special = added[tok].get("special", False) or (tok.startswith("<|") and tok.endswith("|>"))
            if not special:
                tok = tok.replace("▁", " ")
            tokens.append(tok)
            types.append(_CONTROL if special else _USER_DEFINED)
        else:
            tokens.append(tok)
            types.append(_NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", [])]
    return tokens, types, merges, vocab


def _token_id(vocab: dict, value) -> Optional[int]:
    if isinstance(value, dict):
        value = value.get("content")
    return vocab.get(value) if isinstance(value, str) else None


_TEXT_NAMES = {
    "input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}


def _identity(w, name, precision, revision):
    w.add("general.name", STR, name)
    w.add("kitten_asr.source_precision", STR, precision)
    w.add("kitten_asr.source_revision", STR, revision)
    if precision == "bf16":
        w.add("general.file_type", U32, 32)  # LLAMA_FTYPE_MOSTLY_BF16
    else:
        # Custom packed types have no standard llama_ftype. The tensor type IDs
        # and pack manifest are authoritative instead of a misleading file_type.
        w.add("kitten_asr.packed_layout_version", U32, 2)
    w.add("general.quantization_version", U32, 2)


def convert_decoder(folder, out, name, st, precision, revision):
    """Convert the text decoder and tokenizer without requantizing publisher weights."""
    _, tc, _ = _configs(folder)
    tcfg = _json(os.path.join(folder, "tokenizer_config.json"))
    n_layer = int(tc["num_hidden_layers"])
    head_dim = int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"])
    vocab_size = int(tc.get("vocab_size"))
    rope = tc.get("rope_scaling") or tc.get("rope_parameters") or {}
    sections = list(rope.get("mrope_section") or [])
    if not sections:
        raise ValueError(f"{folder}: text_config.rope_scaling.mrope_section is missing")
    sections = (sections + [0, 0, 0, 0])[:4]
    arch = "qwen3vl"

    w = _Writer()
    w.add("general.architecture", STR, arch)
    w.add("general.type", STR, "model")
    _identity(w, name, precision, revision)
    w.add(f"{arch}.block_count", U32, n_layer)
    w.add(f"{arch}.context_length", U32, int(tc["max_position_embeddings"]))
    w.add(f"{arch}.embedding_length", U32, int(tc["hidden_size"]))
    w.add(f"{arch}.feed_forward_length", U32, int(tc["intermediate_size"]))
    w.add(f"{arch}.attention.head_count", U32, int(tc["num_attention_heads"]))
    w.add(f"{arch}.attention.head_count_kv", U32, int(tc["num_key_value_heads"]))
    w.add(f"{arch}.rope.dimension_sections", ARR, sections, I32)
    w.add(f"{arch}.rope.freq_base", F32V, float(rope.get("rope_theta", tc.get("rope_theta", 10000.0))))
    w.add(f"{arch}.attention.layer_norm_rms_epsilon", F32V, float(tc["rms_norm_eps"]))
    w.add(f"{arch}.attention.key_length", U32, head_dim)
    w.add(f"{arch}.attention.value_length", U32, head_dim)
    w.add(f"{arch}.n_deepstack_layers", U32, 0)

    tokens, types, merges, vocab = _vocab(folder, vocab_size)
    w.add("tokenizer.ggml.model", STR, "gpt2")
    w.add("tokenizer.ggml.pre", STR, "qwen2")
    w.add("tokenizer.ggml.tokens", ARR, tokens, STR)
    w.add("tokenizer.ggml.token_type", ARR, types, I32)
    w.add("tokenizer.ggml.merges", ARR, merges, STR)
    im_end = vocab.get("<|im_end|>")
    if im_end is None:
        raise ValueError(f"{folder}: the tokenizer has no <|im_end|> token")
    w.add("tokenizer.ggml.eos_token_id", U32, im_end)
    pad = _token_id(vocab, tcfg.get("pad_token"))
    if pad is not None:
        w.add("tokenizer.ggml.padding_token_id", U32, pad)
    w.add("tokenizer.ggml.bos_token_id", U32, im_end)
    if "add_bos_token" in tcfg:
        w.add("tokenizer.ggml.add_bos_token", BOOL, bool(tcfg["add_bos_token"]))
    if "add_eos_token" in tcfg:
        w.add("tokenizer.ggml.add_eos_token", BOOL, bool(tcfg["add_eos_token"]))
    if "clean_up_tokenization_spaces" in tcfg:
        w.add("tokenizer.ggml.clean_spaces", BOOL, bool(tcfg["clean_up_tokenization_spaces"]))
    norm = (_json(os.path.join(folder, "tokenizer.json")).get("normalizer") or {}).get("type")
    if norm == "NFC":
        w.add("tokenizer.ggml.normalizer.nfc", BOOL, True)
    template_file = Path(folder) / "chat_template.jinja"
    template = template_file.read_text(encoding="utf-8") if template_file.exists() else tcfg.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ValueError(f"{folder}: missing publisher chat template")
    w.add("tokenizer.chat_template", STR, template)

    T = "thinker.model."
    def put(dst, src):
        w.source_tensor(st, dst, src)

    put("token_embd.weight", T + "embed_tokens.weight")
    for i in range(n_layer):
        for hf, gg in _TEXT_NAMES.items():
            put(f"blk.{i}.{gg}.weight", f"{T}layers.{i}.{hf}.weight")
    put("output_norm.weight", T + "norm.weight")
    for head in ("thinker.lm_head.weight", "lm_head.weight"):
        if st.has(head):
            put("output.weight", head)
            break
    else:
        if not tc.get("tie_word_embeddings", False):
            raise ValueError(f"{folder}: untied decoder is missing the language-model head")
    _sort_like_llama(w)
    w.write(str(out))
    return w


def _sort_like_llama(w: _Writer):
    # llama.cpp's converter writes token_embd, the blocks in order, then output_norm and output; keep that order
    def key(t):
        name = t[0]
        if name.startswith("blk."):
            return (1, int(name.split(".")[1]))
        return (0 if name == "token_embd.weight" else 2, 0)
    w.tensors.sort(key=key)


def _sinusoids(length: int, channels: int) -> np.ndarray:
    # SinusoidsPositionEmbedding, in float32 as llama.cpp's converter computes it
    inc = np.float32(np.log(10000) / (channels // 2 - 1))
    inv = np.exp(-inc * np.arange(channels // 2, dtype=np.float32)).astype(np.float32)
    t = np.arange(length, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(t), np.cos(t)], axis=1).astype(np.float32)


def convert_encoder(folder, out, name, st, precision, revision):
    """Convert the audio encoder and projector, using dense storage only for operations which require it."""
    _, tc, ac = _configs(folder)
    d = int(ac["d_model"])
    n_layer = int(ac["encoder_layers"])
    w = _Writer()
    w.add("general.architecture", STR, "clip")
    w.add("general.type", STR, "mmproj")
    _identity(w, name, precision, revision)
    w.add("clip.has_audio_encoder", BOOL, True)
    w.add("clip.audio.projection_dim", U32, int(tc["hidden_size"]))
    w.add("clip.audio.embedding_length", U32, d)
    w.add("clip.audio.feed_forward_length", U32, int(ac["encoder_ffn_dim"]))
    w.add("clip.audio.block_count", U32, n_layer)
    w.add("clip.audio.attention.head_count", U32, int(ac["encoder_attention_heads"]))
    w.add("clip.audio.num_mel_bins", U32, int(ac["num_mel_bins"]))
    w.add("clip.audio.attention.layer_norm_epsilon", F32V, float(ac.get("layer_norm_eps", 1e-5)))
    w.add("clip.audio.projector_type", STR, "qwen3a")

    A = "thinker.audio_tower."

    def put(dst, src, force=None, shape=None):
        w.source_tensor(st, dst, src, force, shape)

    pos = _sinusoids(int(ac["max_source_positions"]), d)  # generated as in the reference architecture
    w.tensor("a.position_embd.weight", F32, pos.shape, lambda: (pos.astype("<f4", copy=False).tobytes(),))
    for i in (1, 2, 3):
        put(f"a.conv2d.{i}.weight", f"{A}conv2d{i}.weight", force=F16)
        c = st.shape(f"{A}conv2d{i}.bias")[0]
        put(f"a.conv2d.{i}.bias", f"{A}conv2d{i}.bias", shape=(c, 1, 1))
    # conv_out is a matrix multiplication in qwen3a, so it can retain packed weights.
    put("a.conv_out.weight", f"{A}conv_out.weight", force=F16 if precision == "bf16" else None)
    if st.has(f"{A}conv_out.bias"):
        put("a.conv_out.bias", f"{A}conv_out.bias")
    for i in range(n_layer):
        L = f"{A}layers.{i}."
        for hf, gg in (("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
                       ("self_attn.out_proj", "attn_out"), ("self_attn_layer_norm", "ln1"),
                       ("final_layer_norm", "ln2"), ("fc1", "ffn_up"), ("fc2", "ffn_down")):
            for part in ("weight", "bias"):
                if part == "weight" or st.has(f"{L}{hf}.{part}"):
                    put(f"a.blk.{i}.{gg}.{part}", f"{L}{hf}.{part}")
    for part in ("weight", "bias"):
        put(f"a.post_ln.{part}", f"{A}ln_post.{part}")
        put(f"mm.a.mlp.1.{part}", f"{A}proj1.{part}")
        put(f"mm.a.mlp.2.{part}", f"{A}proj2.{part}")
    w.write(str(out))
    return w


def describe(path: str) -> dict:
    """Read only the GGUF header, validating format, lengths and tensor declarations."""
    sizes = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32V: "f", BOOL: "?", U64: "Q", I64: "q",
             F64: "d"}
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size

        def read(n):
            if n > size - stream.tell():
                raise ValueError(f"{path}: truncated GGUF header")
            return stream.read(n)

        def unpack(fmt):
            fmt = "<" + fmt
            return struct.unpack(fmt, read(struct.calcsize(fmt)))

        def string():
            n, = unpack("Q")
            return read(n).decode("utf-8")

        def value(t):
            if t == STR:
                return string()
            if t == ARR:
                sub, n = unpack("IQ")
                if sub == STR:
                    # Token arrays contain many strings; retain only their length.
                    for _ in range(n):
                        length, = unpack("Q")
                        if length > size - stream.tell():
                            raise ValueError(f"{path}: truncated string array")
                        stream.seek(length, os.SEEK_CUR)
                else:
                    count = n * struct.calcsize(sizes[sub])
                    if count > size - stream.tell():
                        raise ValueError(f"{path}: truncated metadata array")
                    stream.seek(count, os.SEEK_CUR)
                return {"type": sub, "n": n}
            return unpack(sizes[t])[0]

        if read(4) != b"GGUF":
            raise ValueError(f"{path}: invalid GGUF magic")
        version, nt, nkv = unpack("IQQ")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        kv = {}
        for _ in range(nkv):
            key = string()
            t, = unpack("I")
            if key in kv:
                raise ValueError(f"{path}: duplicate GGUF metadata key {key}")
            kv[key] = (t, value(t))
        tensors = []
        for _ in range(nt):
            name = string()
            nd, = unpack("I")
            if not 1 <= nd <= 4:
                raise ValueError(f"{path}: invalid dimension count {nd}")
            ne = list(unpack(f"{nd}Q"))
            t, off = unpack("IQ")
            tensors.append((name, t, ne, off))
        offset = stream.tell()
    return {"kv": kv, "tensors": tensors, "data_start": offset + (-offset % _ALIGN)}


def validate_gguf(path, writer):
    header = describe(path)
    offset = 0
    expected = []
    for name, ttype, ne, _, nbytes in writer.tensors:
        expected.append((name, ttype, ne, offset))
        offset += (nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
    if header["tensors"] != expected or Path(path).stat().st_size != header["data_start"] + offset:
        raise ValueError(f"{path}: written GGUF tensor inventory or data size mismatch")


def _hash_file(path):
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1()
    size = path.stat().st_size
    git_blob.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha256.update(chunk)
            git_blob.update(chunk)
    return {"bytes": size, "sha256": sha256.hexdigest(), "git_blob": git_blob.hexdigest()}


def verify_snapshot(snapshot: Path, inventory, repo, precision):
    entries = [model for model in inventory["models"] if model["repo"] == repo]
    if len(entries) != 1 or precision not in entries[0]["variants"]:
        raise ValueError(f"inventory does not pin {repo}:{precision}")
    model = entries[0]
    if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
        raise ValueError("source inventory requires immutable git revision")
    files = model["source_files"]
    required = {"config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                model["variants"][precision]["source_file"]}
    if precision in _PUBLISHED:
        required.add(f"{precision}/quant_meta.json")
    else:
        required.update(name for name in files if re.fullmatch(r"model[^/]*\.safetensors(?:\.index\.json)?", name))
        present = {path.name for path in snapshot.glob("model*.safetensors")}
        if present != {name for name in required if name.endswith(".safetensors")}:
            raise ValueError("local snapshot has missing or extra BF16 weight files")
    if "chat_template.jinja" in files:
        required.add("chat_template.jinja")
    verified = {}
    for name in sorted(required):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name not in files:
            raise ValueError(f"source item {name!r} is absent from the pinned file inventory")
        expected = files[name]
        actual = _hash_file(snapshot / relative)
        digest = "sha256" if expected.get("sha256") else "git_blob"
        if actual["bytes"] != expected["bytes"] or actual[digest] != expected[digest]:
            raise ValueError(f"source item {name!r} does not match revision {model['revision']}")
        verified[name] = {"bytes": actual["bytes"], "sha256": actual["sha256"]}
    return model, verified


def convert_pack(snapshot: Path, destination: Path, inventory, repo, precision, converter_revision):
    """Build, structurally validate and atomically stage the two GGUF files and manifest."""
    if not re.fullmatch(r"[0-9a-f]{40}", converter_revision):
        raise ValueError("converter revision must be a complete git commit SHA")
    if repo not in ("KittenML/kitten-asr-tiny", "KittenML/kitten-asr-small-enhanced",
                    "KittenML/kitten-asr-medium-enhanced"):
        raise ValueError(f"unsupported public KittenASR repository {repo!r}")
    model, sources = verify_snapshot(snapshot, inventory, repo, precision)
    checkpoint = {"model": repo, "revision": model["revision"],
                  "quantization": "none" if precision == "bf16" else precision}
    script_sha = _hash_file(Path(__file__))["sha256"]
    if destination.exists():
        existing = _json(destination / "manifest.json")
        if (existing.get("format") != "kitten-asr-gguf-v1" or existing.get("checkpoint") != checkpoint or
                existing.get("source_files") != sources or
                existing.get("converter", {}).get("revision") != converter_revision or
                existing.get("converter", {}).get("sha256") != script_sha or
                set(existing.get("files", {})) != {"decoder.gguf", "encoder.gguf"}):
            raise FileExistsError(f"{destination}: existing output has different provenance")
        for name, digest in existing["files"].items():
            if _hash_file(destination / name)["sha256"] != digest:
                raise ValueError(f"{destination / name}: cached output digest mismatch")
            describe(destination / name)
        return existing

    st = SafeTensors(str(snapshot), None if precision == "bf16" else precision)
    params = sum(math.prod(st.shape(name)) for name in st.names())
    if params != model["parameter_count"]:
        raise ValueError(f"source contains {params} parameters, expected {model['parameter_count']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}-"))
    try:
        name = repo.rsplit("/", 1)[1]
        decoder = convert_decoder(str(snapshot), staging / "decoder.gguf", name, st, precision, model["revision"])
        encoder = convert_encoder(str(snapshot), staging / "encoder.gguf", name, st, precision, model["revision"])
        if decoder.sources & encoder.sources:
            raise ValueError("decoder and encoder both consumed the same source tensor")
        unmapped = st.names() - (decoder.sources | encoder.sources)
        if unmapped:
            raise ValueError(f"unmapped publisher tensors: {', '.join(sorted(unmapped))}")
        validate_gguf(staging / "decoder.gguf", decoder)
        validate_gguf(staging / "encoder.gguf", encoder)
        packed_types = sorted({entry[1] for w in (decoder, encoder) for entry in w.tensors
                               if entry[1] in (KASR_Q4, KASR_Q8, KASR_IQ2, KASR_IQ4)})
        if precision != "bf16" and not packed_types:
            raise ValueError("published quantized pack contains no native packed tensors")
        manifest = {
            "format": "kitten-asr-gguf-v1",
            "checkpoint": checkpoint,
            "converter": {"revision": converter_revision, "version": CONVERTER_VERSION, "sha256": script_sha,
                          "packed": bool(packed_types), "packed_types": packed_types,
                          "tensor_types": {"decoder": decoder.type_counts(), "encoder": encoder.type_counts()},
                          "dense_fallbacks": decoder.dense_fallbacks + encoder.dense_fallbacks},
            "source_files": sources,
            "source_parameter_count": params,
            "files": {name: _hash_file(staging / name)["sha256"] for name in ("decoder.gguf", "encoder.gguf")},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # A directory rename leaves no partially written pack visible to the loader.
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="complete pinned publisher source snapshot")
    parser.add_argument("--inventory", type=Path, required=True, help="immutable source file inventory from Hugging Face")
    parser.add_argument("--model", required=True, help="public KittenML source repo ID")
    parser.add_argument("--precision", choices=("bf16", *_PUBLISHED), required=True)
    parser.add_argument("--converter-revision", required=True, help="git commit SHA containing this converter")
    parser.add_argument("--output", type=Path, required=True, help="new staging directory for the GGUF pack")
    args = parser.parse_args()
    manifest = convert_pack(args.snapshot, args.output, _json(args.inventory), args.model,
                            args.precision, args.converter_revision)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
