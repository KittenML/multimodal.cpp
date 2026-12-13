"""Add the publisher's Perth watermark encoder to the Chatterbox Turbo GGUF (asset preparation, not the serving path).

Copies every key and tensor of the source GGUF unchanged (the audio.cpp loader reads the same names as before) and
appends perth.c<i>_w [Co][K][Ci] F32, perth.c<i>_b [Co] F32, perth.c<i>_g int32 [K, Ci, Co, stride, pad, dil] and the
JSON string key multimodal.perth, the layout models/turbo/gguf_read.h reads. Weights: resemble-perth
PerthImplicitWatermarker (the watermarker ChatterboxTurboTTS.generate applies), same export as
models/turbo/cpu/tools/make_pack.py.

A SOURCE that already has Perth tensors under the legacy voicecpp.perth key is migrated instead: only that key is
renamed, the tensor data is copied byte for byte and SOURCE is left as it is.

Rollback: releases before multimodal.perth do not read the new key. Record SOURCE's sha256 before migrating, then roll
back by restoring that verified SOURCE pack together with the previous binary, never only one of the two.

usage: python turbo_gguf_perth.py SOURCE.gguf OUT.gguf [--perth-gguf PERTH.gguf]
       python turbo_gguf_perth.py --perth-only PERTH.gguf
--perth-only writes just the Perth tensors and key (needs resemble-perth); --perth-gguf takes them from such a file
(or from any Perth-augmented GGUF) instead of importing resemble-perth, so hosts without torch can build the pack.
"""
import json
import math
import os
import shutil
import struct
import sys
import uuid

import gguf
import numpy as np


def perth_tensors():
    import perth
    wm = perth.PerthImplicitWatermarker()
    pn = wm.perth_net
    hp = pn.hp
    layers = list(pn.encoder.layers)
    tensors = {}
    for i, layer in enumerate(layers):
        conv = layer.conv
        w = conv.weight.detach().float().cpu().numpy()                       # [Co][Ci][K]
        tensors[f"perth.c{i}_w"] = np.ascontiguousarray(w.transpose(0, 2, 1))  # [Co][K][Ci]
        tensors[f"perth.c{i}_b"] = conv.bias.detach().float().cpu().numpy().copy()
        pad = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        tensors[f"perth.c{i}_g"] = np.array([conv.kernel_size[0], conv.in_channels, conv.out_channels,
                                             conv.stride[0], pad, conv.dilation[0]], np.int32)
    meta = {"sample_rate": hp.sample_rate, "n_fft": hp.n_fft, "hop": hp.hop_size, "win": hp.window_size,
            "window": hp.window_fn, "mag_min": hp.stft_magnitude_min, "subband": pn.subband, "headroom_db": 15,
            "acts": [bool(layer.act) for layer in layers], "mask_p": 0.05, "leaky_slope": 0.01,
            "source": "resemble-perth PerthImplicitWatermarker"}
    return tensors, meta


def perth_from_gguf(path):
    r = gguf.GGUFReader(path)
    meta = json.loads((r.fields.get("multimodal.perth") or r.fields["voicecpp.perth"]).contents())
    tensors = {t.name: np.array(t.data).reshape([int(d) for d in reversed(t.shape)]) for t in r.tensors if t.name.startswith("perth.")}
    if not tensors:
        raise SystemExit(f"{path} has no Perth tensors")
    return tensors, meta


def perth_only(out):
    tensors, meta = perth_tensors()
    writer = gguf.GGUFWriter(out, arch="perth")
    writer.add_string("multimodal.perth", json.dumps(meta))
    for name, array in tensors.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ggml type id: (elements per block, bytes per block), as in gguf-py's GGML_QUANT_SIZES. Unlisted ids are refused.
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 40),
          10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
          16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
          23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
          34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36)}


# What models/turbo/gguf_read.h reads. The plugin hands a pack with any other type to the GGML graph route.
HAND_TUNED_TYPES = {0, 1, 8, 26}


def check_perth(meta, tensors, geometry):
    """The PerthImplicitWatermarker encoder every reader can run, or ValueError.

    tensors: name -> (GGUF dims, type) of the perth.* tensors; geometry(name) -> the six int32 of a perth.c<i>_g.
    Seven same-length convolutions, LeakyReLU on all but the last (models/turbo/cuda/perth.cu fixes both)."""
    if meta["acts"] != [True] * 6 + [False]:
        raise ValueError("acts must be six true and one false")
    if set(tensors) != {f"perth.c{i}_{p}" for i in range(7) for p in "wbg"}:
        raise ValueError("expected exactly perth.c0..c6 _w, _b and _g")
    channels = subband = meta.get("subband", 128)
    for i in range(7):
        name = f"perth.c{i}"
        if tensors[name + "_g"] != ([6], 26):
            raise ValueError(f"{name}_g must be six I32")
        k, ci, co, stride, pad, dil = geometry(name + "_g")
        if k < 1 or k % 2 == 0 or co < 1 or ci != channels or stride != 1 or dil != 1 or pad != k // 2:
            raise ValueError(f"{name}_g has unsupported geometry")
        if tensors[name + "_w"] != ([ci, k, co], 0) or tensors[name + "_b"] != ([co], 0):
            raise ValueError(f"{name}_w / _b must be F32 [Co][K][Ci] / [Co]")
        channels = co
    if channels != subband:
        raise ValueError("the last convolution must return to the subband width")


def audiocpp_arrays(kv, order):
    """The audiocpp arrays as models/turbo/gguf_read.h reads them: names are the logical names; ranks and shapes replace
    the ggml dims only when both are present, INT32 / INT64, with one rank per tensor."""
    names, ranks, shapes = (value if kind == 9 else None for kind, value in
                            (kv.get(f"audiocpp.tensor_{n}".encode(), (None, None)) for n in ("names", "ranks", "shapes")))
    if not (names or ranks or shapes):
        return  # a --perth-only file
    count = len(order)
    if not names or struct.unpack_from("<IQ", names) != (8, count):
        raise ValueError("audiocpp.tensor_names does not name every tensor")
    exact = bool(ranks and shapes) and struct.unpack_from("<IQ", ranks) == (5, count) and \
        struct.unpack_from("<I", shapes)[0] == 11
    if exact:
        ranks = struct.unpack_from(f"<{count}i", ranks, 12)
        shapes = struct.unpack_from(f"<{struct.unpack_from('<Q', shapes, 4)[0]}q", shapes, 12)
        if min(ranks, default=0) < 0 or sum(ranks) > len(shapes):
            raise ValueError("audiocpp.tensor_shapes is shorter than the ranks")
    at, cursor = 12, 0
    for i, (name, dims) in enumerate(order):
        length = struct.unpack_from("<Q", names, at)[0]
        logical = names[at + 8:at + 8 + length].decode()
        at += 8 + length
        rank = ranks[i] if exact else 0
        if name.startswith("perth.") and (logical != name or exact and list(shapes[cursor:cursor + rank]) != dims[::-1]):
            raise ValueError(f"audiocpp name or shape of {name} does not match the tensor")
        cursor += rank


def migrate(source, out):
    """Rename voicecpp.perth to multimodal.perth (dropping it if both exist). Standard library only."""
    if os.path.exists(out) and os.path.samefile(source, out):
        raise SystemExit("OUT must differ from SOURCE: keep the source for rollback")
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    size = os.path.getsize(source)
    with open(source, "rb") as f:
        def take(n):
            if n > size - f.tell():
                raise SystemExit(f"{source} is truncated")
            return f.read(n)

        def num(fmt):
            return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

        def string():
            return take(num("<Q"))

        def skip(kind):
            if kind == 8:
                string()
            elif kind == 9:
                sub, n = num("<I"), num("<Q")
                if sub in sizes:
                    take(sizes[sub] * n)
                else:
                    for _ in range(n):
                        skip(sub)
            elif kind in sizes:
                take(sizes[kind])
            else:
                raise SystemExit(f"{source} has an unknown metadata type {kind}")

        if take(4) != b"GGUF" or num("<I") != 3:
            raise SystemExit(f"{source} is not a little-endian GGUF v3 file")
        n_tensors, n_kv = num("<Q"), num("<Q")
        kv, alignment = {}, 32
        for _ in range(n_kv):
            start = f.tell()
            key = string()
            kind = num("<I")
            value_at = f.tell()
            skip(kind)
            end = f.tell()
            f.seek(start)
            if key in kv:
                raise SystemExit(f"{source} repeats a metadata key")
            kv[key] = (kind, f.read(end - start)[value_at - start:])
            if key == b"general.alignment" and kind == 4:
                alignment = struct.unpack("<I", kv[key][1])[0] or 32
        if alignment & (alignment - 1):
            raise SystemExit(f"{source} has a bad general.alignment")
        infos_at, names, extents, perth, order, types = f.tell(), set(), [], {}, [], set()
        for _ in range(n_tensors):
            name = string().decode()
            if name in names:
                raise SystemExit(f"{source} repeats tensor {name}")
            names.add(name)
            dims = [num("<Q") for _ in range(num("<I"))]
            kind, offset = num("<I"), num("<Q")
            if kind not in BLOCKS:
                raise SystemExit(f"{source}: tensor {name} has unsupported type {kind}")
            block, width = BLOCKS[kind]
            if (dims[0] if dims else 1) % block or offset % alignment:
                raise SystemExit(f"{source}: tensor {name} has a bad shape or offset")
            extents.append((offset, offset + math.prod(dims) // block * width, name))
            order.append((name, dims))
            types.add(kind)
            if name.startswith("perth."):
                perth[name] = (dims, kind, offset)
        infos_end = f.tell()
        data_at = (infos_end + alignment - 1) // alignment * alignment
        previous = 0
        for offset, end, name in sorted(extents):
            if offset < previous:
                raise SystemExit(f"{source}: tensor {name} overlaps another")
            if data_at + end > size:
                raise SystemExit(f"{source} is truncated in tensor {name}")
            previous = end

        old, new = b"voicecpp.perth", b"multimodal.perth"
        if old not in kv:
            raise SystemExit(f"{source} has no voicecpp.perth key: nothing to migrate")
        kind, value = kv.get(new) or kv[old]

        def geometry(name):
            f.seek(data_at + perth[name][2])
            return struct.unpack("<6i", f.read(24))

        try:
            if kind != 8:
                raise ValueError("the metadata is not a string")
            check_perth(json.loads(value[8:]), {n: t[:2] for n, t in perth.items()}, geometry)
            audiocpp_arrays(kv, order)
        except (ValueError, KeyError, TypeError, struct.error) as error:
            raise SystemExit(f"{source} has bad Perth tensors or metadata: {error!r}")
        if new in kv:
            del kv[old]
        else:
            kv = {new if k == old else k: v for k, v in kv.items()}

        f.seek(infos_at)
        infos = f.read(infos_end - infos_at)
        partial = f"{out}.{uuid.uuid4().hex}.partial"  # never an existing file
        w = open(partial, "xb")
        try:
            with w:
                w.write(b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(kv)))
                for key, (kind, value) in kv.items():
                    w.write(struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value)
                w.write(infos)
                w.write(bytes(-w.tell() % alignment))
                f.seek(min(data_at, size))
                shutil.copyfileobj(f, w, 1 << 24)
            os.replace(partial, out)
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    print(json.dumps({"migrated": "voicecpp.perth -> multimodal.perth", "tensors": n_tensors, "out": str(out),
                      "ggml_graph_only_types": sorted(types - HAND_TUNED_TYPES)}))


def main(source, out, perth_gguf=None):
    if os.path.exists(out) and os.path.samefile(source, out):
        raise SystemExit("OUT must differ from SOURCE: keep the source for rollback")
    reader = gguf.GGUFReader(source)
    arch = reader.fields["general.architecture"].contents() if "general.architecture" in reader.fields else "chatterbox_turbo"
    names = {t.name for t in reader.tensors}
    if any(n.startswith("perth.") for n in names):
        if perth_gguf:
            raise SystemExit("source already has Perth tensors: run without --perth-gguf to migrate it")
        return migrate(source, out)
    extra, meta = perth_from_gguf(perth_gguf) if perth_gguf else perth_tensors()
    # audio.cpp keeps one logical name (and exact shape) per tensor index; the Perth tensors keep their own names.
    appended = {"audiocpp.tensor_names": list(extra),
                "audiocpp.tensor_ranks": [a.ndim for a in extra.values()],
                "audiocpp.tensor_shapes": [d for a in extra.values() for d in a.shape]}
    writer = gguf.GGUFWriter(out, arch=arch)
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name in appended:
            if field.name != "audiocpp.tensor_shapes" and len(value) != len(reader.tensors):
                raise SystemExit(f"{field.name} does not have one entry per tensor")
            value = list(value) + appended[field.name]
        writer.add_key_value(field.name, value, kind, sub_type=sub)
    writer.add_string("multimodal.perth", json.dumps(meta))
    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, array in extra.items():
        writer.add_tensor_info(name, array.shape, array.dtype, array.nbytes)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(t.data)
    for array in extra.values():
        writer.write_tensor_data(array)
    writer.close()
    print(json.dumps({"tensors": len(reader.tensors) + len(extra), "perth_layers": len(meta["acts"]), "out": out}))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--perth-only"]:
        perth_only(args[1])
    else:
        main(args[0], args[1], args[3] if args[2:3] == ["--perth-gguf"] else None)
