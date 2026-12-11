#!/usr/bin/env python3
"""Re-point a rewritten encoder's external-data tensors at the vendor's own per-tensor files (tools venv).

The vendor encoder stores each initializer in its own raw file under assets/. Graph rewrites
(make_ptable.py, make_nowhere.py) save every tensor again into one new <model>.data file, which would
ship the 2.4 GB of weights twice. This tool writes <assets>/<out_name>: every initializer whose name,
dtype, dims and BYTES equal a vendor initializer references the vendor file (same directory, so no
path leaves the model directory); every other tensor (P tables, offsets) goes into one new file
<out_name>.extra. Byte equality is checked tensor by tensor, never assumed.

  python relink_external.py --vendor assets/encoder.onnx --model vc_pack/encoder_vc.onnx --out-name mm_encoder.onnx
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto
from onnx.external_data_helper import uses_external_data


def ext(t):
    return {e.key: e.value for e in t.external_data}


def read_bytes(base: Path, t):
    if uses_external_data(t):
        e = ext(t)
        with open(base / e["location"], "rb") as f:
            f.seek(int(e.get("offset", 0)))
            n = int(e["length"]) if "length" in e else -1
            return f.read(n) if n >= 0 else f.read()
    return t.raw_data if t.raw_data else None


def tensors(g):
    out = {i.name: i for i in g.initializer}
    for n in g.node:  # Constant nodes with external data
        if n.op_type == "Constant":
            for at in n.attribute:
                if at.name == "value" and at.t is not None:
                    out.setdefault("const::" + n.output[0], at.t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-name", required=True)
    a = ap.parse_args()
    vdir, mdir = a.vendor.parent, a.model.parent
    vm = onnx.load(str(a.vendor), load_external_data=False)
    mm = onnx.load(str(a.model), load_external_data=False)
    vt = {}
    for t in tensors(vm.graph).values():
        vt.setdefault((t.data_type, tuple(t.dims)), []).append(t)
    vbytes = {}
    extra_path = vdir / (a.out_name + ".extra")
    extra = open(extra_path, "wb")
    stats = {"linked": 0, "extra": 0, "inline": 0, "extra_bytes": 0, "linked_bytes": 0}
    for name, t in tensors(mm.graph).items():
        if not uses_external_data(t):
            stats["inline"] += 1
            continue
        data = read_bytes(mdir, t)
        hit = None
        cands = vt.get((t.data_type, tuple(t.dims)), [])
        same_name = [c for c in cands if c.name == t.name]
        for c in same_name + [c for c in cands if c.name != t.name]:
            key = id(c)
            if key not in vbytes:
                vbytes[key] = read_bytes(vdir, c)
            if vbytes[key] == data:
                hit = c
                break
        del t.external_data[:]
        if hit is not None and uses_external_data(hit):
            for k, v in ext(hit).items():
                e = t.external_data.add(); e.key = k; e.value = v
            stats["linked"] += 1; stats["linked_bytes"] += len(data)
        else:
            off = extra.tell()
            pad = (-off) % 4096  # page-aligned so ORT can map it
            extra.write(b"\0" * pad); off += pad
            extra.write(data)
            for k, v in (("location", extra_path.name), ("offset", str(off)), ("length", str(len(data)))):
                e = t.external_data.add(); e.key = k; e.value = v
            stats["extra"] += 1; stats["extra_bytes"] += len(data)
        t.data_location = TensorProto.EXTERNAL
    extra.close()
    onnx.save(mm, str(vdir / a.out_name))
    stats["written"] = str(vdir / a.out_name)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
