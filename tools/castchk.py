#!/usr/bin/env python3
"""castchk.py GGUF SOURCE... : each F32 / BF16 / F16 tensor of the GGUF must be bit-equal to a publisher tensor
(SOURCE: safetensors, shard .index.json, or .pth/.pt) cast to that type (round to nearest even; F32 and BF16 sources widen
exactly). Quantised tensors are counted, not compared. Tensors are matched by their bytes, so a permuted or transposed
tensor shows up as unmatched."""
import glob, hashlib, json, os, sys, numpy as np, torch
from safetensors import safe_open
from gguf import GGUFReader
def blob(x):
    x = x.contiguous().reshape(-1)
    return hashlib.sha256((x.view(torch.int16) if x.dtype in (torch.bfloat16, torch.float16) else x).numpy().tobytes()).hexdigest()
paths = []
for s in sys.argv[2:]:
    if s.endswith(".index.json"):
        d = os.path.dirname(s); paths += sorted({os.path.join(d, f) for f in json.load(open(s))["weight_map"].values()})
    else: paths.append(s)
def tensors():
    for p in paths:
        if p.endswith(".safetensors"):
            with safe_open(p, "pt") as h:
                for k in h.keys(): yield h.get_tensor(k)
        else:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            sd = sd.get("state_dict", sd.get("model_state_dict", sd)) if isinstance(sd, dict) else sd
            for v in sd.values():
                if torch.is_tensor(v): yield v
r = GGUFReader(sys.argv[1])
need = {t.tensor_type.name for t in r.tensors} & {"F32", "BF16", "F16"}
cast = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
H = {k: set() for k in need}
for x in tensors():
    if x.is_floating_point():
        for k in need: H[k].add(blob(x.to(cast[k])))
res = {}; bad = []
for t in r.tensors:
    ty = t.tensor_type.name
    c = res.setdefault(ty, [0, 0])
    c[0] += 1
    if ty not in need: continue
    a = torch.from_numpy(np.ascontiguousarray(np.asarray(t.data)))
    a = a.view(cast[ty]) if ty in ("BF16", "F16") else a
    hit = blob(a) in H[ty]; c[1] += hit
    if not hit: bad.append(t.name)
print(json.dumps({"gguf": os.path.basename(sys.argv[1]), "per_type_[count,bit_equal_to_cast_of_publisher]": res, "unmatched_examples": bad[:5], "unmatched": len(bad)}))
