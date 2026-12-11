#!/usr/bin/env python3
"""Index the vendor IndicConformer tensors for the native phone encoder (tools venv: onnx, numpy).

Writes <assets>/vc_pack/vcn_index.txt and vc_pack/vcn_small.bin. Large tensors are NOT copied: the index
points at the vendor's own per-tensor files (assets/<file>, offset, length); inline tensors are written to
vcn_small.bin. Names follow the NeMo/PyTorch parameter names of the indic-hip spec
(models/indic/spec/fastconformer.py, onnx_encoder_state), with each tensor's ONNX layout kept:
  layout kn  = ONNX MatMul weight [in, out]
  layout raw = as stored (Conv weights [out, in, k...], biases, LayerNorm, pos_bias_u/v)
Also indexes the 24 precomputed linear_pos tables from assets/mm_encoder.onnx (make_ptable.py, rows
+1023..-1023) and writes the language-sliced CTC heads (ctc.<lang>.weight [257, 1024], ctc.<lang>.bias [257]) for
every language in language_masks.json into vcn_small.bin, plus vc_pack/vocab_<lang>.txt for each.
Also writes vc_pack/manifest.json (every file the backend reads: size + SHA-256; the plugin pins the
manifest's own SHA-256 via mm_model_desc.sha256 and its upstream revision via mm_model_desc.revision).
Index line: name<TAB>file<TAB>offset<TAB>length<TAB>layout<TAB>d0,d1,...
"""
import hashlib
import argparse, json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from onnx.external_data_helper import uses_external_data

ap = argparse.ArgumentParser()
ap.add_argument("--assets", type=Path, required=True)
ap.add_argument("--lang", default="all", help="'all' (every language in language_masks.json) or one code")
ap.add_argument("--revision", default="2a77d305038dfc502fd9464e7d028b90381976cb")
ap.add_argument("--no-manifest", action="store_true")
ap.add_argument("--public-nemo-ctc", action="store_true", help="Index an already exported public Hindi NeMo CTC pack")
a = ap.parse_args()
A = a.assets / "assets"
out_idx = a.assets / "vc_pack" / "vcn_index.txt"
small = open(a.assets / "vc_pack" / "vcn_small.bin", "wb")
lines = []


def ext(t):
    return {e.key: e.value for e in t.external_data}


def put_array(name, arr, layout):
    arr = np.ascontiguousarray(arr.astype(np.float32))
    off = small.tell(); pad = (-off) % 64; small.write(b"\0" * pad); off += pad
    small.write(arr.tobytes())
    lines.append(f"{name}\tsmall\t{off}\t{arr.nbytes}\t{layout}\t{','.join(map(str, arr.shape))}")


def put_tensor(name, t, layout):
    assert t.data_type == onnx.TensorProto.FLOAT, (name, t.data_type)
    if uses_external_data(t):
        e = ext(t)
        n = int(e["length"]) if "length" in e else int(np.prod(t.dims)) * 4
        assert n == int(np.prod(t.dims)) * 4, name
        lines.append(f"{name}\tassets/{e['location']}\t{int(e.get('offset', 0))}\t{n}\t{layout}\t{','.join(map(str, t.dims))}")
    else:
        put_array(name, numpy_helper.to_array(t), layout)


m = onnx.load(str(A / "encoder.onnx"), load_external_data=False)
g = m.graph
inits = {i.name: i for i in g.initializer}
seen = {}
for n in g.node:
    if not (n.name.startswith("/pre_encode") or n.name.startswith("/layers.")):
        continue
    for pos, name in enumerate(n.input):
        if name not in inits:
            continue
        t = inits[name]
        if not name.startswith("onnx::"):
            key, layout = name, "raw"
        else:
            base = ".".join(n.name.strip("/").split("/")[:-1])
            if n.op_type == "MatMul":
                key, layout = base + ".weight", "kn"
            elif n.op_type == "Conv":
                key, layout = base + (".weight" if pos == 1 else ".bias"), "raw"
            else:
                raise SystemExit(f"unexpected anonymous initializer {name} on {n.name}")
        if key in seen:
            assert seen[key] == name, f"conflicting tensors for {key}"
            continue
        seen[key] = name
        put_tensor(key, t, layout)

# linear_pos tables from the rewritten encoder (same order of layers by node name)
vm = onnx.load(str(A / "mm_encoder.onnx"), load_external_data=False)
for t in vm.graph.initializer:
    if t.name.startswith("mm_ptable_layers."):
        layer = int(t.name.split("mm_ptable_layers.")[1].split("_")[0])
        put_tensor(f"layers.{layer}.self_attn.ptable", t, "raw")

# CTC head restricted to the language columns
cm = onnx.load(str(A / "ctc_decoder.onnx"), load_external_data=True)
w = b = None
for t in cm.graph.initializer:
    x = numpy_helper.to_array(t)
    if x.ndim == 3:
        w = x[:, :, 0]
    elif x.ndim == 1:
        b = x
if a.public_nemo_ctc:
    if a.lang != "hi":
        raise ValueError("The public-checkpoint exporter supplies the Hindi CTC vocabulary")
    langs = ["hi"]
    public_mask = [int(line) for line in (a.assets / "vc_pack/mask_hi.txt").read_text().splitlines()]
    if len((a.assets / "vc_pack/vocab_hi.txt").read_text().splitlines()) != 257:
        raise ValueError("Expected 257 original Hindi vocabulary entries")
else:
    masks = json.loads((A / "language_masks.json").read_text())
    vocabs = json.loads((A / "vocab.json").read_text())
    langs = sorted(masks) if a.lang == "all" else [a.lang]


def esc(v):  # same escaping as models/indic/cpu/tools/prepare_pack.py (backslash, newline)
    return v.replace("\\", "\\\\").replace("\n", "\\n")


for lang in langs:
    cols = public_mask if a.public_nemo_ctc else [i for i, k in enumerate(masks[lang]) if k]
    assert len(cols) == 257 and cols[-1] == 5632, (lang, len(cols))
    put_array(f"ctc.{lang}.weight", w[cols], "raw")   # [257, 1024]
    put_array(f"ctc.{lang}.bias", b[cols], "raw")
    if not a.public_nemo_ctc:
        voc = vocabs[lang]
        assert len(voc) == 257, (lang, len(voc))
        (a.assets / "vc_pack" / f"vocab_{lang}.txt").write_text("".join(esc(v) + "\n" for v in voc))
# RNNT head: prediction network (embedding + 2-layer LSTM, ONNX gate order i,o,f,c), joint
# encoder/prediction projections and the per-language post nets, all inline initializers of the vendor graphs.
def inits_of(name):
    g = onnx.load(str(A / f"{name}.onnx"), load_external_data=True).graph
    return g, {t.name: numpy_helper.to_array(t) for t in g.initializer}


if not a.public_nemo_ctc:
    rg, ri = inits_of("rnnt_decoder")
    lstm_nodes = [n for n in rg.node if n.op_type == "LSTM"]
    assert len(lstm_nodes) == 2
    for li, n in enumerate(lstm_nodes):
        at = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        assert at.get("hidden_size") == 640 and at.get("direction", b"forward") in (b"forward", "forward"), at
        assert "clip" not in at and not at.get("input_forget", 0) and "activations" not in at, at
        W, R, B = ri[n.input[1]][0], ri[n.input[2]][0], ri[n.input[3]][0]   # [2560,640] [2560,640] [5120]
        put_array(f"rnnt.l{li}.W", W, "raw"); put_array(f"rnnt.l{li}.R", R, "raw"); put_array(f"rnnt.l{li}.B", B, "raw")
    put_array("rnnt.embed", ri["prediction.embed.weight"], "raw")       # [5633, 640]
    for nm, key in (("joint_enc", "joint.enc"), ("joint_pred", "joint.pred")):
        _, ji = inits_of(nm)
        put_array(key + ".W", ji["onnx::MatMul_6"], "kn"); put_array(key + ".b", ji["bias"], "raw")
    for lang in langs:
        f = A / f"joint_post_net_{lang}.onnx"
        if not f.exists():
            continue
        _, ji = inits_of(f"joint_post_net_{lang}")
        assert ji["onnx::MatMul_6"].shape == (640, 257), (lang, ji["onnx::MatMul_6"].shape)
        put_array(f"joint.post.{lang}.W", ji["onnx::MatMul_6"], "kn"); put_array(f"joint.post.{lang}.b", ji["bias"], "raw")
small.close()
out_idx.write_text("\n".join(lines) + "\n")
keys = [l.split("\t")[0] for l in lines]
if not a.no_manifest:
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    files = sorted({"vc_pack/vcn_index.txt", "vc_pack/vcn_small.bin", "vc_pack/fbank.bin"} |
                   {f"vc_pack/vocab_{l}.txt" for l in langs} |
                   {l.split("\t")[1] for l in lines if l.split("\t")[1] != "small"})
    man = {"schema": "multimodal.indic.phone.pack.v1", "model": "ai4bharat/indic-conformer-600m-multilingual",
           "revision": a.revision, "backend": "vcn-arm64", "languages": langs,
           "decoders": ["ctc"] if a.public_nemo_ctc else ["ctc", "rnnt"],
           "files": [{"path": f, "bytes": (a.assets / f).stat().st_size, "sha256": sha(a.assets / f)} for f in files]}
    (a.assets / "vc_pack" / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print("manifest", len(files), "files, sha256", sha(a.assets / "vc_pack" / "manifest.json"))
print(json.dumps({"tensors": len(lines), "small_bytes": (a.assets / "vc_pack" / "vcn_small.bin").stat().st_size,
                  "first": keys[:12], "layer0": [k for k in keys if k.startswith("layers.0.")]}))
