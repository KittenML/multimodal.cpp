"""Competitor arm sherpa-onnx (k2-fsa, NeMo CTC offline recognizer): one ONNX graph from the UNMODIFIED vendor graphs
(encoder.onnx -> ctc_decoder.onnx), plus the vendor's language step (Gather of the language's 257 columns, then
log_softmax, as model_onnx.py _ctc_decode does), with the metadata sherpa-onnx reads for NeMo CTC models
(vocab_size, subsampling_factor, normalize_type) and tokens.txt (blank = last id). Tools venv (onnx).
  python export_sherpa_ctc.py --assets path/to/indic-assets --lang hi --out path/to/sherpa-indic
The encoder's 400 external tensor files are NOT copied: the merged graph is written as <assets>/assets/sherpa_ctc_<lang>.onnx
next to them (its external-data locations stay relative), and --out gets tokens.txt (and a pointer file)."""
import argparse, json
from pathlib import Path
import numpy as np, onnx
from onnx import compose, helper, numpy_helper, TensorProto

ap = argparse.ArgumentParser()
ap.add_argument("--assets", type=Path, required=True)
ap.add_argument("--lang", default="hi")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
A = a.assets / "assets"
a.out.mkdir(parents=True, exist_ok=True)
enc = onnx.load(str(A / "encoder.onnx"), load_external_data=False)  # > 2 GB: keep the vendor's external tensor files
ctc = onnx.load(str(A / "ctc_decoder.onnx"), load_external_data=True)
if enc.opset_import[0].version != ctc.opset_import[0].version:
    ctc = onnx.version_converter.convert_version(ctc, enc.opset_import[0].version)
ctc = compose.add_prefix(ctc, "ctc_")
m = compose.merge_graphs(enc.graph, ctc.graph, io_map=[("outputs", "ctc_encoder_output")], outputs=["ctc_logprobs"])
m = helper.make_model(m, opset_imports=list(enc.opset_import), ir_version=enc.ir_version, producer_name="indic-phone sherpa export")
mask = json.loads((A / "language_masks.json").read_text())[a.lang]
cols = np.array([i for i, k in enumerate(mask) if k], dtype=np.int64)
assert len(cols) == 257 and cols[-1] == 5632
g = m.graph
g.initializer.append(numpy_helper.from_array(cols, "lang_cols"))
g.node.append(helper.make_node("Gather", ["ctc_logprobs", "lang_cols"], ["lang_logits"], axis=2))
g.node.append(helper.make_node("LogSoftmax", ["lang_logits"], ["logprobs"], axis=-1))
del g.output[:]
g.output.append(helper.make_tensor_value_info("logprobs", TensorProto.FLOAT, ["N", "T", 257]))
for k, v in {"vocab_size": "257", "subsampling_factor": "8", "normalize_type": "per_feature",
             "model_type": "EncDecCTCModelBPE", "comment": "IndicConformer 600M (vendor graphs) hi CTC head for sherpa-onnx"}.items():
    e = m.metadata_props.add(); e.key = k; e.value = v
dst = A / f"sherpa_ctc_{a.lang}.onnx"
with open(dst, "wb") as f:
    f.write(m.SerializeToString())
(a.out / "MODEL_PATH").write_text(f"assets/sherpa_ctc_{a.lang}.onnx\n")
voc = json.loads((A / "vocab.json").read_text())[a.lang]
assert len(voc) == 257
with open(a.out / "tokens.txt", "w") as f:
    for i, t in enumerate(voc[:256]):
        f.write(f"{t} {i}\n")
    f.write("<blk> 256\n")
print(json.dumps({"out": str(a.out), "nodes": len(g.node), "inputs": [i.name for i in g.input], "tokens": 257}))
