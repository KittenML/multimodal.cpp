#!/usr/bin/env python3
"""Per-language head graphs for the Multimodal.cpp Indic CPU engine (tools venv: onnx + onnxruntime).

1. vc_pack/ctc_<lang>.onnx: the vendor CTC head restricted to the language's 257 columns.
   encoder_output [1,1024,T] -> Transpose -> MatMul(W[mask]^T) -> Add(b[mask]) -> logits [1,T,257].
   No log-softmax: the engine takes the argmax with a margin guard and falls back to the vendor
   head when any frame is close to a tie (see indic_engine.cpp ctc_ids_fast).
2. vc_pack/joint_{pre_net,post_net_<lang>}_dyn.onnx: the vendor joint graphs with the row axis made
   symbolic, so one run can evaluate a block of frames (only if the vendor input is static).

  python make_heads.py --assets assets/indic --lang hi [--inspect]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def describe(m):
    g = m.graph
    shp = lambda vi: [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
    return {"inputs": {i.name: shp(i) for i in g.input}, "outputs": {o.name: shp(o) for o in g.output},
            "ops": [n.op_type for n in g.node][:20], "nodes": len(g.node),
            "inits": {i.name: list(i.dims) for i in g.initializer}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    A = a.assets / "assets"
    out = a.assets / "vc_pack"
    names = ["ctc_decoder", "joint_pre_net", f"joint_post_net_{a.lang}", "joint_pred", "joint_enc", "rnnt_decoder"]
    models = {n: onnx.load(str(A / f"{n}.onnx")) for n in names}
    for n, m in models.items():
        d = describe(m)
        if n == "rnnt_decoder":
            d["inits"] = {k: v for k, v in d["inits"].items()}
        print(json.dumps({n: d})[:1500])
    if a.inspect:
        return
    mask = [int(x) for x in (out / f"mask_{a.lang}.txt").read_text().split()]
    m = models["ctc_decoder"]
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    conv = [n for n in m.graph.node if n.op_type == "Conv"]
    assert len(conv) == 1, [n.op_type for n in m.graph.node]
    W = inits[conv[0].input[1]]
    B = inits[conv[0].input[2]] if len(conv[0].input) > 2 else np.zeros(W.shape[0], np.float32)
    assert W.ndim == 3 and W.shape[2] == 1
    Wm = np.ascontiguousarray(W[mask, :, 0].T.astype(np.float32))  # [1024, 257]
    Bm = B[mask].astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("Transpose", ["encoder_output"], ["x"], perm=[0, 2, 1]),
         helper.make_node("MatMul", ["x", "w"], ["y"]),
         helper.make_node("Add", ["y", "b"], ["logits"])],
        f"ctc_{a.lang}",
        [helper.make_tensor_value_info("encoder_output", TensorProto.FLOAT, [1, W.shape[1], "T"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "T", len(mask)])],
        [numpy_helper.from_array(Wm, "w"), numpy_helper.from_array(Bm, "b")])
    cm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    cm.ir_version = m.ir_version
    onnx.checker.check_model(cm)
    onnx.save(cm, str(out / f"ctc_{a.lang}.onnx"))
    print(json.dumps({"written": f"ctc_{a.lang}.onnx", "w": list(Wm.shape)}))
    for n in ("joint_pre_net", f"joint_post_net_{a.lang}"):
        jm = models[n]
        changed = False
        for vi in list(jm.graph.input) + list(jm.graph.output):
            dims = vi.type.tensor_type.shape.dim
            if len(dims) == 3 and not dims[1].dim_param:
                dims[1].ClearField("dim_value")
                dims[1].dim_param = "rows"
                changed = True
        if changed:
            del jm.graph.value_info[:]
            onnx.save(jm, str(out / f"{n}_dyn.onnx"))
        print(json.dumps({n: "row axis made symbolic" if changed else "already dynamic"}))


if __name__ == "__main__":
    main()
