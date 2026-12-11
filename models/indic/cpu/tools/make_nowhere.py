#!/usr/bin/env python3
"""Exact batch-1 rewrite: drop the encoder's padding-mask Where nodes (masked_fill) for one-recording calls.

The engine always calls the encoder with batch 1 and length == number of feature frames, so every
padding mask is all-valid and each masked_fill(mask, v) = Where(mask, v, x) returns x unchanged.
This tool proves that per node instead of assuming it: it exposes every Where condition as an extra
output, runs the graph on several clips of different lengths (vendor features), and rewires only the
Where nodes whose condition is constant (all False or all True) on every probe, to the branch that
constant selects. Output bits are then checked by tools/check_exact.py (E1).

  python make_nowhere.py --encoder vc_pack/encoder_ptable.onnx --features f1.npy f2.npy ... --out vc_pack/encoder_vc.onnx
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--features", type=Path, nargs="+", required=True, help="npz files with audio_signal, length")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = onnx.load(str(a.encoder), load_external_data=True)
    g = m.graph
    wheres = [n for n in g.node if n.op_type == "Where"]
    conds = sorted({n.input[0] for n in wheres})
    probe = onnx.ModelProto()
    probe.CopyFrom(m)
    have = {o.name for o in probe.graph.output}
    for c in conds:
        if c not in have:
            probe.graph.output.append(helper.make_tensor_value_info(c, onnx.TensorProto.BOOL, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 5
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # keep every cond tensor alive
    tmp = a.out.with_name("probe-tmp.onnx")
    onnx.save(probe, str(tmp), save_as_external_data=True, all_tensors_to_one_file=True,
              location=tmp.name + ".data", size_threshold=1024)
    s = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
    state = defaultdict(set)
    for f in a.features:
        d = np.load(f)
        outs = s.run(conds, {"audio_signal": d["audio_signal"], "length": d["length"].astype(np.int64)})
        for c, v in zip(conds, outs):
            state[c].add("F" if not v.any() else ("T" if v.all() else "mixed"))
    del s
    tmp.unlink()
    Path(str(tmp) + ".data").unlink()
    const = {c: next(iter(v)) for c, v in state.items() if len(v) == 1 and next(iter(v)) in ("F", "T")}
    rewired = 0
    rename = {}
    keep = []
    for n in g.node:
        if n.op_type == "Where" and n.input[0] in const:
            src = n.input[2] if const[n.input[0]] == "F" else n.input[1]
            rename[n.output[0]] = src
            rewired += 1
        else:
            keep.append(n)
    # Resolve chains and rewire consumers / graph outputs.
    def res(x):
        while x in rename:
            x = rename[x]
        return x
    for n in keep:
        for i, x in enumerate(n.input):
            if x in rename:
                n.input[i] = res(x)
    for o in g.output:
        assert o.name not in rename, "a Where feeds a graph output; refusing"
    del g.node[:]
    g.node.extend(keep)
    used = {x for n in g.node for x in n.input}
    inits = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(inits)
    onnx.save(m, str(a.out), save_as_external_data=True, all_tensors_to_one_file=True,
              location=a.out.name + ".data", size_threshold=1024)
    print(json.dumps({"where_nodes": len(wheres), "conditions": len(conds), "rewired": rewired,
                      "kept": len(wheres) - rewired, "cond_states": {k: sorted(v) for k, v in list(state.items())[:6]},
                      "written": str(a.out)}))


if __name__ == "__main__":
    main()
