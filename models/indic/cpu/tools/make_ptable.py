#!/usr/bin/env python3
"""Exact linear_pos -> precomputed-table rewrite of the vendor IndicConformer encoder (INDIC-05 proof 2).

In every FastConformer layer, relative-position attention computes p = linear_pos(pos_emb) where
pos_emb = PE[:, c-T+1 : c+T] is a slice of a constant sinusoid table (c = centre row) and
linear_pos has no bias. p therefore depends only on T, so P_l = PE[window] @ W_l can be computed
once, and each request takes a slice of P_l instead of a [2T-1 x 1024] x [1024 x 1024] MatMul
per layer (84.7 of 1,298.7 ms of encoder time in the Phase-1 2-thread CPU profile).

Exactness: P_l is computed by the same ORT/MLAS SGEMM on the same weights. MLAS computes each
output row with the same K-loop regardless of M and threads, so rows should be bit-identical;
tools/check_exact.py verifies encoder output bits on real clips instead of assuming it.

The table covers |pos| <= R (default 1023), i.e. T <= R+1 encoder frames (82 s of audio). The
engine falls back to the stock encoder above that.

  python make_ptable.py --encoder assets/indic/assets/encoder.onnx --out assets/indic/vc_pack/encoder_ptable.onnx
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radius", type=int, default=1023)
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    m = onnx.load(str(a.encoder), load_external_data=True)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    consts = {}
    for n in g.node:
        if n.op_type == "Constant":
            for at in n.attribute:
                if at.name == "value":
                    consts[n.output[0]] = (n, numpy_helper.to_array(at.t))
    consumers = defaultdict(list)
    producer = {}
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)
        for o in n.output:
            producer[o] = n

    # 1. The sinusoid table: the largest 3-D float constant/initializer with last dim d_model.
    cands = [(k, v[1]) for k, v in consts.items() if v[1].ndim == 3 and v[1].dtype == np.float32]
    cands += [(k, numpy_helper.to_array(v)) for k, v in inits.items()
              if len(v.dims) == 3 and v.data_type == TensorProto.FLOAT and v.dims[1] > 4000]
    pe_name, pe = max(cands, key=lambda kv: kv[1].size)
    print(json.dumps({"pe": pe_name, "shape": list(pe.shape)}))
    # 2. The Slice of the table, and what consumes it (possibly via Identity/Dropout).
    slices = [n for n in consumers[pe_name] if n.op_type == "Slice"]
    assert len(slices) == 1, [n.op_type for n in consumers[pe_name]]
    sl = slices[0]
    print(json.dumps({"slice": sl.name, "inputs": list(sl.input)}))
    pos = sl.output[0]
    frontier, seen_pos = [pos], set()
    while frontier:
        x = frontier.pop()
        seen_pos.add(x)
        for n in consumers[x]:
            if n.op_type in ("Identity", "Dropout", "Cast"):
                frontier.append(n.output[0])
    matmuls = [n for x in seen_pos for n in consumers[x] if n.op_type == "MatMul"]
    others = [(n.op_type, n.name) for x in seen_pos for n in consumers[x] if n.op_type not in ("MatMul", "Identity", "Dropout", "Cast")]
    print(json.dumps({"pos_tensors": sorted(seen_pos), "matmuls": len(matmuls), "other_consumers": others[:10]}))
    for n in matmuls[:3]:
        w = n.input[1]
        print(json.dumps({"matmul": n.name, "w": w, "w_shape": list(inits[w].dims) if w in inits else None,
                          "out_consumers": [(c.op_type, c.name) for c in consumers[n.output[0]]]}))
    # Slice parameters: starts/ends/axes/steps inputs and their producers.
    for i, name in enumerate(sl.input[1:], 1):
        p = producer.get(name)
        print(json.dumps({"slice_input": i, "name": name, "producer": (p.op_type, p.name) if p else None,
                          "const": consts[name][1].tolist() if name in consts and consts[name][1].size < 8 else None,
                          "init": numpy_helper.to_array(inits[name]).tolist() if name in inits and np.prod(inits[name].dims) < 8 else None}))
    if a.inspect:
        return

    center = pe.shape[1] // 2
    R = a.radius
    lo, hi = center - R, center + R + 1  # rows lo..hi-1 cover positions +R..-R
    assert lo >= 0 and hi <= pe.shape[1]
    window = np.ascontiguousarray(pe[:, lo:hi, :])  # [1, 2R+1, d]
    # Compute every P_l with ORT itself (same MLAS SGEMM as the vendor run).
    d = pe.shape[2]
    tables = {}
    for n in matmuls:
        w = numpy_helper.to_array(inits[n.input[1]])
        tm = helper.make_model(helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])], "p",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, d])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None, w.shape[1]])],
            [numpy_helper.from_array(w, "w")]), opset_imports=[helper.make_opsetid("", 17)])
        tm.ir_version = m.ir_version
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        s = ort.InferenceSession(tm.SerializeToString(), so, providers=["CPUExecutionProvider"])
        tables[n.name] = s.run(["y"], {"x": window})[0]
    # Rewire: new_starts = starts - lo, new_ends = ends - lo (same axes/steps), Slice each table.
    st, en = sl.input[1], sl.input[2]
    extra = list(sl.input[3:])
    off = numpy_helper.from_array(np.array([lo], dtype=np.int64), "mm_ptable_offset")
    new_nodes = [helper.make_node("Cast", [st], ["mm_ps_i64"], to=TensorProto.INT64, name="mm_ptable_cast_s"),
                 helper.make_node("Cast", [en], ["mm_pe_i64"], to=TensorProto.INT64, name="mm_ptable_cast_e"),
                 helper.make_node("Sub", ["mm_ps_i64", "mm_ptable_offset"], ["mm_ptable_starts"], name="mm_ptable_sub_s"),
                 helper.make_node("Sub", ["mm_pe_i64", "mm_ptable_offset"], ["mm_ptable_ends"], name="mm_ptable_sub_e")]
    new_inits = [off]
    drop = set()
    for n in matmuls:
        tname = "mm_ptable_" + n.name.strip("/").replace("/", "_")
        new_inits.append(numpy_helper.from_array(tables[n.name], tname))
        new_nodes.append(helper.make_node("Slice", [tname, "mm_ptable_starts", "mm_ptable_ends", *extra],
                                          [n.output[0]], name=tname + "_slice"))
        drop.add(id(n))
    kept = [n for n in g.node if id(n) not in drop]
    # Insert the new nodes right after the original Slice so topological order holds.
    idx = next(i for i, n in enumerate(kept) if n is sl) + 1
    nodes = kept[:idx] + new_nodes + kept[idx:]
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input}
    keep_inits = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep_inits + new_inits)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(a.out), save_as_external_data=True, all_tensors_to_one_file=True,
              location=a.out.name + ".data", size_threshold=1024)
    print(json.dumps({"written": str(a.out), "tables": len(tables), "rows": int(hi - lo),
                      "table_mib": round(sum(t.nbytes for t in tables.values()) / 2**20, 1),
                      "removed_matmuls": len(drop)}))


if __name__ == "__main__":
    main()
