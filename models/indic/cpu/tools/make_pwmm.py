#!/usr/bin/env python3
"""Pointwise convolutions -> MatMul in time-major layout (tools venv: onnx).

Each Conformer conv module in the vendor encoder is
    x[1,T,C] -> Transpose -> pw1 Conv(k=1, C->2C) -> Split(axis 1) -> a * Sigmoid(b) -> Cast -> Pad
             -> depthwise Conv(k=9, BN folded) -> Sigmoid/Mul -> pw2 Conv(k=1, C->C) -> Transpose -> y[1,T,C].
ORT runs the k=1 Convs through MlasConv (GemmDirect: A = filter, B = activations packed on every call). This
rewrite computes them as MatMul on the time-major activations with the weights transposed once at build time
(ORT prepacks a constant MatMul B operand once at session load), followed by a separate bias Add:
    x[1,T,C] -> MatMul(W1^T) -> Add(b1) -> Split(axis 2) -> a * Sigmoid(b) -> Transpose -> Cast -> Pad
             -> depthwise Conv -> Sigmoid/Mul -> Transpose -> MatMul(W2^T) -> Add(b2) -> y[1,T,C].
Every output element is the same dot product over the same input channels; GLU/Swish are elementwise, so their
layout does not change values. Bit identity of the encoder output with the input graph is NOT assumed: it is
checked by tools/check_exact.py (rung E1) before the graph is used, and transcripts by gate E.

  python make_pwmm.py --encoder vc_pack/encoder_vc.onnx --out vc_pack/encoder_vc2.onnx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = onnx.load(str(a.encoder))  # loads external data
    g = m.graph
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    def attr(n, k):
        for x in n.attribute:
            if x.name == k:
                return helper.get_attribute_value(x)
        return None

    def only(lst, op):
        if len(lst) != 1 or lst[0].op_type != op:
            raise ValueError(f"unexpected pattern: wanted one {op}, got {[x.op_type for x in lst]}")
        return lst[0]

    new_inits, drop_inits, drop_nodes, add_nodes = [], set(), set(), []
    done = 0
    for pw1 in [n for n in g.node if n.op_type == "Conv" and n.name.endswith("/conv/pointwise_conv1/Conv")]:
        pre = n_layer = pw1.name.split("/conv/")[0]
        t0 = prod[pw1.input[0]]
        assert t0.op_type == "Transpose" and list(attr(t0, "perm")) == [0, 2, 1]
        split = only(cons[pw1.output[0]], "Split")
        assert attr(split, "axis") == 1 and len(split.input) == 1
        sig = only(cons[split.output[1]], "Sigmoid")
        mul = only(cons[sig.output[0]], "Mul")
        assert list(mul.input) == [split.output[0], sig.output[0]]
        if set(x.name for x in cons[split.output[0]]) != {mul.name}:
            raise ValueError("GLU first half has other consumers")
        # The chain from mul to the depthwise conv is elementwise/pad: keep it, fed by a transposed GLU output.
        pw2 = [n for n in g.node if n.name == f"{pre}/conv/pointwise_conv2/Conv"][0]
        t1 = only(cons[pw2.output[0]], "Transpose")
        assert list(attr(t1, "perm")) == [0, 2, 1]
        for c in (pw1, pw2):
            assert attr(c, "group") == 1 and list(attr(c, "kernel_shape")) == [1] and list(attr(c, "pads")) == [0, 0]
        w1 = numpy_helper.to_array(init[pw1.input[1]])[:, :, 0]  # [2C, C]
        b1 = numpy_helper.to_array(init[pw1.input[2]])
        w2 = numpy_helper.to_array(init[pw2.input[1]])[:, :, 0]  # [C, C]
        b2 = numpy_helper.to_array(init[pw2.input[2]])
        tag = pre.strip("/").replace("/", "_")
        names = {k: f"mm_pwmm.{tag}.{k}" for k in ("w1t", "b1", "w2t", "b2")}
        for k, arr in (("w1t", np.ascontiguousarray(w1.T)), ("b1", b1), ("w2t", np.ascontiguousarray(w2.T)), ("b2", b2)):
            new_inits.append(numpy_helper.from_array(arr.astype(np.float32), names[k]))
        drop_inits.update([pw1.input[1], pw1.input[2], pw2.input[1], pw2.input[2]])
        x_tc = t0.input[0]
        o = lambda s: f"{pre}/mm_pwmm/{s}"
        add_nodes += [
            helper.make_node("MatMul", [x_tc, names["w1t"]], [o("mm1")], name=o("MatMul1")),
            helper.make_node("Add", [o("mm1"), names["b1"]], [o("pw1")], name=o("Add1")),
            helper.make_node("Split", [o("pw1")], [o("a"), o("b")], name=o("Split"), axis=2),
            helper.make_node("Sigmoid", [o("b")], [o("sb")], name=o("Sigmoid")),
            helper.make_node("Mul", [o("a"), o("sb")], [o("glu")], name=o("Mul")),
            helper.make_node("Transpose", [o("glu")], [mul.output[0]], name=o("TransposeIn"), perm=[0, 2, 1]),
            helper.make_node("Transpose", [pw2.input[0]], [o("act_t")], name=o("TransposeOut"), perm=[0, 2, 1]),
            helper.make_node("MatMul", [o("act_t"), names["w2t"]], [o("mm2")], name=o("MatMul2")),
            helper.make_node("Add", [o("mm2"), names["b2"]], [t1.output[0]], name=o("Add2")),
        ]
        drop_nodes.update([t0.name, pw1.name, split.name, sig.name, mul.name, pw2.name, t1.name])
        done += 1
    # Rebuild the node list in topological order: insert each layer's new nodes where its first dropped node was.
    nodes, inserted = [], set()
    by_layer = {}
    for n in add_nodes:
        by_layer.setdefault(n.name.split("/mm_pwmm/")[0], []).append(n)
    for n in g.node:
        if n.name in drop_nodes:
            layer = n.name.split("/conv/")[0]
            if layer not in inserted:
                # new nodes need: x_tc (already computed) and, for the second half, pw2.input[0], which is
                # produced later in the original order, so split the insertion in two.
                first = [x for x in by_layer[layer] if x.name.endswith(("MatMul1", "Add1", "Split", "Sigmoid", "/Mul", "TransposeIn"))]
                nodes += first
                inserted.add(layer)
            continue
        nodes.append(n)
        # after the activation Mul that feeds pw2, append the layer's second half
        for layer, lst in by_layer.items():
            second = [x for x in lst if x.name.endswith(("TransposeOut", "MatMul2", "Add2"))]
            if second and second[0].input[0] in n.output:
                nodes += second
    del g.node[:]
    g.node.extend(nodes)
    keep = [i for i in g.initializer if i.name not in drop_inits]
    del g.initializer[:]
    g.initializer.extend(keep + new_inits)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(m, str(a.out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=a.out.name + ".data", size_threshold=1024)
    onnx.checker.check_model(str(a.out))  # path form: the model is > 2 GB
    print(json.dumps({"layers_rewritten": done, "out": str(a.out), "nodes": len(g.node)}))


if __name__ == "__main__":
    main()
