"""Write the single-op ONNX graphs used by ort_opbench (phones) - the same graphs py_bench.py builds in memory.

  python make_onnx_ops.py shapes.json OUT_DIR
Weights/bias use the shared integer hash (seed 2 / 3), so checksums match mm_bench and py_bench.
File names: conv1d_ci{ci}_co{co}_k{k}_d{d}_t{t}.onnx and gemm_m{m}_n{n}_k{k}.onnx.
"""
import json
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from py_bench import hval, parse  # noqa: E402


def conv_graph(ci, co, k, d, t):
    pad = d * (k - 1) // 2
    T = t + 2 * pad - d * (k - 1)
    w = hval(co * ci * k, 2).reshape(co, ci, k)
    b = hval(co, 3)
    node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], kernel_shape=[k], dilations=[d], pads=[pad, pad], strides=[1])
    inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
    xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, ci, t])
    yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, co, T])
    return helper.make_graph([node], "g", [xi], [yo], inits)


def gemm_graph(m, n, kk):
    w = hval(n * kk, 2).reshape(n, kk)
    b = hval(n, 3)
    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=1)
    inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
    xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, kk])
    yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])
    return helper.make_graph([node], "g", [xi], [yo], inits)


def main():
    shapes = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for op in ("conv1d", "gemm"):
        for s in shapes.get(op, []):
            a = {k: int(v) for k, v in parse(s["args"].split()).items()}
            if op == "conv1d":
                g = conv_graph(a["ci"], a["co"], a["k"], a["d"], a["t"])
                name = f"conv1d_ci{a['ci']}_co{a['co']}_k{a['k']}_d{a['d']}_t{a['t']}.onnx"
            else:
                g = gemm_graph(a["m"], a["n"], a["k"])
                name = f"gemm_m{a['m']}_n{a['n']}_k{a['k']}.onnx"
            model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
            model.ir_version = 8
            save(model, os.path.join(out, name))
            print(s["id"], name)


if __name__ == "__main__":
    main()
