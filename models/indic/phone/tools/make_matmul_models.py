#!/usr/bin/env python3
"""Single-MatMul ONNX models for the ORT microbenchmark: x[1,M,K] @ W[K,N] (W constant, deterministic)."""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for K, N in [(1024, 4096), (4096, 1024), (1024, 1024), (1024, 2048)]:
    w = (np.arange(K * N, dtype=np.uint64) * 2654435761 % 1000).astype(np.float32).reshape(K, N) * 1e-3 - 0.5
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "mm",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, K])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None, N])],
                          [numpy_helper.from_array(w, "w")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
    onnx.save(m, str(out / f"mm_{K}_{N}.onnx"))
print("ok")
