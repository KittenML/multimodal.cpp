"""S0 micro-benchmarks of the engine's encoder (per op class) and decode step (per row bucket)."""
import argparse, ctypes, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from vcw_server import Engine

ap = argparse.ArgumentParser(); ap.add_argument("--lib"); ap.add_argument("--model")
ap.add_argument("--iters", type=int, default=5); ap.add_argument("--max-slots", type=int, default=32)
ap.add_argument("--out")
a = ap.parse_args()
eng = Engine(a.lib, a.model, a.max_slots, 4, True)
eng.lib.vcw_bench.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
names = ["conv_stem", "layernorm", "qkv_gemm", "fa2_attn", "out_gemm", "fc1_gemm", "gelu", "fc2_gemm"]
T, D, FF = 1500, 1280, 5120
flops = {"qkv_gemm": 2*T*D*3*D*32, "out_gemm": 2*T*D*D*32, "fc1_gemm": 2*T*D*FF*32, "fc2_gemm": 2*T*FF*D*32,
         "fa2_attn": 4*T*T*D*32, "conv_stem": 2*3000*384*D + 2*1500*3840*D}
rep = {"encoder": {}, "decode_step_ms": {}}
for B in (1, 2, 3, 4):
    out = (ctypes.c_float * 9)()
    assert eng.lib.vcw_bench(eng.handle, 0, B, a.iters, out) == 0
    parts = {n: out[1 + i] for i, n in enumerate(names)}
    rep["encoder"][B] = {"ms": out[0], "ms_per_request": out[0] / B,
                         "parts_ms": parts,
                         "tflops": {n: flops[n] * B / (parts[n] * 1e-3) / 1e12 for n in flops if parts[n] > 0}}
dnames = ["embed+gelu", "layernorm", "qkv_gemm", "self_attn", "proj_gemms", "cross_attn", "mlp_gemms", "logits_gemm", "topk+beam"]
rep["decode_parts_ms_eager"] = {}
for nb in (1, 2, 4, 8, 16, 32, 64):
    if nb > a.max_slots: break
    out = (ctypes.c_float * 10)()
    assert eng.lib.vcw_bench(eng.handle, 1, nb, 20, out) == 0
    rep["decode_step_ms"][nb] = out[0]
    rep["decode_parts_ms_eager"][nb] = {n: round(out[1 + i], 4) for i, n in enumerate(dnames)}
print(json.dumps(rep, indent=1))
if a.out: Path(a.out).write_text(json.dumps(rep, indent=1))
