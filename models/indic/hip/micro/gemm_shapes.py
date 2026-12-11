"""FP32 GEMM time at the IndicConformer encoder shapes, rocBLAS vs hipBLASLt (via torch), back-to-back timing."""
import json, sys, torch
torch.backends.cuda.matmul.allow_tf32 = False
shapes = {'ffn_up': (4096, 1024), 'ffn_down': (1024, 4096), 'qkv': (3072, 1024), 'out': (1024, 1024), 'pw1': (2048, 1024), 'pw2': (1024, 1024)}
per_layer = {'ffn_up': 2, 'ffn_down': 2, 'qkv': 1, 'out': 1, 'pw1': 1, 'pw2': 1}
res = {}
for lib in ['cublas', 'cublaslt']:
    torch.backends.cuda.preferred_blas_library(lib)
    for M in [97, 149, 196, 301, 600, 1200, 2400, 4800]:
        tot = 0.0
        for name, (N, K) in shapes.items():
            x = torch.randn(M, K, device='cuda'); w = torch.randn(N, K, device='cuda')
            for _ in range(5): y = x @ w.t()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(50): y = x @ w.t()
            e.record(); torch.cuda.synchronize()
            ms = s.elapsed_time(e) / 50
            res[f'{lib}/M{M}/{name}'] = {'ms': ms, 'tflops': 2 * M * N * K / ms / 1e9}
            tot += ms * per_layer[name] * 24
        res[f'{lib}/M{M}/encoder_gemm_ms'] = tot
        print(lib, M, 'encoder GEMM ms', round(tot, 2), {n: round(res[f'{lib}/M{M}/{n}']['tflops'], 1) for n in shapes}, flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
