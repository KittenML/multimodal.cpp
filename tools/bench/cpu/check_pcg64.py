"""Compare mm_cpu_tests 'pcg <seed> <n>' output with numpy's default_rng (run on the host)."""
import subprocess, sys
import numpy as np
exe = sys.argv[1]
ok = True
for seed in (0, 1, 42, 4000000, 2**40 + 7):
    n = 2000
    out = subprocess.run([exe, "pcg", str(seed), str(n)], capture_output=True, text=True, check=True).stdout.splitlines()
    rows = {l.split()[0]: l.split()[1:] for l in out}
    raw = np.array([int(v) for v in rows["raw"]], dtype=np.uint64)
    ref_raw = np.random.default_rng(seed).bit_generator.random_raw(n)
    nf = np.array([float(v) for v in rows["normal_f32"]], dtype=np.float32)
    ref_nf = np.random.default_rng(seed).standard_normal(n, dtype=np.float32)
    rd = np.array([float(v) for v in rows["random_f64"]])
    ref_rd = np.random.default_rng(seed).random(n)
    r = (raw == ref_raw).all(), (nf.view(np.uint32) == ref_nf.view(np.uint32)).all(), (rd == ref_rd).all()
    print(f"seed={seed} raw64={r[0]} normal_f32_bits={r[1]} random_f64={r[2]}")
    ok &= all(r)
print("PCG64 numpy", np.__version__, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
