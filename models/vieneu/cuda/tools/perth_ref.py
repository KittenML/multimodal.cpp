"""Vendor Perth on the same f32 blocks + detection of the native output (tool only; vendor venv).
  python perth_ref.py in.f32 ours.f32 block_samples"""
import json, sys, time
import numpy as np, perth
x = np.fromfile(sys.argv[1], dtype='<f4'); ours = np.fromfile(sys.argv[2], dtype='<f4'); B = int(sys.argv[3])
wm = perth.PerthImplicitWatermarker(device='cpu')
ref, t = [], 0.0
for o in range(0, len(x), B):
    blk = x[o:o + B]; t0 = time.perf_counter(); y = wm.apply_watermark(blk, sample_rate=48000); t += time.perf_counter() - t0
    ref.append(y.astype('<f4'))
ref = np.concatenate(ref)
n = min(len(ref), len(ours)); d = ref[:n] - ours[:n]
snr = 10 * np.log10((ref[:n] ** 2).sum() / max((d ** 2).sum(), 1e-30))
det = lambda s: float(np.mean(wm.get_watermark(s, sample_rate=48000)))
print(json.dumps({'len_ref': len(ref), 'len_ours': len(ours), 'snr_db_vs_vendor': round(float(snr), 2), 'max_abs': float(np.abs(d).max()),
                  'vendor_ms_per_block': round(t * 1000 / max(1, (len(x) + B - 1) // B), 3),
                  'detect_vendor': det(ref), 'detect_ours': det(ours), 'detect_unmarked': det(x)}))
