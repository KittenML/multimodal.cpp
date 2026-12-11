#!/usr/bin/env python3
"""Perth parity (VIENEU-21 gate): native port (libvcvn_perth_test.so) vs resemble-perth 1.0.1 on identical blocks.
Blocks: the default preset's reference codes decoded by the vendor ONNX codec (real speech), cut into the serving
partition (4-frame lead-in, 8-frame blocks, remainder). Reports per-block SNR (native vs torch watermarked output)
and get_watermark bit agreement. usage: perth_parity.py --lib L --pack-perth perth.vcpk --assets A --source S --out J"""
import argparse, ctypes, json, sys
from pathlib import Path
import numpy as np


def snr(ref, x):
    ref = np.asarray(ref, np.float64); x = np.asarray(x, np.float64)
    d = float(np.sum((ref - x) ** 2))
    return float('inf') if d == 0 else 10 * np.log10(float(np.sum(ref ** 2)) / d)


def main():
    ap = argparse.ArgumentParser()
    for k in ['lib', 'pack-perth', 'assets', 'source', 'out']:
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.source) / 'src'))
    import onnxruntime as ort, perth
    voices = json.loads((Path(a.source) / 'src/vieneu/assets/voices_v3_turbo.json').read_text(encoding='utf-8'))
    codes_all = []
    for name, v in voices['presets'].items():
        if v.get('codes') is not None:
            codes_all.append(np.asarray(v['codes'], np.int32))
        if len(codes_all) >= 3:
            break
    sess = ort.InferenceSession(str(Path(a.assets) / 'codec/moss_audio_tokenizer_decode_full.onnx'), providers=['CPUExecutionProvider'])
    names = [i.name for i in sess.get_inputs()]
    lib = ctypes.CDLL(a.lib)
    lib.vcvn_perth_load.restype = ctypes.c_void_p; lib.vcvn_perth_load.argtypes = [ctypes.c_char_p]
    lib.vcvn_perth_apply.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    h = lib.vcvn_perth_load(a.pack_perth.encode())
    assert h, 'load failed'
    wm = perth.PerthImplicitWatermarker()
    rows = []
    for codes in codes_all:
        feed = {names[0]: codes[None]}
        if len(names) > 1:
            feed[names[1]] = np.array([codes.shape[0]], np.int32)
        out = sess.run(None, feed)
        audio = out[0][0].mean(0).astype(np.float32)
        nfr = len(audio) // 3840
        parts, i, tgt = [], 0, 4
        while i < nfr:
            k = min(tgt, nfr - i); parts.append(audio[i * 3840:(i + k) * 3840]); i += k; tgt = 8
        for blk in parts:
            ref = wm.apply_watermark(blk.copy(), sample_rate=48000).astype(np.float32)
            nat = np.ascontiguousarray(blk.copy())
            assert lib.vcvn_perth_apply(h, nat.ctypes.data, len(nat)) == 0
            bits_ref = wm.get_watermark(ref, sample_rate=48000)
            bits_nat = wm.get_watermark(nat, sample_rate=48000)
            rows.append({'n': int(len(blk)), 'len_ref': int(len(ref)), 'snr_db': snr(ref, nat),
                         'resid_snr_db': snr(ref - blk, nat - blk),
                         'bits_equal': bool(np.array_equal(bits_ref, bits_nat)),
                         'bits_mean_ref': float(np.mean(bits_ref)), 'bits_mean_nat': float(np.mean(bits_nat))})
    s = [r['snr_db'] for r in rows]
    res = {'blocks': len(rows), 'snr_min_db': min(s), 'snr_median_db': float(np.median(s)),
           'resid_snr_min_db': min(r['resid_snr_db'] for r in rows),
           'bits_equal': sum(r['bits_equal'] for r in rows), 'rows': rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
