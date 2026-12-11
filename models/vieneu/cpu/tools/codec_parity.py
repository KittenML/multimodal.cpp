#!/usr/bin/env python3
"""Parity + speed of the native MOSS codec (libmm_moss_codec.so) against the vendor ONNX graphs.

Checks (codes = the Hai Dang preset ref codes tiled to N frames, plus random codes):
  A. ours, streamed in calls of 1/2/3/4/8 frames and the serving partition (4, then 8s) == ours full decode, bit for bit
  B. ours vs ORT decode_full (fp32): SNR dB, max |diff| (target SNR >= 80 dB per the plan, VIENEU-13 codec row)
  C. ORT decode_step streamed (serving partition) vs ORT decode_full (vendor claim: bit-exact)
  D. time per frame: ours (serial and pool) vs ORT decode_step 1 thread (8-frame blocks)
usage: codec_parity.py --lib L --pack P --codec-dir D --voices voices_v3_turbo.json --frames 160 --out parity.json
"""
import argparse, ctypes, json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort


def snr_db(ref, x):
    ref = np.asarray(ref, np.float64); x = np.asarray(x, np.float64)
    num = float(np.sum(ref ** 2)); den = float(np.sum((ref - x) ** 2))
    return float('inf') if den == 0 else 10 * np.log10(num / den)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lib', required=True); p.add_argument('--pack', required=True)
    p.add_argument('--codec-dir', required=True); p.add_argument('--voices', required=True)
    p.add_argument('--frames', type=int, default=160); p.add_argument('--cpus', default='0,1,2,3,4')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    lib = ctypes.CDLL(a.lib)
    lib.vcmc_load.restype = ctypes.c_void_p
    lib.vcmc_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.vcmc_stream_new.restype = ctypes.c_void_p; lib.vcmc_stream_new.argtypes = [ctypes.c_void_p]
    lib.vcmc_stream_free.argtypes = [ctypes.c_void_p]
    lib.vcmc_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_int]
    lib.vcmc_last_error.restype = ctypes.c_char_p
    lib.vcmc_weight_bytes.restype = ctypes.c_size_t; lib.vcmc_weight_bytes.argtypes = [ctypes.c_void_p]
    cpus = [int(x) for x in a.cpus.split(',')]
    carr = (ctypes.c_int * len(cpus))(*cpus)
    h = lib.vcmc_load(a.pack.encode(), carr, len(cpus))
    if not h:
        raise SystemExit('load failed: ' + lib.vcmc_last_error().decode())

    voices = json.loads(Path(a.voices).read_text(encoding='utf-8'))
    name = voices.get('default_voice') or next(iter(voices['presets']))
    ref = np.asarray(voices['presets'][name]['codes'], np.int32)
    if ref[-1, 0] == 455:
        ref = ref[:-1]
    reps = -(-a.frames // ref.shape[0])
    sets = {'preset_tiled': np.ascontiguousarray(np.tile(ref, (reps, 1))[:a.frames], np.int32),
            'random': np.random.default_rng(0).integers(0, 1024, size=(48, 16), dtype=np.int32)}

    def ours(codes, parts, pool=0):
        s = lib.vcmc_stream_new(h)
        out = np.zeros(codes.shape[0] * 3840, np.float32)
        st = np.zeros(codes.shape[0] * 3840 * 2, np.float32)
        f = 0
        for n in parts:
            c = np.ascontiguousarray(codes[f:f + n])
            lib.vcmc_decode(h, s, c.ctypes.data, n, out[f * 3840:].ctypes.data, st[f * 7680:].ctypes.data, pool)
            f += n
        lib.vcmc_stream_free(s)
        return out, st

    def serving_parts(n, lead=4, block=8):
        parts, f = [], 0
        t = lead
        while f < n:
            k = min(t, n - f); parts.append(k); f += k; t = block
        return parts

    cd = Path(a.codec_dir)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    full = ort.InferenceSession(str(cd / 'moss_audio_tokenizer_decode_full.onnx'), so, providers=['CPUExecutionProvider'])
    step = ort.InferenceSession(str(cd / 'moss_audio_tokenizer_decode_step.onnx'), so, providers=['CPUExecutionProvider'])
    meta = json.loads((cd / 'codec_browser_onnx_meta.json').read_text())['streaming_decode']
    step_out = [o.name for o in step.get_outputs()]

    def ort_full(codes):
        d = dict(zip([o.name for o in full.get_outputs()],
                     full.run(None, {'audio_codes': codes[None].astype(np.int32),
                                     'audio_code_lengths': np.array([codes.shape[0]], np.int32)})))
        aud = d['audio'][0][:, :int(d['audio_lengths'][0])]
        return aud

    def ort_step(codes, parts):
        st = {}
        for t in meta['transformer_offsets']:
            st[t['input_name']] = np.zeros(tuple(t['shape']), np.int32)
        for x in meta['attention_caches']:
            st[x['offset_input_name']] = np.zeros(tuple(x['offset_shape']), np.int32)
            st[x['cached_keys_input_name']] = np.zeros(tuple(x['cache_shape']), np.float32)
            st[x['cached_values_input_name']] = np.zeros(tuple(x['cache_shape']), np.float32)
            st[x['cached_positions_input_name']] = np.full(tuple(x['positions_shape']), -1, np.int32)
        outs, f, secs = [], 0, 0.0
        for n in parts:
            c = codes[f:f + n][None].astype(np.int32)
            feed = {'audio_codes': c, 'audio_code_lengths': np.array([n], np.int32)}; feed.update(st)
            t0 = time.perf_counter()
            d = dict(zip(step_out, step.run(None, feed)))
            secs += time.perf_counter() - t0
            for t in meta['transformer_offsets']:
                st[t['input_name']] = d[t['output_name']]
            for x in meta['attention_caches']:
                for k in ('offset', 'cached_keys', 'cached_values', 'cached_positions'):
                    st[x[f'{k}_input_name']] = d[x[f'{k}_output_name']]
            outs.append(d['audio'][0][:, :int(d['audio_lengths'][0])])
            f += n
        return np.concatenate(outs, 1), secs

    res = {'weight_bytes': int(lib.vcmc_weight_bytes(h)), 'voice': name, 'sets': {}}
    for sname, codes in sets.items():
        N = codes.shape[0]
        r = {'frames': N}
        m_full, s_full = ours(codes, [N])
        m_pool, s_pool = ours(codes, [N], pool=1)
        r['A_pool_vs_serial_identical'] = bool(np.array_equal(s_full, s_pool))
        ident = {}
        for k in (1, 2, 3, 4, 8):
            _, s_k = ours(codes, [k] * (N // k) + ([N % k] if N % k else []))
            ident[f'calls_of_{k}'] = bool(np.array_equal(s_k, s_full))
        _, s_srv = ours(codes, serving_parts(N))
        ident['serving_partition'] = bool(np.array_equal(s_srv, s_full))
        r['A_streaming_identical_to_full'] = ident
        ref_full = ort_full(codes)                       # [2, S]
        ours_st = s_full.reshape(-1, 2).T                # [2, S]
        r['B_vs_ort_full'] = {'snr_db_stereo': snr_db(ref_full, ours_st),
                              'snr_db_mono': snr_db(ref_full.mean(0), m_full),
                              'max_abs': float(np.max(np.abs(ref_full - ours_st))),
                              'ref_peak': float(np.max(np.abs(ref_full))),
                              'samples': int(ref_full.shape[1])}
        ostep, step_secs = ort_step(codes, serving_parts(N))
        r['C_ort_step_vs_full_identical'] = bool(np.array_equal(ostep, ref_full))
        r['C_ort_step_vs_full_snr_db'] = snr_db(ref_full, ostep)
        r['B2_vs_ort_step_snr_db'] = snr_db(ostep, ours_st)
        # timing (serving partition)
        t0 = time.perf_counter(); ours(codes, serving_parts(N)); t_ser = time.perf_counter() - t0
        t0 = time.perf_counter(); ours(codes, serving_parts(N), pool=1); t_pool = time.perf_counter() - t0
        r['D_ms_per_frame'] = {'ours_serial': 1000 * t_ser / N, 'ours_pool_%d' % len(cpus): 1000 * t_pool / N,
                               'ort_step_1thread': 1000 * step_secs / N}
        res['sets'][sname] = r
        print(sname, json.dumps(r))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
