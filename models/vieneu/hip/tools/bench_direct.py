"""vieneu-hip S0/S1 direct bench: closed-loop levels straight into the C++ engine (libvnh.so vnh_synth from N client
threads, no HTTP), prompts built by the vendor front end in this process beforehand (not timed). Tool only.

  python bench_direct.py --lib work/vn/build/libvnh.so --pack work/vn/pack/vieneu-hip.safetensors \
      --levels 1:32,4:64,16:128,64:256 --out work/vn/ev/direct.json [--save-pcm DIR] [--greedy]
Reports per level: req/s over the steady window (first c and last c completions trimmed), first-audio p50/p95,
completion p50/p95, frames, and engine stats. Same fixtures as the board (fixtures/load-vi.jsonl, offset slices).
"""
import argparse, ctypes, json, os, sys, threading, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import lib_open, ptr  # noqa: E402


def build_rows(texts, source, model_dir, voice_codes):
    sys.path.insert(0, os.path.join(source, 'src'))
    sys.path.insert(0, source)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from transformers import AutoTokenizer
    from vieneu_utils import phonemize_text as PT
    from vieneu_utils.core_utils import max_expected_frames
    tok = AutoTokenizer.from_pretrained(model_dir)
    out = []
    for t in texts:
        ph = PT.phonemize_text_with_emotions(t)
        ids = [16, 3] + tok.encode(ph, add_special_tokens=False) + [4]
        rows = [[i] + [1024] * 16 for i in ids]
        for f in range(len(voice_codes) // 16):
            rows.append([7] + voice_codes[16 * f:16 * f + 16])
        out.append((np.asarray(rows, np.int32), min(300, max_expected_frames(ph))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--source', default='work/vn/code')
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--fixtures', default='work/vn/board/fixtures/load-vi.jsonl')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--levels', default='1:32,4:64,16:128,64:256')
    ap.add_argument('--max-rows', type=int, default=64)
    ap.add_argument('--async-codec', type=int, default=1)
    ap.add_argument('--rms-bb', type=int, default=0)
    ap.add_argument('--rms-ad', type=int, default=0)
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--save-pcm', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    levels = [tuple(int(x) for x in lv.split(':')) for lv in a.levels.split(',')]
    need = sum(n for _, n in levels)
    lines = Path(a.fixtures).read_text().splitlines()
    fx = [json.loads(l) for l in lines[a.offset:a.offset + need]]
    assert len(fx) == need
    from safetensors import safe_open
    with safe_open(a.pack, 'pt') as f:
        voices = json.loads(f.metadata().get('voices', '[]'))
    vidx = 0 if voices else -1
    vcodes = [int(c) for fr in voices[0].get('ref_codes', []) for c in fr] if voices else []
    t0 = time.time()
    prompts = build_rows([x['text'] for x in fx], a.source, a.model_dir, vcodes)
    t_fe = time.time() - t0
    L = lib_open(a.lib)
    err = ctypes.create_string_buffer(512)
    t0 = time.time()
    h = L.vnh_open(a.pack.encode(), a.max_rows, 1024, a.async_codec, a.rms_bb, a.rms_ad, err, 512)
    assert h, err.value.decode()
    t_load = time.time() - t0
    temp, topk, topp, pen = (0.0, 0, 1.0, 1.0) if a.greedy else (0.8, 25, 0.95, 1.2)
    maxs = 300 * 3840

    def one(i, rows, cap, rec):
        pcm = np.zeros(maxs, np.float32)
        codes = np.zeros((300, 16), np.int32)
        ns = ctypes.c_int(0); tf = ctypes.c_double(0); tt = ctypes.c_double(0)
        s0 = time.time()
        fr = L.vnh_synth(h, ptr(rows), rows.shape[0], vidx, temp, topk, topp, pen, a.seed + i, cap, ptr(pcm), maxs,
                         ctypes.byref(ns), ptr(codes), 300, ctypes.byref(tf), ctypes.byref(tt))
        rec.update(i=i, frames=fr, samples=ns.value, first=tf.value, total=tt.value, t_start=s0, t_end=time.time())
        if a.save_pcm and fr > 0:
            Path(a.save_pcm).mkdir(parents=True, exist_ok=True)
            np.save(Path(a.save_pcm) / f'{fx[i]["id"]}.npy', pcm[:ns.value])
            np.save(Path(a.save_pcm) / f'{fx[i]["id"]}.codes.npy', codes[:max(fr, 0)])

    # warm-up (excluded)
    w = {}
    one(0, prompts[0][0], prompts[0][1], w)
    res = {'t_frontend_s': t_fe, 't_load_s': t_load, 'warmup': w, 'levels': [], 'greedy': a.greedy,
           'async_codec': a.async_codec}
    base = 0
    for c, n in levels:
        recs = [dict() for _ in range(n)]
        nxt = [0]
        lock = threading.Lock()

        def client():
            while True:
                with lock:
                    k = nxt[0]; nxt[0] += 1
                if k >= n:
                    return
                one(base + k, prompts[base + k][0], prompts[base + k][1], recs[k])

        ths = [threading.Thread(target=client) for _ in range(c)]
        T0 = time.time()
        for t in ths: t.start()
        for t in ths: t.join()
        T1 = time.time()
        ends = sorted(r['t_end'] for r in recs)
        ok = [r for r in recs if r.get('frames', -1) > 0]
        trim = ends[c:len(ends) - c] if len(ends) > 2 * c + 1 else ends
        win = (trim[-1] - trim[0]) if len(trim) > 1 else (T1 - T0)
        rps = (len(trim) - 1) / win if len(trim) > 1 and win > 0 else n / (T1 - T0)
        fa = np.array([r['first'] for r in ok]) * 1000
        ct = np.array([r['total'] for r in ok]) * 1000
        audio_s = sum(r['samples'] for r in ok) / 48000
        lv = {'c': c, 'n': n, 'ok': len(ok), 'req_s_steady': rps, 'req_s_wall': n / (T1 - T0),
              'first_audio_ms_p50': float(np.percentile(fa, 50)), 'first_audio_ms_p95': float(np.percentile(fa, 95)),
              'completion_ms_p50': float(np.percentile(ct, 50)), 'completion_ms_p95': float(np.percentile(ct, 95)),
              'frames_mean': float(np.mean([r['frames'] for r in ok])), 'audio_s': audio_s,
              'rtf_aggregate': (T1 - T0) / max(audio_s, 1e-9)}
        sb = ctypes.create_string_buffer(1024)
        L.vnh_stats(h, sb, 1024)
        lv['engine'] = json.loads(sb.value.decode())
        print(json.dumps(lv), flush=True)
        res['levels'].append(lv)
        base += n
    L.vnh_close(h)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
