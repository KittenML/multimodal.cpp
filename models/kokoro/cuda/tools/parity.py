#!/usr/bin/env python3
"""Fast correctness check: kokoro-hip engine vs the PyTorch-ROCm reference (kokoro==0.9.4, fp32) on the same GPU.

Mode A (forced): reference durations and the reference's own SineGen noise are fed to the engine, so the
outputs must agree to fp32 rounding (reports max abs error and SNR of the difference).
Mode B (free): engine computes its own durations (reference noise still injected) -> duration agreement.
Device host only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kokoro_vc import Engine, FrontEnd  # noqa: E402


def snr_db(ref, x):
    n = min(len(ref), len(x))
    ref, x = ref[:n].astype(np.float64), x[:n].astype(np.float64)
    e = np.sum((ref - x) ** 2)
    return float('inf') if e == 0 else 10 * np.log10(np.sum(ref ** 2) / e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--fixtures', required=True)
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from kokoro import KModel
    root = Path(a.assets)
    model = KModel(repo_id='hexgrad/Kokoro-82M', config=str(root / 'config.json'), model=str(root / 'kokoro-v1_0.pth')).to('cuda').eval()
    fe = FrontEnd(a.assets)
    eng = Engine(a.lib, a.weights)
    texts = [json.loads(l)['text'] for l in open(a.fixtures)][: a.n]
    rows = []
    orig = torch.randn_like
    for ti, text in enumerate(texts):
        for si, (ps, ids, ref) in enumerate(fe.segments(text)):
            rec = []

            def rl(x, *args, **kw):
                y = orig(x, *args, **kw)
                if x.dim() == 3 and x.shape[-1] == 9:
                    rec.append(y.detach().float().cpu().numpy()[0])
                return y
            torch.manual_seed(0)
            torch.randn_like = rl
            try:
                with torch.inference_mode():
                    t0 = time.perf_counter()
                    audio, dur = model.forward_with_tokens(torch.LongTensor([ids]).cuda(), torch.from_numpy(ref).reshape(1, 256).cuda(), 1.0)
                    torch.cuda.synchronize()
                    t_ref = time.perf_counter() - t0
            finally:
                torch.randn_like = orig
            ra = audio.float().cpu().numpy()
            rdur = dur.cpu().numpy().astype(np.int32).reshape(-1)
            noise = rec[0].reshape(-1)
            t0 = time.perf_counter()
            (ea, ef), = eng.synth([(ids, ref, 1.0, 0)], ext_noise=noise, forced_dur=rdur)
            t_eng = time.perf_counter() - t0
            (fa, ff), = eng.synth([(ids, ref, 1.0, 0)], ext_noise=noise if 0 else None)
            row = {'text': ti, 'seg': si, 'ntok': len(ids), 'frames_ref': int(rdur.sum()), 'frames_free': ff,
                   'len_ref': len(ra), 'len_eng': len(ea), 'maxabs_forced': float(np.max(np.abs(ra[:len(ea)] - ea[:len(ra)]))),
                   'snr_db_forced': snr_db(ra, ea), 'rms_ref': float(np.sqrt(np.mean(ra.astype(np.float64) ** 2))),
                   't_ref_ms': t_ref * 1e3, 't_eng_ms': t_eng * 1e3}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if ti == 0 and si == 0:
                np.save(Path(a.out) / 'ref0.npy', ra)
                np.save(Path(a.out) / 'eng0_forced.npy', ea)
                np.save(Path(a.out) / 'eng0_free.npy', fa)
    Path(a.out, 'parity.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
