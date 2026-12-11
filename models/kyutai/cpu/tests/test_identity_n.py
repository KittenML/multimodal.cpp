"""Same-seed identity at scale: vendor fp32 B=1 vs Multimodal.cpp scheduler at batch 4 on N fixtures.
Writes per-fixture WAVs for both arms (for WER/UTMOS/ECAPA scoring) and a JSON summary.
Usage: N=40 FIX=fixtures/quality-en-v1.jsonl OUT=runs/ident python test_identity_n.py"""
import json, os, queue, sys, threading, time, wave
from pathlib import Path
sys.path.insert(0, 'reference')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get('T', '4')))
from adapters_native.kyutai_reference import Backend
out = Path(os.environ.get('OUT', 'runs/ident')); (out / 'vendor').mkdir(parents=True, exist_ok=True); (out / 'multimodal').mkdir(exist_ok=True)
fx = [json.loads(l) for l in open('reference/' + os.environ.get('FIX', 'fixtures/quality-en-v1.jsonl'))][:int(os.environ.get('N', '40'))]
seed = int(os.environ.get('SEED', '0'))
b = Backend('assets/kyutai', 'cpu', 'float32'); tts = b.tts

def wav(path, pcm16_bytes):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm16_bytes)

from adapters.worker import pcm16
ref = {}
for f in fx:
    p = out / 'vendor' / f"{f['id']}.npz"
    if p.exists():
        z = np.load(p); ref[f['id']] = (torch.from_numpy(z['frames']), z['pcm'].tobytes()); continue
    torch.manual_seed(seed)
    entries = tts.prepare_script([f['text']], padding_between=1)
    pcm = []; idx = [0]
    def on_frame(frame):
        idx[0] += 1
        if idx[0] <= tts.delay_steps: return
        pcm.append(pcm16(tts.mimi.decode(frame[:, 1:, :])[0, 0]))
    with torch.no_grad(), tts.mimi.streaming(1):
        res = tts.generate([entries], [b.condition], on_frame=on_frame)
    frames = torch.cat(res.frames, -1)[0]; pb = b''.join(pcm)
    np.savez(p, frames=frames.numpy(), pcm=np.frombuffer(pb, dtype=np.int16))
    wav(out / 'vendor' / f"{f['id']}.wav", pb); ref[f['id']] = (frames, pb)
    print('vendor', f['id'], flush=True)
import engine, batched
eng = engine.HybridEngine(tts, b.condition, free_fp32=True)
sch = batched.Scheduler(tts, eng, b.condition, max_batch=4)
rows = []
for i in range(0, len(fx), 4):
    qs = []
    for f in fx[i:i + 4]:
        q = queue.Queue(); qs.append((f, q))
        sch.submit({'seed': seed, 'text': f['text'], 'settings': {'padding_between': 1}, '_record': True}, q, threading.Event())
    for f, q in qs:
        pcm, frames = [], None
        while True:
            kind, v = q.get()
            if kind == 'audio': pcm.append(v)
            elif kind == 'frames': frames = v
            elif kind == 'done': break
            else: raise v
        pb = b''.join(pcm); wav(out / 'multimodal' / f"{f['id']}.wav", pb)
        rf, rp = ref[f['id']]
        a = np.frombuffer(pb, dtype=np.int16).astype(np.float64); r = np.frombuffer(rp, dtype=np.int16).astype(np.float64)
        n = min(len(a), len(r)); err = a[:n] - r[:n]
        snr = 10 * np.log10((r[:n] ** 2).sum() / max((err ** 2).sum(), 1e-30))
        same = frames.shape == rf.shape and bool(torch.equal(frames, rf))
        if not same and frames.shape[-1] > 0:
            m = min(frames.shape[-1], rf.shape[-1]); d = (frames[:, :m] != rf[:, :m]).any(0).nonzero()
            first = int(d[0]) if len(d) else m
        else:
            first = None
        rows.append(dict(id=f['id'], tokens_identical=same, first_divergent_frame=first, frames=int(frames.shape[-1]),
                         ref_frames=int(rf.shape[-1]), pcm_len_equal=len(a) == len(r), pcm_max_abs_lsb=float(np.abs(err).max()) if n else None,
                         pcm_snr_db=float(snr)))
        print(json.dumps(rows[-1]), flush=True)
summ = dict(n=len(rows), tokens_identical=sum(r['tokens_identical'] for r in rows), pcm_len_equal=sum(r['pcm_len_equal'] for r in rows),
            min_snr_db=min(r['pcm_snr_db'] for r in rows), median_snr_db=float(np.median([r['pcm_snr_db'] for r in rows])),
            max_abs_lsb=max(r['pcm_max_abs_lsb'] for r in rows), seed=seed, regime='multimodal scheduler batch 4 (4 concurrent rows) vs vendor fp32 B=1')
print(json.dumps(summ), flush=True)
json.dump(dict(summary=summ, rows=rows), open(out / 'identity.json', 'w'), indent=1)
os._exit(0)
