"""Correctness of the continuous-batching scheduler vs the vendor fp32 reference (same seed).
A: B=1 through the scheduler == vendor tokens.  B: 4 concurrent rows == their solo runs (batch invariance).
Also reports PCM agreement for A (batched exec-masked Mimi vs vendor streaming Mimi)."""
import json, os, queue, sys, threading, time
sys.path.insert(0, 'reference')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import torch
torch.set_num_threads(int(os.environ.get('T', '2')))
from adapters_native.kyutai_reference import Backend
b = Backend('assets/kyutai', 'cpu', 'float32')
tts = b.tts
texts = [json.loads(l)['text'] for l in open('reference/fixtures/load-en.jsonl')][:4]
settings = {'padding_between': 1}

def vendor(seed, text):
    torch.manual_seed(seed)
    entries = tts.prepare_script([text], padding_between=1)
    pcm = []
    idx = [0]
    def on_frame(frame):
        idx[0] += 1
        if idx[0] <= tts.delay_steps: return
        pcm.append(tts.mimi.decode(frame[:, 1:, :])[0, 0].clone())
    with torch.no_grad(), tts.mimi.streaming(1):
        res = tts.generate([entries], [b.condition], on_frame=on_frame)
    return torch.cat(res.frames, -1)[0], torch.cat(pcm)

t0 = time.time(); ref_frames, ref_pcm = vendor(0, texts[0]); print('vendor', time.time() - t0, flush=True)
import engine, batched
if os.environ.get('MM_LOAD') == 'bf16':   # engine built from a separate bf16-loaded model (no fp32 copy)
    b2 = Backend('assets/kyutai', 'cpu', 'bfloat16')
    tts = b2.tts
import resource
eng = engine.HybridEngine(tts, b.condition, free_fp32=True)
sch = batched.Scheduler(tts, eng, b.condition, max_batch=4)
print(json.dumps({'load': os.environ.get('MM_LOAD', 'fp32'), 'lm_dtype': str(tts.lm.dtype), 'maxrss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}), flush=True)
import mimi_fast
print(json.dumps({'mimi_patched_layers': getattr(sch, 'mimi_patched', 0), 'convtr_rel_err': mimi_fast.check(tts.mimi)}), flush=True)

def run(jobs):
    outs = []
    for seed, text in jobs:
        q = queue.Queue(); outs.append(q)
        sch.submit({'seed': seed, 'text': text, 'settings': settings, '_record': True}, q, threading.Event())
    res = []
    for q in outs:
        pcm, frames = [], None
        while True:
            kind, v = q.get()
            if kind == 'audio': pcm.append(v)
            elif kind == 'frames': frames = v
            elif kind == 'done': break
            else: raise v
        res.append((frames, b''.join(pcm)))
    return res

t0 = time.time(); (f1, p1), = run([(0, texts[0])]); t1 = time.time() - t0
same = f1.shape == ref_frames.shape and bool(torch.equal(f1, ref_frames))
import numpy as np
mine = np.frombuffer(p1, dtype=np.int16).astype(np.float64) / 32768
refq = np.clip(np.round(ref_pcm.double().numpy() * 32768), -32768, 32767) / 32768
n = min(len(mine), len(refq)); err = mine[:n] - refq[:n]
snr = 10 * np.log10((refq[:n] ** 2).sum() / max((err ** 2).sum(), 1e-30))
out = {'A_b1_tokens_identical_to_vendor': same, 'A_frames': list(f1.shape), 'A_ref_frames': list(ref_frames.shape),
       'A_pcm_samples': [len(mine), len(refq)], 'A_pcm_max_abs': float(np.abs(err).max()), 'A_pcm_snr_db': float(snr), 'A_wall_s': round(t1, 2)}
print(json.dumps(out), flush=True)
solo = [run([(s, t)])[0][0] for s, t in [(11, texts[1]), (12, texts[2]), (13, texts[3])]]
t0 = time.time(); multi = run([(0, texts[0]), (11, texts[1]), (12, texts[2]), (13, texts[3])]); t4 = time.time() - t0
inv = [bool(torch.equal(multi[0][0], f1))] + [bool(torch.equal(m[0], s)) for m, s in zip(multi[1:], solo)]
out.update(B_batch4_rows_identical_to_solo=inv, B_wall_s=round(t4, 2), B_frames=[int(m[0].shape[-1]) for m in multi])
print(json.dumps(out), flush=True)
json.dump(out, open(os.environ.get('OUT', 'batched.json'), 'w'), indent=1)
os._exit(0)
