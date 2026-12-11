"""GPU parity on the XTX: Multimodal.cpp HIP engine vs the PyTorch spec (same GPU) vs vendor CPU reference transcripts.

Usage: python parity_gpu.py ASSETS PACK FIXTURES_DIR REF_JSON N OUT_JSON [--graph] [--batch B]
Reports per clip: frontend max rel err vs preprocessor.ts (GPU), encoder max rel err vs spec, frame-argmax
agreement, transcript identity vs the vendor CPU reference. With --batch B also runs packed batches of B.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'spec'))
import fastconformer as fc  # noqa: E402
from indic_hip import IndicHip, ctc_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('assets'); ap.add_argument('pack'); ap.add_argument('fixtures'); ap.add_argument('ref'); ap.add_argument('n', type=int)
ap.add_argument('out'); ap.add_argument('--graph', action='store_true'); ap.add_argument('--batch', type=int, default=0)
ap.add_argument('--spec', action='store_true', help='also compare against the PyTorch spec on GPU')
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
A = Path(a.assets) / 'assets'
ref = json.loads(Path(a.ref).read_text())['items']
eng = IndicHip(a.pack, 'hi', n3max=4096, bmax=64, tmax=2048, use_graph=a.graph, timing=not a.graph)
vocab = json.loads((A / 'vocab.json').read_text())['hi']
rows = [json.loads(l) for l in (Path(a.fixtures) / 'fixtures.jsonl').read_text().splitlines()][:a.n]
pcms = []
for r in rows:
    wav, _ = sf.read(str(Path(a.fixtures) / r['audio_path']), dtype='int16')
    pcms.append(wav.astype(np.float32) / 32768)
if a.spec:
    pre = torch.jit.load(str(A / 'preprocessor.ts'), map_location='cuda').eval()
    enc, head, _ = fc.build(str(A), 'hi', device='cuda')
res = []
for r, x in zip(rows, pcms):
    ids = eng.run([x])[0]
    text = ctc_text(ids, vocab)
    item = {'id': r['id'], 'T': int(len(ids)), 'text_equal_ref': text == ref[r['id']]['text'], 'stage_ms': eng.stage_ms()}
    if a.spec:
        with torch.inference_mode():
            xt = torch.from_numpy(x).unsqueeze(0).cuda()
            f, fl = pre(input_signal=xt, length=torch.tensor([x.shape[-1]], device='cuda'))
            y, _ = enc(f, fl)
            lg = head(y)[0]
            sids = lg.argmax(-1).cpu().numpy()
        nf = int(fl[0])
        x0 = eng.buffer('X0', nf * 80).reshape(nf, 80)
        fr = f[0].T.cpu().numpy()
        xe = eng.buffer('XN', len(ids) * 1024).reshape(len(ids), 1024)
        ys = y[0].cpu().numpy()
        item.update({'fe_max_abs': float(np.abs(x0 - fr).max()), 'enc_max_abs': float(np.abs(xe - ys).max()),
                     'enc_rel': float(np.abs(xe - ys).max() / np.abs(ys).max()), 'argmax_agree_spec': float((sids == ids).mean()),
                     'spec_text_equal_ref': ctc_text(sids, vocab) == ref[r['id']]['text']})
    res.append(item)
    print(json.dumps(item), flush=True)
summary = {'n': len(res), 'text_equal_ref': sum(x['text_equal_ref'] for x in res), 'graph': a.graph}
if a.batch:
    ok = 0
    t0 = time.time()
    for i in range(0, len(rows), a.batch):
        outs = eng.run(pcms[i:i + a.batch])
        for r, ids in zip(rows[i:i + a.batch], outs):
            ok += ctc_text(ids, vocab) == ref[r['id']]['text']
    summary.update({'batch': a.batch, 'batch_text_equal_ref': ok, 'batch_seconds': time.time() - t0})
summary['vram_bytes'] = eng.vram_bytes()
Path(a.out).write_text(json.dumps({'summary': summary, 'items': res}, indent=1))
print('SUMMARY', json.dumps(summary))
