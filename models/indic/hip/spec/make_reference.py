"""Vendor reference transcripts: TorchScript preprocessor + ORT CPU EP encoder/CTC (model_onnx.py:58-84 path), FP32.

Usage: python make_reference.py ASSETS FIXTURES_DIR OUT_JSON [threads]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

assets, fixdir, out = Path(sys.argv[1]) / 'assets', Path(sys.argv[2]), Path(sys.argv[3])
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 8
torch.set_num_threads(threads)
so = ort.SessionOptions(); so.intra_op_num_threads = threads
pre = torch.jit.load(str(assets / 'preprocessor.ts'), map_location='cpu').eval()
enc = ort.InferenceSession(str(assets / 'encoder.onnx'), so, providers=['CPUExecutionProvider'])
ctc = ort.InferenceSession(str(assets / 'ctc_decoder.onnx'), so, providers=['CPUExecutionProvider'])
masks = json.loads((assets / 'language_masks.json').read_text())
vocab = json.loads((assets / 'vocab.json').read_text())['hi']
res = {}
t0 = time.time()
for line in (fixdir / 'fixtures.jsonl').read_text().splitlines():
    r = json.loads(line)
    wav, sr = sf.read(str(fixdir / r['audio_path']), dtype='int16')
    x = torch.from_numpy(wav.astype(np.float32) / 32768).unsqueeze(0)
    with torch.inference_mode():
        f, fl = pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
        o, ol = enc.run(['outputs', 'encoded_lengths'], {'audio_signal': f.numpy(), 'length': fl.numpy()})
        lp = torch.from_numpy(ctc.run(['logprobs'], {'encoder_output': o})[0][:, :, masks['hi']]).log_softmax(dim=-1)
        idx = torch.unique_consecutive(torch.argmax(lp[0], dim=-1), dim=-1)
        hyp = ''.join([vocab[i] for i in idx if i != 256]).replace('▁', ' ').strip()
    res[r['id']] = {'text': hyp, 'sha256': hashlib.sha256(hyp.encode()).hexdigest(), 'frames': int(ol[0]),
                    'duration_s': r['duration_s'], 'reference': r['text']}
out.write_text(json.dumps({'engine': 'vendor ORT CPU EP FP32 (ort %s, torch %s)' % (ort.__version__, torch.__version__),
                           'threads': threads, 'seconds': time.time() - t0, 'items': res}, ensure_ascii=False, indent=1))
print('reference items', len(res), 'seconds', round(time.time() - t0, 1))
