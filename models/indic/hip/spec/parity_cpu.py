"""CPU parity: vendor pipeline (TorchScript preprocessor + ORT CPU encoder/ctc) vs the PyTorch spec.

Usage: python parity_cpu.py ASSETS FIXTURES_DIR N OUT_JSON
Writes per-clip encoder max-abs/rel error, frame-argmax agreement and transcript identity.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastconformer as fc  # noqa: E402

assets, fixdir, n, out_path = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(8)
A = Path(assets) / 'assets'
pre = torch.jit.load(str(A / 'preprocessor.ts'), map_location='cpu').eval()
so = ort.SessionOptions(); so.intra_op_num_threads = 8
enc_s = ort.InferenceSession(str(A / 'encoder.onnx'), so, providers=['CPUExecutionProvider'])
ctc_s = ort.InferenceSession(str(A / 'ctc_decoder.onnx'), so, providers=['CPUExecutionProvider'])
cols = fc.language_columns(str(A), 'hi')
t0 = time.time()
enc, head, vocab = fc.build(str(A), 'hi')
print('spec load s', round(time.time() - t0, 1), flush=True)
rows = [json.loads(l) for l in (fixdir / 'fixtures.jsonl').read_text().splitlines()][:n]
res = []
for r in rows:
    wav, sr = sf.read(str(fixdir / r['audio_path']), dtype='int16')
    x = torch.from_numpy(wav.astype(np.float32) / 32768).unsqueeze(0)
    with torch.inference_mode():
        feats, flen = pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
        o, ol = enc_s.run(['outputs', 'encoded_lengths'], {'audio_signal': feats.numpy(), 'length': flen.numpy()})
        logits = ctc_s.run(['logprobs'], {'encoder_output': o})[0][:, :, cols]
        lp = torch.from_numpy(logits).log_softmax(-1)
        ids_ref = torch.argmax(lp[0], -1).numpy()
        ref_text = fc.ctc_text(ids_ref, vocab)
        y, yl = enc(feats, flen)
        y = y.numpy()                               # (1, T, 1024)
        o_t = o.transpose(0, 2, 1)
        lg = head(torch.from_numpy(y)).numpy()[0]
        ids = lg.argmax(-1)
        text = fc.ctc_text(ids, vocab)
    err = np.abs(y - o_t)
    res.append({'id': r['id'], 'frames': int(ol[0]), 'spec_frames': int(yl[0]), 'enc_max_abs': float(err.max()),
                'enc_rel': float(err.max() / np.abs(o_t).max()), 'argmax_agree': float((ids == ids_ref).mean()),
                'text_equal': text == ref_text, 'ref_text': ref_text, 'spec_text': text,
                'feat_shape': list(feats.shape)})
    print(json.dumps({k: res[-1][k] for k in ('id', 'frames', 'enc_max_abs', 'enc_rel', 'argmax_agree', 'text_equal')}), flush=True)
Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('ALL_TEXT_EQUAL', all(x['text_equal'] for x in res), 'max_rel', max(x['enc_rel'] for x in res))
