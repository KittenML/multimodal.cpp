"""Vendor reference transcripts per language (runs ON the host, cwd=/work/board, vendor venv).

The unchanged vendor model_onnx.py (IndicASRModel) at batch 1, as in the board recipe, with the ONNX sessions on
  --provider cpu        ORT CPU EP FP32 (the gate-E quality reference, plan quality strategy 1)
  --provider cuda-f32   ORT CUDA EP, use_tf32=0 (A/A arm b: F32-class floor)
  --provider cuda-tf32  ORT CUDA EP, use_tf32=1 (A/A arm a: the registered T32 row's precision)
Writes <out>/<provider>-<decoding>-<lang>.json = {"meta": {...}, "text": {fixture id: transcript}}. Resumable.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('/work/fleurs6'))
    ap.add_argument('--langs', default='hi,bn,ta,te,mr,ur')
    ap.add_argument('--split', default='test')
    ap.add_argument('--decoding', default='ctc')
    ap.add_argument('--provider', default='cpu')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--assets', default='/work/indic-assets')
    ap.add_argument('--out', type=Path, default=Path('/work/ref6'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--quantize-bits', type=int, default=0,
                    help='negative control: round the log-mel features to 2^bits levels per utterance (min..max)')
    ap.add_argument('--tag', default='', help='suffix for the output file names (controls)')
    a = ap.parse_args()
    import onnxruntime as ort
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, '/work/board')
    from asr.worker import pcm_from_wav
    from indic.common import PINS
    spec = importlib.util.spec_from_file_location('vendor', str(Path(a.assets) / 'model_onnx.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if a.provider == 'cpu':
        provs = ['CPUExecutionProvider']
    else:
        provs = [('CUDAExecutionProvider', {'use_tf32': '1' if a.provider == 'cuda-tf32' else '0',
                                            'cudnn_conv1d_pad_to_nc1d': '1'}), 'CPUExecutionProvider']

    def cs(path, providers=None):
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        return ort.InferenceSession(path, sess_options=so, providers=provs)
    mod.ort = SimpleNamespace(InferenceSession=cs)
    model = mod.IndicASRModel(mod.IndicASRConfig(ts_folder=a.assets, **PINS['config']))
    model.eval()
    if a.quantize_bits:
        pre = model.models['preprocessor']
        levels = (1 << a.quantize_bits) - 1

        class Quantised(torch.nn.Module):
            def forward(self, input_signal, length):
                f, l = pre(input_signal=input_signal, length=length)
                lo = f.amin(dim=(1, 2), keepdim=True)
                hi = f.amax(dim=(1, 2), keepdim=True)
                q = torch.round((f - lo) / (hi - lo) * levels)
                return q / levels * (hi - lo) + lo, l
        model.models['preprocessor'] = Quantised()
    a.out.mkdir(parents=True, exist_ok=True)
    for lang in a.langs.split(','):
        fx = [json.loads(l) for l in (a.root / lang / f'{a.split}.jsonl').read_text(encoding='utf-8').splitlines()]
        if a.limit:
            fx = fx[:a.limit]
        p = a.out / f'{a.provider}{a.tag}-{a.decoding}-{lang}{"-" + a.split if a.split != "test" else ""}.json'
        try:
            if p.exists() and len(json.loads(p.read_text(encoding='utf-8'))['text']) == len(fx):
                print('skip', p, flush=True)
                continue
        except ValueError:
            pass
        txt, t0 = {}, time.time()
        with torch.inference_mode():
            for f in fx:
                pcm = pcm_from_wav((a.root / lang / f['audio_path']).read_bytes())[0]
                w = torch.from_numpy(np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768).unsqueeze(0)
                txt[f['id']] = model(w, lang, a.decoding)
        meta = {'provider': a.provider, 'tag': a.tag, 'quantize_bits': a.quantize_bits, 'decoding': a.decoding,
                'lang': lang, 'split': a.split, 'n': len(fx),
                'seconds': round(time.time() - t0, 1), 'threads': a.threads, 'ort': ort.__version__,
                'vendor': 'model_onnx.py IndicASRModel, batch 1, unchanged'}
        tmp = p.with_suffix('.partial')
        tmp.write_text(json.dumps({'meta': meta, 'text': txt}, ensure_ascii=False), encoding='utf-8')
        tmp.replace(p)
        print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
