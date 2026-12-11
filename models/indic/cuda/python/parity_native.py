"""Parity of the native CUDA engine (PCM in, transcript out) against the vendor reference transcripts.

  python parity_native.py --lib libmm_indic.so --pack indic.safetensors --root /work/fleurs6 --ref /work/ref6 \
      --langs hi,bn,ta,te,mr,ur --decoding ctc --batch 1,16 --out parity.json [--features 4 --assets /work/indic-assets]

Reference files: <ref>/cpu-<decoding>-<lang>.json from ref_multi.py (vendor model_onnx.py on ORT CPU EP, FP32, batch
1). Reports per language: exact transcript matches, WER of both against the FLEURS text (board Indic normalisation),
and, with --features N, the native front end vs the vendor TorchScript preprocessor on N clips (rel-L2, frames).
Runs ON the rented host (cwd /work/board for the board's asr.common).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/work/board')
from mm_native import Native  # noqa: E402


def load_pcm(path):
    from asr.worker import pcm_from_wav
    pcm = pcm_from_wav(Path(path).read_bytes())[0]
    return np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--root', type=Path, default=Path('/work/fleurs6'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--ref', type=Path, default=Path('/work/ref6'))
    ap.add_argument('--ref-provider', default='cpu')
    ap.add_argument('--langs', default='hi,bn,ta,te,mr,ur')
    ap.add_argument('--decoding', default='ctc')
    ap.add_argument('--batch', default='1,16')
    ap.add_argument('--math', type=int, default=0)
    ap.add_argument('--fixed-rows', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--features', type=int, default=0)
    ap.add_argument('--assets', default='/work/indic-assets')
    ap.add_argument('--dump', type=Path, help='write our transcripts here (per batch size, per language)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from asr.common import INDIC_NORMALIZATION, edit_counts
    eng = Native(a.lib, a.pack, math=a.math, fixed_rows=a.fixed_rows)
    eng.pretune(4096)
    rep = {'decoding': a.decoding, 'math': a.math, 'fixed_rows': a.fixed_rows, 'ref_provider': a.ref_provider,
           'langs': {}, 'stats': None}
    dump = {}
    for lang in a.langs.split(','):
        fx = [json.loads(l) for l in (a.root / lang / f'{a.split}.jsonl').read_text().splitlines()]
        if a.limit:
            fx = fx[:a.limit]
        rp = a.ref / f'{a.ref_provider}-{a.decoding}-{lang}{"" if a.split == "test" else "-" + a.split}.json'
        ref = json.loads(rp.read_text())['text'] if rp.exists() else None
        pcms = [load_pcm(a.root / lang / f['audio_path']) for f in fx]
        L = {'n': len(fx), 'reference_file': str(rp) if ref else None}
        for bs in [int(b) for b in a.batch.split(',')]:
            hyp, t0 = [], time.time()
            for i in range(0, len(fx), bs):
                hyp += eng.transcribe(pcms[i:i + bs], [lang] * len(pcms[i:i + bs]), a.decoding)
            dt = time.time() - t0
            r = {'seconds': round(dt, 2)}
            tot = {'errors': 0, 'reference_words': 0}
            for f, h in zip(fx, hyp):
                ec = edit_counts(f['text'], h, INDIC_NORMALIZATION)
                tot['errors'] += ec['errors']
                tot['reference_words'] += ec['reference_words']
            r['wer_vs_fleurs'] = tot['errors'] / max(1, tot['reference_words'])
            if ref is not None:
                same = [ref.get(f['id']) == h for f, h in zip(fx, hyp)]
                r['exact_match'] = sum(same)
                r['exact_match_rate'] = sum(same) / len(fx)
                r['mismatch_ids'] = [f['id'] for f, s in zip(fx, same) if not s][:20]
                rt = {'errors': 0, 'reference_words': 0}
                for f in fx:
                    ec = edit_counts(f['text'], ref.get(f['id'], ''), INDIC_NORMALIZATION)
                    rt['errors'] += ec['errors']
                    rt['reference_words'] += ec['reference_words']
                r['ref_wer_vs_fleurs'] = rt['errors'] / max(1, rt['reference_words'])
            L[f'b{bs}'] = r
            dump.setdefault(f'b{bs}', {}).setdefault(lang, dict(zip([f['id'] for f in fx], hyp)))
            print(json.dumps({'lang': lang, 'batch': bs, **{k: v for k, v in r.items() if k != 'mismatch_ids'}}),
                  flush=True)
        bkeys = [k for k in L if k.startswith('b')]
        if len(bkeys) > 1:
            base = dump[bkeys[0]][lang]
            L['batch_identical'] = {k: sum(dump[k][lang][i] == base[i] for i in base) for k in bkeys[1:]}
        rep['langs'][lang] = L
    if a.features:
        import torch
        pre = torch.jit.load(str(Path(a.assets) / 'assets/preprocessor.ts'), map_location='cpu').eval()
        lang = a.langs.split(',')[0]
        fx = [json.loads(l) for l in (a.root / lang / f'{a.split}.jsonl').read_text().splitlines()][:a.features]
        fr = []
        for f in fx:
            x = load_pcm(a.root / lang / f['audio_path'])
            ours = eng.features(x)
            with torch.inference_mode():
                t = torch.from_numpy(x).unsqueeze(0)
                ref_f, ref_len = pre(input_signal=t, length=torch.tensor([t.shape[-1]]))
            rf = ref_f[0].numpy()
            Tl = int(ref_len[0])
            T = min(ours.shape[1], Tl)
            d = ours[:, :T] - rf[:, :T]
            fr.append({'id': f['id'], 'ours_T': int(ours.shape[1]), 'ref_T_valid': Tl, 'ref_T_tensor': int(rf.shape[1]),
                       'rel_l2': float(np.linalg.norm(d) / np.linalg.norm(rf[:, :T])), 'max_abs': float(np.abs(d).max()),
                       'ref_pad_tail_max_abs': float(np.abs(rf[:, Tl:]).max()) if rf.shape[1] > Tl else 0.0})
        rep['features_vs_torchscript_cpu'] = fr
        print(json.dumps(fr), flush=True)
    rep['stats'] = eng.stats()
    a.out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    if a.dump:
        a.dump.write_text(json.dumps(dump, ensure_ascii=False))


if __name__ == '__main__':
    main()
