"""Prepare FLEURS fixtures in the vendor Python environment.

Downloads google/fleurs @ 70bb2e84 (CC-BY-4.0) audio archives + TSVs for the plan's six gate languages and writes
16 kHz PCM16 WAV fixtures in the board's fixture schema (one JSONL per language and split):
  /work/fleurs6/<lang>/<split>.jsonl  (audio_path relative to /work/fleurs6/<lang>/)
Gate sets  = test (all recordings <= 30 s)                    -> quality (plan INDIC-03/32)
Speed pool = train + dev, 3.8-24.1 s (the board hi set range)  -> load levels (plan INDIC-00); never used for quality
Every file's sha256 is recorded; the selection is deterministic (sorted by sha256(seed:name)).
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

REPO, REV = 'google/fleurs', '70bb2e84b976b7e960aa89f1c648e09c59f894dd'
LANGS = {'hi': 'hi_in', 'bn': 'bn_in', 'ta': 'ta_in', 'te': 'te_in', 'mr': 'mr_in', 'ur': 'ur_pk'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fetch(name, cache):
    p = cache / name.replace('/', '__')
    if not p.exists():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}'
        tmp = p.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=600) as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        tmp.replace(p)
    return p


def rows_of(tsv):
    out = []
    for f in csv.reader(tsv.read_text().splitlines(), delimiter='\t', quoting=csv.QUOTE_NONE):
        if len(f) != 7:
            raise ValueError('unexpected FLEURS TSV schema')
        sid, name, raw, text, _, samples, gender = f
        out.append({'source_name': name, 'sentence_id': sid, 'text': text, 'frames': int(samples), 'gender': gender,
                    'raw_transcript_sha256': sha(raw.encode())})
    return out


def build(lang, code, split, cache, root, lo_s, hi_s, seed):
    tsv = fetch(f'data/{code}/{split}.tsv', cache)
    rows = [r for r in rows_of(tsv) if lo_s <= r['frames'] / 16000 <= hi_s]
    rows.sort(key=lambda r: sha(f'{seed}:{r["source_name"]}'.encode()))
    sel = {r['source_name']: r for r in rows}
    arc = fetch(f'data/{code}/audio/{split}.tar.gz', cache)
    d = root / lang / 'audio' / split
    d.mkdir(parents=True, exist_ok=True)
    found = {}
    with tarfile.open(arc, 'r:gz') as tar:
        for m in tar:
            p = PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or p.name not in sel or p.name in found:
                continue
            b = tar.extractfile(m).read()
            x, sr = sf.read(io.BytesIO(b), dtype='float64', always_2d=True)
            r = sel[p.name]
            if sr != 16000 or x.shape[1] != 1 or not np.isfinite(x).all() or np.abs(x).max() > 1:
                continue  # recorded as dropped below
            dst = d / p.name
            sf.write(dst, x, sr, subtype='PCM_16', format='WAV')
            r.update({'id': f'fleurs-{lang}-{split}-{p.stem}', 'language': lang, 'dataset': REPO, 'revision': REV,
                      'split': split, 'source_audio_sha256': sha(b), 'audio_path': f'audio/{split}/{p.name}',
                      'audio_sha256': sha(dst.read_bytes()), 'sample_rate': sr, 'duration_s': x.shape[0] / sr,
                      'transcript_sha256': sha(r['text'].encode())})
            found[p.name] = r
    out = [sel[n] for n in sel if n in found]
    fx = root / lang / f'{split}.jsonl'
    fx.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in out))
    return {'lang': lang, 'split': split, 'eligible': len(rows), 'written': len(out), 'dropped': len(rows) - len(out),
            'duration_s_total': round(sum(r['duration_s'] for r in out), 1), 'fixtures_sha256': sha(fx.read_bytes())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, default=Path('/work/fleurs-cache'))
    ap.add_argument('--root', type=Path, default=Path('/work/fleurs6'))
    ap.add_argument('--langs', default=','.join(LANGS))
    ap.add_argument('--splits', default='test,dev,train')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    rep = []
    for lang in a.langs.split(','):
        for split in a.splits.split(','):
            lo, hi = (0.0, 30.0) if split == 'test' else (3.8, 24.1)
            r = build(lang, LANGS[lang], split, a.cache, a.root, lo, hi, a.seed)
            print(json.dumps(r), flush=True)
            rep.append(r)
    (a.root / f'manifest-{a.splits.replace(",", "-")}.json').write_text(json.dumps(
        {'repo': REPO, 'revision': REV, 'license': 'CC-BY-4.0', 'seed': a.seed,
         'rules': {'test': 'all recordings <= 30 s (gate sets)', 'train/dev': '3.8-24.1 s (speed pool; board hi range)'},
         'sets': rep}, indent=1))


if __name__ == '__main__':
    main()
