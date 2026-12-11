#!/usr/bin/env python3
"""Build the kokoro plugin pack directory (models/kokoro/backend.h) from an upstream snapshot. Device/build host only.

  python make_pack.py --assets <hexgrad/Kokoro-82M snapshot> --out <pack dir> [--voices all|af_heart,...]

Writes kokoro.bin/.idx (export_weights.py: weight_norm folded), config.json, voices/<name>.f32 (510 x 256 float32 LE,
the upstream voices/<name>.pt), misaki_helper.py (the out-of-process front end) and manifest.json with the SHA-256 of
every file and the pinned revision. The plugin refuses a pack whose files do not match the manifest.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REVISION = 'f3ff3571791e39611d31c381e3a41a3af07b4987'


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--voices', default='all')
    a = ap.parse_args()
    src, out = Path(a.assets), Path(a.out)
    (out / 'voices').mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    if not (out / 'kokoro.bin').exists():
        subprocess.run([sys.executable, str(here / 'export_weights.py'), '--assets', str(src), '--out', str(out / 'kokoro')], check=True)
    shutil.copyfile(src / 'config.json', out / 'config.json')
    shutil.copyfile(here.parent.parent / 'frontend' / 'misaki_helper.py', out / 'misaki_helper.py')
    names = sorted(p.stem for p in (src / 'voices').glob('*.pt')) if a.voices == 'all' else a.voices.split(',')
    for n in names:
        v = torch.load(src / 'voices' / (n + '.pt'), map_location='cpu', weights_only=True).float().numpy()
        v = np.ascontiguousarray(v.reshape(-1, 256), dtype='<f4')
        assert v.shape == (510, 256), (n, v.shape)
        (out / 'voices' / (n + '.f32')).write_bytes(v.tobytes())
    files = {}
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name != 'manifest.json':
            files[str(p.relative_to(out))] = sha256(p)
    (out / 'manifest.json').write_text(json.dumps({'model': 'hexgrad/Kokoro-82M', 'revision': REVISION, 'files': files}, indent=1))
    print(json.dumps({'pack': str(out), 'files': len(files), 'voices': len(names)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
