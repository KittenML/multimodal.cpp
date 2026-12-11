#!/usr/bin/env python3
"""Build the kokoro plugin pack for the CPU backend (lanes/KOKORO-PLUGIN-LAYOUT.md rule 5). Build/device host only.

  python make_cpu_pack.py --assets <hexgrad/Kokoro-82M snapshot> --conv <kokoro_convert.py output> --out <pack dir>
                          [--voices all|af_heart,...]

Shared part: config.json (vocab), voices/<name>.f32 (510 x 256 float32 LE = upstream voices/<name>.pt),
misaki_helper.py (the out-of-process front end, models/kokoro/frontend). CPU part (prefixed cpu/): kokoro_fp32_arch.json
+ kokoro_fp32.bin (models/kokoro/cpu/tools/kokoro_convert.py: weight_norm folded exactly as torch). manifest.json holds
the SHA-256 of every file and the pinned revision; the plugin refuses a pack whose files do not match it.
"""
import argparse, hashlib, json, os, shutil, sys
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
    ap.add_argument('--conv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--voices', default='all')
    a = ap.parse_args()
    src, conv, out = Path(a.assets), Path(a.conv), Path(a.out)
    (out / 'voices').mkdir(parents=True, exist_ok=True)
    (out / 'cpu').mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    cfg = src / 'config.json'
    if not cfg.exists():
        cfg = next(src.rglob('config.json'))
    shutil.copyfile(cfg, out / 'config.json')
    shutil.copyfile(here.parent.parent / 'frontend' / 'misaki_helper.py', out / 'misaki_helper.py')
    # kokoro-cpu: the lean helper (same protocol, KPipeline text path without torch; g2p_lite_check.py)
    shutil.copyfile(here.parent / 'frontend' / 'misaki_lite_helper.py', out / 'cpu' / 'misaki_lite_helper.py')
    for f in ('g2p-requirements.lock.txt', 'setup_g2p_env.sh'):
        shutil.copyfile(here.parent / 'frontend' / f, out / 'cpu' / f)
    for f in ('kokoro_fp32_arch.json', 'kokoro_fp32.bin'):
        dst = out / 'cpu' / f
        if dst.exists():
            dst.unlink()
        try:
            os.link(conv / f, dst)  # same filesystem: no copy
        except OSError:
            shutil.copyfile(conv / f, dst)
    vdir = src / 'voices'
    if not vdir.exists():
        vdir = next(p for p in src.rglob('voices') if p.is_dir())
    names = sorted(p.stem for p in vdir.glob('*.pt')) if a.voices == 'all' else a.voices.split(',')
    for n in names:
        v = torch.load(vdir / (n + '.pt'), map_location='cpu', weights_only=True).float().numpy()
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
