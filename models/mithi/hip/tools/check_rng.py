"""Torch-exact RNG check for the native engine (run in the torch-ROCm env on the device; the engine runs in a separate
process through mithi_cli, so the two HIP runtimes never share a process).

  python check_rng.py --cli build/.../mithi_cli --pack work/ml/pack --out rng.json

Checks (bit equality, float32):
  1. the writer sampler noise: element i of the k-th exponential_ call after manual_seed(seed) on a 256-element tensor
     (what torch.multinomial(p, 1) divides by) == mk::torch_exponential(Philox uniform4(seed, i, 4k).x);
  2. the SineGen noise: torch.randn of n elements at generator offset `off` == mk::k_randn_probe (grid-stride layout).
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def gen_at(seed, off):
    g = torch.Generator(device='cuda')
    g.manual_seed(seed)
    if hasattr(g, 'set_offset'):
        g.set_offset(off)
    else:
        st = g.get_state().clone()
        st[8:16] = torch.tensor([off], dtype=torch.int64).view(torch.uint8)
        g.set_state(st)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cli', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--draws', type=int, default=64)
    a = ap.parse_args()
    res = {}
    tmp = Path(a.out).with_suffix('.cli.json')
    for seed in (0, 346152860, 1001):
        for n, off in ((9 * 600 * 7, 4 * 37 + 4), (9 * 600 * 287, 4 * 1203 + 4), (9 * 600 * 1201, 8)):
            subprocess.run([a.cli, 'rng', '--pack', a.pack, '--seed', str(seed), '--draws', str(a.draws), '--randn-n', str(n),
                            '--randn-off', str(off), '--out', str(tmp)], check=True)
            j = json.loads(tmp.read_text())
            ex = np.array(j['expo'], np.float32).reshape(a.draws, 256)
            g = torch.Generator(device='cuda')
            g.manual_seed(seed)
            t = torch.empty(256, device='cuda')
            ref = np.stack([t.exponential_(1, generator=g).cpu().numpy().copy() for _ in range(a.draws)])
            rn = np.array(j['randn'], np.float32)
            g2 = gen_at(seed, off)
            rref = torch.empty(n, device='cuda').normal_(generator=g2).cpu().numpy()
            key = f'seed{seed}_n{n}_off{off}'
            res[key] = dict(expo_equal=int((ex == ref).sum()), expo_total=int(ex.size), expo_maxdiff=float(np.abs(ex - ref).max()),
                            randn_equal=int((rn == rref).sum()), randn_total=int(n), randn_maxdiff=float(np.abs(rn - rref).max()),
                            first_randn_mismatch=int(np.argmax(rn != rref)) if (rn != rref).any() else None)
            print(key, json.dumps(res[key]))
    res['info'] = j['info']
    res['torch'] = torch.__version__
    res['torch_props'] = dict(mpc=torch.cuda.get_device_properties(0).multi_processor_count,
                              max_threads_mp=torch.cuda.get_device_properties(0).max_threads_per_multi_processor)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
