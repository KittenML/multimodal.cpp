"""Parity + speed screen for the HIP depformer program against the pinned moshi depformer (S0, no claim).

1. Records real (text_token, transformer_out) pairs from a short reference generate (graphs off).
2. Teacher-forced parity: native frame -> tokens T and per-step logits; torch forward_depformer fed the same
   tokens -> reference logits. Reports max/mean |dlogit|, argmax agreement and KL(softmax(l/temp)) per step,
   next to the torch batch-1-vs-batch-B control (same model, same inputs, different batch).
3. Sampler check: 4000 draws of codebook 0 for one row vs the top-k softmax it should sample.
4. Speed: graph-captured native frame vs graph-captured upstream LMGen.depformer_step at B in {1,4,16,64}.
"""
import argparse
import json
import os
import sys
import time

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=12)
    p.add_argument('--batches', default='1,4,16,64')
    p.add_argument('--path', type=int, default=1, help='0 FFMA GEMV, 1 WMMA')
    p.add_argument('--skip-sampler', action='store_true')
    a = p.parse_args()
    sys.path.insert(0, os.getcwd())
    os.environ['NO_CUDA_GRAPH'] = '1'
    from adapters_native.kyutai_reference import Backend
    import moshi.models.lm as lmmod
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kdep as K

    b = Backend(a.assets, 'cuda', 'bfloat16')
    tts, lm = b.tts, b.tts.lm
    res = {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__}

    # 1. record real inputs
    rec = []
    orig = lmmod.LMGen.depformer_step

    def recorder(self, text_token, transformer_out):
        rec.append((text_token.clone(), transformer_out.clone()))
        return orig(self, text_token, transformer_out)
    lmmod.LMGen.depformer_step = recorder
    texts = ["Hello Jamie. Your reservation is scheduled for Monday at eleven.",
             "Please let us know if you need to change the time.",
             "The quick brown fox jumps over the lazy dog near the river bank.",
             "Kyutai text to speech running on an AMD Radeon graphics card."]
    torch.manual_seed(0)
    entries = [tts.prepare_script([t], padding_between=1) for t in texts]
    with torch.no_grad():
        tts.generate(entries, [b.condition] * 4)
    lmmod.LMGen.depformer_step = orig
    res['recorded_frames'] = len(rec)
    frames = rec[10:10 + a.frames]

    kd = K.KDep(lm, temp=tts.temp, top_k=250, seed=1234, path=a.path)
    res['path'] = a.path

    # 2. teacher-forced parity
    def torch_forced(text_token, tout, toks):
        B = text_token.shape[0]
        outs = []
        with torch.no_grad(), lm.depformer.streaming(B):
            prev = text_token
            for k in range(32):
                lg = lm.forward_depformer(k, prev[:, None, None], tout)
                outs.append(lg[:, 0, 0].float())
                prev = toks[:, k]
        return torch.stack(outs, 0)  # [32, B, 2048]

    temp = tts.temp
    stats = []
    ctrl = []
    with torch.no_grad():
        for tt, tout in frames:
            B = tt.shape[0]
            dbg = torch.empty(32, B, 2048, dtype=torch.float32, device=tout.device)
            toks = kd.frame(tt, tout, dbg_logits=dbg)
            torch.cuda.synchronize()
            ref = torch_forced(tt, tout, toks)
            # control: torch at batch 1 per row vs torch at batch B (numerical noise floor of bf16 batching)
            one = torch.cat([torch_forced(tt[i:i + 1], tout[i:i + 1], toks[i:i + 1]) for i in range(B)], 1)
            for name, x, y, sink in (('native_vs_torch', dbg, ref, stats), ('torch_b1_vs_torchB', one, ref, ctrl)):
                d = (x - y).abs()
                lp = torch.log_softmax(y / temp, -1)
                lq = torch.log_softmax(x / temp, -1)
                kl = (lp.exp() * (lp - lq)).sum(-1)              # [32, B]
                hy = -(lp.exp() * lp).sum(-1)
                hx = -(lq.exp() * lq).sum(-1)
                sink.append({'max_abs': d.max().item(), 'mean_abs': d.mean().item(),
                             'dH_mean': (hx - hy).mean().item(), 'H_ref_mean': hy.mean().item(),
                             'dlogit_mean_signed': (x - y).mean().item(),
                             'argmax_agree': (x.argmax(-1) == y.argmax(-1)).float().mean().item(),
                             'kl_mean': kl.mean().item(), 'kl_max': kl.max().item()})
    agg = lambda rows: {k: (max if k in ('max_abs', 'kl_max') else (lambda v: sum(v) / len(v)))([r[k] for r in rows])
                        for k in rows[0]}
    res['parity_native_vs_torch'] = agg(stats)
    res['parity_control_torch_b1_vs_torchB'] = agg(ctrl)
    print('parity', json.dumps(res['parity_native_vs_torch']), 'control', json.dumps(res['parity_control_torch_b1_vs_torchB']), flush=True)

    # 2b. batch invariance: row 0 alone (B=1) vs row 0 inside B=4 and B=16 with the same RNG counter
    with torch.no_grad():
        tt, tout = frames[0]
        inv = {}
        ref_l = ref_t = None
        for Bt in (1, 4, 16):
            tb = tt[:1].repeat(Bt); tob = tout[:1].repeat(Bt, 1, 1)
            if Bt > 1:
                tb[1:] = tt[1:2].repeat(Bt - 1) if tt.shape[0] > 1 else tb[1:]
                tob[1:] = (tout[1:2] if tout.shape[0] > 1 else tout[:1]).repeat(Bt - 1, 1, 1) * 1.01
            kd.ctr.fill_(77)
            dbg = torch.empty(32, Bt, 2048, dtype=torch.float32, device=tout.device)
            toks = kd.frame(tb, tob, dbg_logits=dbg)
            torch.cuda.synchronize()
            if ref_l is None:
                ref_l, ref_t = dbg[:, 0].clone(), toks[0].clone()
            else:
                inv[f'B{Bt}'] = {'logits_bit_identical': bool(torch.equal(dbg[:, 0], ref_l)),
                                 'max_abs': (dbg[:, 0] - ref_l).abs().max().item(),
                                 'tokens_identical': bool(torch.equal(toks[0], ref_t))}
        res['batch_invariance_row0'] = inv
        print('batch invariance', json.dumps(inv), flush=True)

    # 3. sampler distribution: codebook 0 of row 0, 4000 draws
    with torch.no_grad():
      if not a.skip_sampler:
            tt, tout = frames[0]
            tt1, tout1 = tt[:1], tout[:1]
            dbg = torch.empty(32, 1, 2048, dtype=torch.float32, device=tout.device)
            counts = torch.zeros(2048, device=tout.device)
            for _ in range(4000):
                toks = kd.frame(tt1, tout1, dbg_logits=dbg)
                counts[toks[0, 0]] += 1
            l0 = dbg[0, 0]
            pr = torch.softmax(l0 / temp, -1)
            v, idx = torch.topk(pr, 250)
            target = torch.zeros_like(pr); target[idx] = v / v.sum()
            emp = counts / counts.sum()
            res['sampler_tvd_4000'] = 0.5 * (emp - target).abs().sum().item()
            # same-size control: torch's own sampler on the same logits
            from moshi.utils.sampling import sample_token
            c2 = torch.zeros(2048, device=tout.device)
            for _ in range(4000):
                c2[sample_token(l0[None], True, temp, 250)[0]] += 1
            res['sampler_tvd_4000_torch_control'] = 0.5 * (c2 / c2.sum() - target).abs().sum().item()
            print('sampler tvd', res['sampler_tvd_4000'], 'torch control', res['sampler_tvd_4000_torch_control'], flush=True)

    # 4. speed, graph-captured both sides
    os.environ['NO_CUDA_GRAPH'] = '0'
    gen = lmmod.LMGen(lm, temp=temp, temp_text=temp, top_k=250, cfg_coef=1.0)
    res['speed'] = []
    for B in [int(x) for x in a.batches.split(',')]:
        tt, tout = frames[0]
        tt = tt[:1].repeat(B); tout = tout[:1].repeat(B, 1, 1)
        row = {'B': B}
        for name, fn in (('native', lambda: kd.frame(tt, tout)), ('upstream', lambda: gen.depformer_step(tt, tout))):
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                fn()
            g.replay(); torch.cuda.synchronize()
            ts = []
            for _ in range(20):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts.sort()
            row[name + '_ms_p50'] = ts[10]
            row[name + '_ms_min'] = ts[0]
            del g
        row['speedup'] = row['upstream_ms_p50'] / row['native_ms_p50']
        res['speed'].append(row)
        print('speed', json.dumps(row), flush=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print('KDEP_TEST_DONE')


if __name__ == '__main__':
    main()
