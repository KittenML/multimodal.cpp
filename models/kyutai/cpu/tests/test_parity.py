"""Fast correctness check for the hybrid engine against the vendor fp32 CPU reference.

1. GEMV kernel vs torch fp32 F.linear on random activations (all model shapes), plus batch invariance.
2. Teacher-forced: replay the vendor's recorded backbone / depformer inputs through the C++ path and
   compare logits (max abs error, argmax agreement, top-25/top-250 set overlap).
3. Free-running, same seed: compare sampled text tokens and audio codes step by step.
Usage: python test_parity.py   (env T = threads, N = number of fixtures)
"""
import json, os, sys, time
sys.path.insert(0, 'reference')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
torch.set_num_threads(int(os.environ.get('T', '5')))
from adapters_native.kyutai_reference import Backend
import engine as eng_mod

out = {}
b = Backend('assets/kyutai', 'cpu', 'float32')
tts, lm = b.tts, b.tts.lm
vendor_ft, vendor_fd = lm.forward_text, lm.forward_depformer

# ---- 1. kernel check
ext = eng_mod.load_ext()
core = ext.KyutaiCpu()
gm = {}
for name, w in [('bb_in_proj', lm.transformer.layers[0].self_attn.in_projs[0].weight),
                ('bb_lin_out', lm.transformer.layers[0].gating.linear_out.weight),
                ('text_linear', lm.text_linear.weight),
                ('dep_lin_in', lm.depformer.layers[0].gating[3].linear_in.weight)]:
    x = torch.randn(4, w.shape[1])
    ref = F.linear(x, w.detach())
    got = core.gemv_test(w.detach(), x)
    got1 = torch.cat([core.gemv_test(w.detach(), x[i:i + 1]) for i in range(4)])
    gm[name] = dict(max_abs=float((ref - got).abs().max()), rel=float((ref - got).abs().max() / ref.abs().max()),
                    batch_invariant_bits=bool(torch.equal(got, got1)))
out['gemv'] = gm
print(json.dumps(gm), flush=True)

# ---- 2. record vendor run
rec = dict(ft=[], fd=[])
def rec_ft(seq, s=None, c=None):
    h, l = vendor_ft(seq, s, c); rec['ft'].append((seq.clone(), s, c, h.clone(), l.clone())); return h, l
def rec_fd(cb, seq, tout):
    l = vendor_fd(cb, seq, tout); rec['fd'].append((cb, seq.clone(), tout.clone(), l.clone())); return l
texts = [json.loads(l)['text'] for l in open('reference/fixtures/tuning-en.jsonl')][:int(os.environ.get('N', '2'))]

def run(seed, text):
    torch.manual_seed(seed)
    entries = tts.prepare_script([text], padding_between=1)
    t0 = time.perf_counter()
    with torch.no_grad():
        res = tts.generate([entries], [b.condition])
    return res, time.perf_counter() - t0

lm.forward_text, lm.forward_depformer = rec_ft, rec_fd
ref_res, ref_t = run(1234, texts[0])
lm.forward_text, lm.forward_depformer = vendor_ft, vendor_fd

engine = eng_mod.HybridEngine(tts, b.condition, free_fp32=False)
my_ft, my_fd = lm.forward_text, lm.forward_depformer

# Teacher-forced replay: fresh streaming context for the backbone state reset.
with torch.no_grad(), lm.streaming(1):
    errs_t, agree_t, errs_h = [], [], []
    for seq, s, c, h, l in rec['ft']:
        hh, ll = my_ft(seq, s, c)
        errs_t.append(float((ll - l).abs().max())); errs_h.append(float((hh - h).abs().max()))
        agree_t.append(bool(ll.argmax(-1).eq(l.argmax(-1)).all()))
    errs_d, agree_d, ov = [], [], []
    for cb, seq, tout, l in rec['fd']:
        ll = my_fd(cb, seq, tout)
        errs_d.append(float((ll - l).abs().max())); agree_d.append(bool(ll.argmax(-1).eq(l.argmax(-1)).all()))
        a = set(ll.view(-1).topk(250).indices.tolist()); r = set(l.view(-1).topk(250).indices.tolist())
        ov.append(len(a & r) / 250)
out['teacher_forced'] = dict(
    backbone_steps=len(errs_t), text_logit_max_abs=max(errs_t), hidden_max_abs=max(errs_h),
    text_argmax_agree=sum(agree_t) / len(agree_t),
    dep_substeps=len(errs_d), dep_logit_max_abs=max(errs_d), dep_logit_mean_max_abs=sum(errs_d) / len(errs_d),
    dep_argmax_agree=sum(agree_d) / len(agree_d), dep_top250_overlap_min=min(ov))
print(json.dumps(out['teacher_forced']), flush=True)

# ---- 3. free-running same seed
fr = []
for i, text in enumerate(texts):
    seed = 1234 + i
    lm.forward_text, lm.forward_depformer = vendor_ft, vendor_fd
    r_ref, t_ref = (ref_res, ref_t) if i == 0 else run(seed, text)
    lm.forward_text, lm.forward_depformer = my_ft, my_fd
    r_my, t_my = run(seed, text)
    a = torch.cat(r_ref.frames, -1)[0]; m = torch.cat(r_my.frames, -1)[0]
    n = min(a.shape[-1], m.shape[-1])
    diff = (a[:, :n] != m[:, :n]).any(0).nonzero()
    first = int(diff[0]) if len(diff) else None
    fr.append(dict(i=i, frames_ref=a.shape[-1], frames_my=m.shape[-1], first_divergent_frame=first,
                   identical=bool(first is None and a.shape == m.shape),
                   end_ref=r_ref.end_steps, end_my=r_my.end_steps, wall_ref_s=round(t_ref, 2), wall_my_s=round(t_my, 2)))
    print(json.dumps(fr[-1]), flush=True)
out['free_running'] = fr
json.dump(out, open(os.environ.get('OUT', 'parity.json'), 'w'), indent=1)
