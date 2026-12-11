"""Fused vendor_stream sampler vs the vendor's torch chain: support, distribution, greedy rows, speed.
Runs on the GPU host: python test_vs_sampler.py OUT.json"""
import json, statistics, sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, 'work/vn/code/src')
from vs_sampler import ext  # noqa: E402
from vieneu.v3_turbo_serve.fused import sample_gpu_rows  # noqa: E402

torch.manual_seed(0)
dev = 'cuda'
B, V, N = 64, 1024, 4000
logits = torch.randn(B, V, device=dev) * 3.0
counts = (torch.rand(B, V, device=dev) < 0.03).int()
penalty = torch.full((B, 1), 1.2, device=dev)
temperature = torch.full((B, 1), 0.8, device=dev)
top_k = torch.full((B, 1), 25, device=dev, dtype=torch.long)
top_p = torch.full((B, 1), 0.95, device=dev)
temperature[0:4] = 0.0                      # greedy rows
top_k[4:8] = 0; top_p[8:12] = 0.5; top_p[12:16] = 1.0; top_k[16:20] = 1; temperature[20:24] = 1.5
logits[24:28] *= 0.05                        # flat rows: nucleus binds before top-k


def vendor_penalised(lg):
    seen = counts > 0
    bent = torch.where(lg < 0, lg * penalty, lg / penalty)
    return torch.where(seen, bent, lg)


def ref_probs(lg):
    """Vendor kept-set distribution (fused.py:146-160 up to the multinomial input)."""
    lg = torch.nan_to_num(vendor_penalised(lg))
    scaled = lg / temperature.clamp(min=1e-6)
    s, idx = torch.sort(scaled, descending=True, dim=-1)
    kth = s.gather(1, (top_k - 1).clamp(0, V - 1))
    kth = torch.where(top_k > 0, kth, torch.full_like(kth, float('-inf')))
    pr = F.softmax(s, -1)
    drop = pr.cumsum(-1) > top_p
    drop[..., 1:] = drop[..., :-1].clone(); drop[..., 0] = False
    drop |= s < kth
    kept = torch.full_like(scaled, float('-inf')).scatter_(-1, idx, s.masked_fill(drop, float('-inf')))
    return F.softmax(kept, -1), torch.nan_to_num(vendor_penalised(logits)).argmax(-1)


rp, greedy = ref_probs(logits)
e = ext()
ctr = torch.zeros(B, dtype=torch.long, device=dev)
hist_f = torch.zeros(B, V, device=dev); hist_v = torch.zeros(B, V, device=dev)
for i in range(N):
    c = e.vs_sample(logits, counts, penalty, temperature, top_k, top_p, ctr, 1234567, 3)
    hist_f[torch.arange(B, device=dev), c] += 1
    cv = sample_gpu_rows(torch.nan_to_num(vendor_penalised(logits)), temperature, top_k, top_p)
    hist_v[torch.arange(B, device=dev), cv] += 1
pf, pv = hist_f / N, hist_v / N
tv_f = 0.5 * (pf - rp).abs().sum(-1)
tv_v = 0.5 * (pv - rp).abs().sum(-1)
outside = ((rp == 0) & (pf > 0)).sum().item()
greedy_ok = bool(torch.all(hist_f[:4].argmax(-1) == greedy[:4]) and torch.all(hist_f[:4].max(-1).values == N))
res = {'rows': B, 'draws': N, 'samples_outside_vendor_support': outside, 'greedy_rows_exact': greedy_ok,
       'tv_fused_vs_ref_mean': float(tv_f[4:].mean()), 'tv_fused_vs_ref_max': float(tv_f[4:].max()),
       'tv_vendor_vs_ref_mean': float(tv_v[4:].mean()), 'tv_vendor_vs_ref_max': float(tv_v[4:].max())}
print(json.dumps(res), flush=True)


def cap(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g


def tm(g, n=30):
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); s, en = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): g.replay()
    en.record(); torch.cuda.synchronize(); return s.elapsed_time(en) / n


tim = []
for b in (1, 16, 64):
    lg, cn = logits[:b].contiguous(), counts[:b].contiguous()
    pe, te, tk, tp, ct = penalty[:b].contiguous(), temperature[:b].contiguous(), top_k[:b].contiguous(), top_p[:b].contiguous(), ctr[:b].clone()
    def fused():
        for ch in range(16):
            e.vs_sample(lg, cn, pe, te, tk, tp, ct, 99, ch)
    def vend():
        for ch in range(16):
            x = torch.where(cn > 0, torch.where(lg < 0, lg * pe, lg / pe), lg)
            sample_gpu_rows(x, te, tk, tp)
    row = {'B': b, 'fused_x16_ms': statistics.median([tm(cap(fused)) for _ in range(3)]),
           'vendor_x16_ms': statistics.median([tm(cap(vend)) for _ in range(3)])}
    row['speedup'] = row['vendor_x16_ms'] / row['fused_x16_ms']
    tim.append(row); print(json.dumps(row), flush=True)
res['timing_penalise_plus_sample_x16'] = tim
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
