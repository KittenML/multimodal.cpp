"""Kyutai TTS 1.6B step program for Multimodal.cpp (PyTorch-hosted reference).

One persistent engine serves every request:
  * per-row state lives in slot-indexed device tensors (self-attn ring KV, token delay cache,
    offsets), so rows join and leave between steps (continuous batching);
  * one CUDA graph per (row bucket, context bucket) for the backbone + text sampler, one per
    row bucket for the 32-step depformer + audio sampler, and one per row bucket for the
    token bookkeeping. Only the active prefix of slots is computed;
  * the voice cross-attention K/V is computed once and shared by every row (the reference
    stores a copy per row); cross attention runs as one [1, H, rows, D] attention call;
  * lead steps (all rows < delay_steps) skip the depformer like upstream tts.py does;
  * Mimi runs on prefix views of one slot-indexed state, one graph per row bucket.

Numerics: bf16 weights/activations, fp32 RMSNorm statistics and fp32 sampler logits, the same
moshi modules (and torch.compile kernels) as the reference for norms, projections, FFN and
embeddings. Batched GEMMs can produce different bytes from batch size one.
The text state machine is upstream's Python StateMachine (one host sync per step).
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import threading
import time
import typing as tp

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .attn_triton import decode_attention


def sample_topk(logits: torch.Tensor, temp: float, k: int) -> torch.Tensor:
    """moshi.utils.sampling.sample_token(use_sampling=True, top_k=k) on [rows, V] fp32 logits."""
    probs = torch.softmax(logits / temp, dim=-1)
    p, idx = torch.topk(probs, k, dim=-1)
    q = torch.empty_like(p).exponential_(1)
    choice = (p / q).argmax(dim=-1, keepdim=True)
    return idx.gather(-1, choice)[:, 0]


def slice_streaming_state(obj, m: int, B: int, _memo=None):
    """Prefix view of a moshi streaming state: every tensor with batch size B becomes [:m] (a view,
    so in-place updates reach the master). RingKVCache keeps batch on dim 1 of `cache`."""
    import copy
    from moshi.modules.transformer import RingKVCache
    from moshi.utils.compile import CUDAGraphed
    if isinstance(obj, dict):
        return {k: slice_streaming_state(v, m, B) for k, v in obj.items()}
    if isinstance(obj, torch.Tensor):
        return obj[:m] if obj.dim() >= 1 and obj.shape[0] == B else obj
    if isinstance(obj, RingKVCache):
        new = copy.copy(obj)
        new.cache = obj.cache[:, :m]
        if obj.end_offset.shape[0] == B:
            new.end_offset = obj.end_offset[:m]
        return new
    if dataclasses.is_dataclass(obj):
        new = copy.copy(obj)
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            if f.name == 'batch_size':
                setattr(new, f.name, m)
            elif isinstance(v, (torch.Tensor, RingKVCache)) or dataclasses.is_dataclass(v):
                setattr(new, f.name, slice_streaming_state(v, m, B))
            elif isinstance(v, CUDAGraphed):
                setattr(new, f.name, CUDAGraphed(v.func, disable=True))
        if isinstance(getattr(obj, 'exec_mask', None), torch.Tensor):
            new.exec_mask = obj.exec_mask[:m]
        if hasattr(obj, '_set_exec_mask_graphed'):
            new._set_exec_mask_graphed = None
        return new
    return obj


def pick_bucket(n: int, buckets: tp.Sequence[int]) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} rows exceed the largest bucket {buckets[-1]}")


@dataclasses.dataclass
class Row:
    rid: int
    slot: int
    fsm: tp.Any
    sink: tp.Callable[[str, tp.Any], None]   # sink(kind, payload): kind in audio/done/error
    n: int = 0                               # steps executed for this row
    frames: int = 0                          # PCM frames emitted
    t_admit: float = 0.0
    t_first_pcm: float = 0.0
    cancelled: bool = False


class KyutaiEngine:
    def __init__(self, tts, condition_attributes, *, b_max: int = 64,
                 buckets: tp.Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
                 t_buckets: tp.Sequence[int] = (128, 256, 500),
                 mimi_tiers: tp.Sequence[int] = (1, 4, 16, 64),
                 use_graphs: bool = True, max_steps: int = 3000, mimi_fast: bool = True,
                 triton_attn: bool = True, overlap_mimi: bool = True, lead_policy: bool = True,
                 lead_slack_s: float = 0.4, lead_max_k: int = 2, lead_rtf_cap: float = 0.6):
        torch.set_grad_enabled(False)
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(64, _dynamo.config.cache_size_limit)
        self.tts = tts
        lm = self.lm = tts.lm
        self.dev = lm.device
        self.dt = lm.dtype
        self.B = b_max
        self.buckets = [b for b in buckets if b <= b_max]
        if self.buckets[-1] != b_max:
            self.buckets.append(b_max)
        self.t_buckets = list(t_buckets)
        self.use_graphs = use_graphs
        self.mimi_fast = mimi_fast
        self.triton_attn = triton_attn
        self.overlap_mimi = overlap_mimi and use_graphs
        self.lead_policy = lead_policy
        self.lead_slack_s = lead_slack_s
        self.lead_max_k = lead_max_k
        self.lead_rtf_cap = lead_rtf_cap
        self._lead_run = 0
        self._t_full = None        # EMA of full-step wall time (s)
        self._t_lead = None        # EMA of lead-only-step wall time (s)
        self._t_step0 = None
        self._pend = None          # PCM of the previous step still being decoded on the Mimi stream
        self._deferred = []        # (row, kind, payload) to send after the pending PCM
        self._mimi_ev = None       # last Mimi decode event (guards its input buffers)
        self.max_steps = max_steps
        self.dim = lm.dim
        self.L = len(lm.transformer.layers)
        sa0 = lm.transformer.layers[0].self_attn
        self.H = sa0.num_heads
        self.D = self.dim // self.H
        assert sa0.kv_repeat == 1 and sa0.context == lm.context
        self.CAP = lm.context
        assert self.t_buckets[-1] == self.CAP
        self.nq = lm.num_codebooks
        self.dep_q = lm.dep_q
        self.delays_l = list(lm.delays)
        self.delays = torch.tensor(lm.delays, device=self.dev, dtype=torch.long)
        self.max_delay = max(lm.delays)
        self.CT = self.max_delay + 2
        self.delay_steps = tts.delay_steps
        self.final_padding = tts.final_padding
        self.temp = tts.temp
        self.sched = lm.depformer_weights_per_step_schedule or list(range(self.dep_q))
        self.zero_tok = lm.zero_token_id
        self.ungen_tok = lm.ungenerated_token_id
        dep0 = lm.depformer.layers[0].self_attn
        assert dep0.rope is None and dep0.kv_repeat == 1
        self.Ld = len(lm.depformer.layers)
        self.Hd = dep0.num_heads
        self.Dd = dep0.embed_dim // self.Hd
        assert not lm.is_streaming

        # Conditioning: sum (cfg/control LUTs) and one shared cross-attention K/V per layer.
        ct = lm.condition_provider.prepare_and_provide([condition_attributes])
        self.cond_sum = lm.fuser.get_sum(ct).to(self.dt)
        cross = lm.fuser.get_cross(ct).to(self.dt)
        self.cross_len = cross.shape[1]
        self.cross_kv = []
        for layer in lm.transformer.layers:
            k, v = layer.cross_attention._compute_cross_attention(cross, cross)
            self.cross_kv.append((k.contiguous(), v.contiguous()))

        dev, B = self.dev, self.B
        long = dict(device=dev, dtype=torch.long)
        self.kv = torch.zeros(self.L, 2, B, self.H, self.CAP, self.D, device=dev, dtype=self.dt)
        self.dkv = torch.zeros(self.Ld, 2, B, self.Hd, self.dep_q, self.Dd, device=dev, dtype=self.dt)
        self.tok_cache = torch.full((B, self.nq, self.CT), self.ungen_tok, **long)
        self.initial = lm._get_initial_token()[0, :, 0].clone()
        self.offsets = torch.zeros(B, **long)
        self.x_out = torch.zeros(B, 1, self.dim, device=dev, dtype=self.dt)
        self.text_tok = torch.zeros(B, **long)
        self.audio_tok = torch.full((B, self.dep_q), self.zero_tok, **long)
        self.frame = torch.full((B, self.nq), self.ungen_tok, **long)
        self.pos_j = torch.arange(self.CAP, **long)
        ar = torch.arange(self.dep_q, **long)
        # dmask[k] = keys 0..k visible: the reference's depformer ring (capacity 32) + causal mask.
        self.dmask = (ar[None, :] <= ar[:, None]).view(self.dep_q, 1, 1, 1, self.dep_q)
        self.dscale = 1.0 / float(self.Dd) ** 0.5
        self.exec_mask = torch.zeros(B, device=dev, dtype=torch.bool)
        self.exec_mask_h = torch.zeros(B, dtype=torch.bool).pin_memory()
        self.text_host = torch.zeros(B, dtype=torch.long).pin_memory()
        self.fsm_host = torch.zeros(B, dtype=torch.long).pin_memory()
        self.pcm_host = torch.zeros(B, 1920, dtype=torch.float32).pin_memory()
        self.debug_logits: list | None = None
        self.prof: dict | None = None   # phase -> seconds (synchronizing; screens only)

        # Mimi: one streaming state for all B slots, plus per-bucket *prefix views* of it (every
        # state tensor sliced [:m] along its batch dim), so a decode over the first m slots updates
        # the master in place and costs O(m), like the LM graphs. `mimi_tiers` is kept for
        # compatibility: only its last value (the slot count) is used.
        self.mimi = tts.mimi
        self.mimi.streaming_forever(B)
        self.mimi_master = self.mimi.get_streaming_state()
        self.mimi._stop_streaming()
        self.mimi_views = {m: slice_streaming_state(self.mimi_master, m, B) for m in self.buckets}
        self.mimi_codes = torch.zeros(B, self.dep_q, 1, **long)
        self.mimi_mask = torch.zeros(B, device=dev, dtype=torch.bool)
        self.mimi_mask_h = torch.zeros(B, dtype=torch.bool).pin_memory()
        self.mimi_pcm = torch.zeros(B, 1920, device=dev, dtype=torch.float32)
        self.mimi_graphs: dict = {}

        self.graphs: dict = {}
        self.pool = None
        self._lock = threading.Condition()
        self.pending: collections.deque = collections.deque()
        self.rows: dict[int, Row] = {}
        self.free = list(range(B))
        self._stop = False
        self.stats = collections.Counter()
        self._next_rid = 0

    # ------------------------------------------------------------------ device programs
    def _main(self, b: int, tb: int) -> None:
        lm = self.lm
        off = self.offsets[:b]
        is_init = off[:, None] <= self.delays[None, :]
        pos = (off % self.CT)[:, None, None].expand(b, self.nq, 1)
        inp = self.tok_cache[:b].gather(2, pos)
        inp = torch.where(is_init[..., None], self.initial[None, :, None], inp)
        x = None
        for cb in range(lm.num_audio_codebooks):
            e = lm.emb[cb](inp[:, cb + lm.audio_offset])
            x = e if x is None else x + e
        x = x + lm.text_emb(inp[:, 0])
        x = x + self.cond_sum.to(x)
        j = self.pos_j[:tb]
        p_j = off[:, None] - torch.remainder(off[:, None] - j[None, :], self.CAP)
        mask = (p_j >= 0)[:, None, None, :]
        slot = torch.remainder(off, self.CAP).view(b, 1, 1, 1).expand(b, self.H, 1, self.D)
        for li, layer in enumerate(lm.transformer.layers):
            sa = layer.self_attn
            h = layer.norm1(x)
            qkv = sa.in_projs[0](h)
            q, k, v = qkv.view(b, 1, 3, self.H, self.D).permute(2, 0, 3, 1, 4)
            q, k = sa.rope(q, k, off, time_before_heads=False)
            kc = self.kv[li, 0, :b]
            vc = self.kv[li, 1, :b]
            kc.scatter_(2, slot, k)
            vc.scatter_(2, slot, v)
            if b <= 2 or not self.triton_attn:
                a = F.scaled_dot_product_attention(q, kc[:, :, :tb], vc[:, :, :tb], mask)
            else:
                a = decode_attention(q, kc, vc, tb, offsets=off, cap=self.CAP)
            a = a.transpose(1, 2).reshape(b, 1, self.dim)
            x = x + layer.layer_scale_1(sa.out_projs[0](a))
            ca = layer.cross_attention
            h = layer.norm_cross(x)
            qc = F.linear(h, ca.in_projs[0].weight[:self.dim])
            qc = qc.view(1, b, self.H, self.D).transpose(1, 2)
            kx, vx = self.cross_kv[li]
            ac = F.scaled_dot_product_attention(qc, kx, vx)
            ac = ac.transpose(1, 2).reshape(b, 1, self.dim)
            x = x + layer.layer_scale_cross(ca.out_projs[0](ac))
            x = layer._ff_block(x)
        x = lm.out_norm(x)
        self.x_out[:b].copy_(x)
        logits = lm.text_linear(x)[:, 0].float()
        if self.debug_logits is not None:
            self.debug_logits.append(('text', logits.clone()))
        self.text_tok[:b].copy_(sample_topk(logits, self.temp, 25))

    def _depth(self, b: int, n_cb: int | None = None, forced: torch.Tensor | None = None) -> None:
        """Depformer sub-steps 0..n_cb-1 (all 32 by default). With n_cb=1 only codebook 0 is
        computed: at steps delay_steps..delay_steps+1 codebooks 1..31 are overwritten with the zero
        token by the delay mask anyway (upstream on_audio_hook), so skipping them is exact."""
        lm = self.lm
        n_cb = self.dep_q if n_cb is None else n_cb
        xo = self.x_out[:b]
        prev = self.text_tok[:b]
        toks = []
        for k in range(n_cb):
            si = self.sched[k]
            h = lm.depformer_in[si](xo)
            if k == 0:
                e = lm.depformer_text_emb(prev[:, None])
            else:
                e = lm.depformer_emb[k - 1](prev[:, None])
            h = h + e
            for li, layer in enumerate(lm.depformer.layers):
                sa = layer.self_attn
                hn = layer.norm1(h)
                qkv = sa.in_projs[si](hn)
                q, kk, v = qkv.view(b, 1, 3, self.Hd, self.Dd).permute(2, 0, 3, 1, 4)
                self.dkv[li, 0, :b, :, k:k + 1].copy_(kk)
                self.dkv[li, 1, :b, :, k:k + 1].copy_(v)
                if b <= 2:
                    # Same kernel as the reference (mem-efficient, masked 32-slot ring):
                    # bit-identical logits at one row.
                    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                        a = F.scaled_dot_product_attention(
                            q, self.dkv[li, 0, :b], self.dkv[li, 1, :b], self.dmask[k])
                else:
                    # 1 query x <=32 keys per (row, head): the fused kernels waste a 64-row Q tile
                    # per head (66 us/call at 64 rows); a per-(row, head) Triton program instead.
                    a = decode_attention(q, self.dkv[li, 0, :b], self.dkv[li, 1, :b], k + 1)
                a = a.transpose(1, 2).reshape(b, 1, self.Hd * self.Dd)
                h = h + layer.layer_scale_1(sa.out_projs[si](a))
                hn = layer.norm2(h)
                h = h + layer.layer_scale_2(layer.gating[si](hn))
            logits = lm.linears[k](lm.depformer_norms[k](h))[:, 0].float()
            if self.debug_logits is not None:
                self.debug_logits.append(('audio', k, logits.clone()))
            tok = sample_topk(logits, self.temp, 250)
            if forced is not None:
                tok = forced[:, k]
            toks.append(tok)
            prev = tok
        if n_cb < self.dep_q:
            self.audio_tok[:b, n_cb:].fill_(self.zero_tok)
            self.audio_tok[:b, :n_cb].copy_(torch.stack(toks, 1))
        else:
            self.audio_tok[:b].copy_(torch.stack(toks, 1))

    def _post(self, b: int, use_depth: bool) -> None:
        off = self.offsets[:b]
        if use_depth:
            audio = self.audio_tok[:b]
        else:
            audio = torch.full((b, self.dep_q), self.zero_tok, device=self.dev, dtype=torch.long)
        lim = self.delays[1:1 + self.dep_q][None, :] + self.delay_steps
        audio = torch.where(off[:, None] < lim, torch.full_like(audio, self.zero_tok), audio)
        new_off = off + 1
        self.offsets[:b].copy_(new_off)
        pos = (new_off % self.CT)[:, None, None]
        cache = self.tok_cache[:b]
        cache[:, :1].scatter_(2, pos, self.text_tok[:b, None, None])
        cache[:, 1:1 + self.dep_q].scatter_(2, pos.expand(b, self.dep_q, 1), audio[:, :, None])
        index = (new_off[:, None] - self.max_delay + self.delays[None, :]) % self.CT
        out = cache.gather(2, index[..., None])[..., 0]
        out = torch.where((new_off <= self.max_delay)[:, None], torch.full_like(out, self.ungen_tok), out)
        self.frame[:b].copy_(out)

    def _post_lead(self, b: int) -> None:
        """Lead-only step bookkeeping: only rows in exec_mask (rows still in their text lead)
        advance. Other rows keep offsets and token cache; their K/V slot written by the main pass
        is rewritten with identical inputs at their next real step, so skipping them is exact."""
        m = self.exec_mask[:b]
        off = self.offsets[:b]
        new_off = torch.where(m, off + 1, off)
        pos = (new_off % self.CT)[:, None, None]
        cache = self.tok_cache[:b]
        text_old = cache[:, :1].gather(2, pos)
        cache[:, :1].scatter_(2, pos, torch.where(m[:, None, None], self.text_tok[:b, None, None], text_old))
        apos = pos.expand(b, self.dep_q, 1)
        audio_old = cache[:, 1:1 + self.dep_q].gather(2, apos)
        cache[:, 1:1 + self.dep_q].scatter_(
            2, apos, torch.where(m[:, None, None], torch.full_like(audio_old, self.zero_tok), audio_old))
        self.offsets[:b].copy_(new_off)

    # ------------------------------------------------------------------ graphs
    def _run(self, key, fn, *args):
        if not self.use_graphs:
            fn(*args)
            return
        g = self.graphs.get(key)
        if g is None:
            raise RuntimeError(f"graph {key} was not captured")
        g.replay()

    def capture(self, log=print):
        """Warm up (torch.compile) and capture every graph; then reset all row state."""
        if not self.use_graphs:
            return
        t0 = time.perf_counter()
        self.pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        specs = []
        for b in self.buckets:
            for tb in self.t_buckets:
                specs.append((('main', b, tb), self._main, (b, tb)))
            specs.append((('depth', b), self._depth, (b,)))
            specs.append((('depth1', b), self._depth, (b, 1)))
            specs.append((('post', b, True), self._post, (b, True)))
            specs.append((('post', b, False), self._post, (b, False)))
            specs.append((('postlead', b), self._post_lead, (b,)))
        with torch.cuda.stream(side):
            for key, fn, args in specs:
                for _ in range(2):
                    fn(*args)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        for key, fn, args in specs:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                fn(*args)
            self.graphs[key] = g
        torch.cuda.synchronize()
        # Mimi: one graph per tier for the whole decode (quantizer, upsample, transformer, SEANet)
        # plus the exec-mask update. Convs: fp32 only (no TF32, as in the reference's kernels),
        # cuDNN autotuned for each tier shape.
        from moshi.utils.compile import no_cuda_graph, _set_in_cuda_graph
        from . import mimi_fast
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = False
        if self.mimi_fast:
            n_patched = mimi_fast.install(self.mimi)
            orig_fwd = self.mimi.decoder_transformer.forward

            def tr_fwd(*args, **kw):
                with sdpa_kernel([SDPBackend.MATH]):
                    return orig_fwd(*args, **kw)
            self.mimi.decoder_transformer.forward = tr_fwd
            log(f"mimi_fast: {n_patched} GEMM ConvTranspose1d layers, math SDPA in the decoder transformer")
        self.mimi_graphs = {}
        # Own memory pool: Mimi graphs replay on a side stream concurrently with LM graphs.
        self.mimi_pool = torch.cuda.graph_pool_handle()
        self.mimi_stream = torch.cuda.Stream()
        # Captured on its own stream: cuBLAS keeps one workspace per (handle, stream), and graphs
        # bake in the capture stream's workspace. Sharing torch.cuda.graph's default capture stream
        # with the LM graphs made concurrent replays clobber each other's split-K workspace.
        mimi_capture_stream = torch.cuda.Stream()
        for m in self.buckets:
            self.mimi.set_streaming_state(self.mimi_views[m])

            def fn(m=m):
                self.mimi.set_exec_mask(self.mimi_mask[:m])
                pcm = self.mimi.decode(self.mimi_codes[:m])
                self.mimi_pcm[:m].copy_(pcm[:, 0, :])
            with no_cuda_graph():
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with _set_in_cuda_graph():
                with torch.cuda.graph(g, pool=self.mimi_pool, stream=mimi_capture_stream):
                    fn()
            self.mimi_graphs[m] = g
            self.mimi._stop_streaming()
        self.mimi.set_streaming_state(self.mimi_master)
        self.mimi.reset_streaming()
        self.mimi._stop_streaming()
        self.reset_all()
        torch.cuda.synchronize()
        log(f"captured {len(self.graphs)} LM graphs + {len(self.mimi_graphs)} mimi graphs in {time.perf_counter() - t0:.1f}s")

    def reset_all(self):
        self.offsets.zero_()
        self.tok_cache.fill_(self.ungen_tok)
        self.frame.fill_(self.ungen_tok)

    # ------------------------------------------------------------------ request API
    def submit(self, entries, sink) -> int:
        with self._lock:
            rid = self._next_rid
            self._next_rid += 1
            self.pending.append((rid, entries, sink, time.perf_counter()))
            self._lock.notify()
        return rid

    def cancel(self, rid: int) -> None:
        with self._lock:
            for row in self.rows.values():
                if row.rid == rid:
                    row.cancelled = True
            self.pending = collections.deque(p for p in self.pending if p[0] != rid)

    def stop(self):
        with self._lock:
            self._stop = True
            self._lock.notify()

    def _admit(self) -> None:
        new_slots = []
        while self.pending and self.free:
            rid, entries, sink, t_sub = self.pending.popleft()
            self.free.sort()
            slot = self.free.pop(0)
            row = Row(rid=rid, slot=slot, fsm=self.tts.machine.new_state(entries), sink=sink,
                      t_admit=time.perf_counter())
            self.rows[slot] = row
            new_slots.append(slot)
        if not new_slots:
            return
        idx = torch.tensor(new_slots, device=self.dev, dtype=torch.long)
        self.offsets.index_fill_(0, idx, 0)
        self.tok_cache.index_fill_(0, idx, self.ungen_tok)
        mask = torch.zeros(self.B, dtype=torch.bool)
        mask[new_slots] = True
        stream = getattr(self, 'mimi_stream', None) if self.overlap_mimi else None
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            self.mimi.set_streaming_state(self.mimi_master)
            self.mimi.reset_streaming(mask.to(self.dev, non_blocking=False))
            self.mimi._stop_streaming()

    def _finish(self, row: Row, kind: str, payload=None) -> None:
        del self.rows[row.slot]
        self.free.append(row.slot)
        if self._pend is not None and any(r is row for r, _ in self._pend['rows']):
            self._deferred.append((row, kind, payload))
            return
        try:
            row.sink(kind, payload if kind != 'done' else row.frames)
        except Exception:
            pass

    def _deliver_pending(self) -> None:
        """Send the PCM decoded for the previous step (waits for its Mimi event), then any
        completions that were waiting for it."""
        pend = self._pend
        if pend is not None:
            pend['event'].synchronize()
            ph = self.pcm_host.numpy()
            now = time.perf_counter()
            for r, slot in pend['rows']:
                if r.cancelled:
                    continue
                pcm16 = np.clip(np.rint(ph[slot].astype(np.float64) * 32768), -32768, 32767).astype('<i2')
                if r.frames == 0:
                    r.t_first_pcm = now
                r.frames += 1
                try:
                    r.sink('audio', pcm16.tobytes())
                except Exception:
                    r.cancelled = True
            self._pend = None
        deferred, self._deferred = self._deferred, []
        for r, kind, payload in deferred:
            try:
                r.sink(kind, r.frames if kind == 'done' else payload)
            except Exception:
                pass

    @torch.no_grad()
    def step(self) -> bool:
        """One engine step over all active rows. Returns False when idle."""
        with self._lock:
            for row in list(self.rows.values()):
                if row.cancelled:
                    self._finish(row, 'error', 'cancelled')
            self._admit()
            # End rule (upstream generate): stop once n >= end_step + delay_steps + final_padding.
            for row in list(self.rows.values()):
                fsm = row.fsm
                if fsm.end_step is not None and row.n >= fsm.end_step + self.delay_steps + self.final_padding:
                    self._finish(row, 'done', None)
                elif row.n >= self.max_steps:
                    self._finish(row, 'error', 'max_steps')
            if not self.rows:
                self._deliver_pending()
                return False
            rows = sorted(self.rows.values(), key=lambda r: r.slot)
        prof = self.prof
        t_step_start = time.perf_counter()
        if prof is not None:
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
        top = rows[-1].slot + 1
        b = pick_bucket(top, self.buckets)
        tmax = max(r.n for r in rows) + 1
        tb = pick_bucket(tmax, self.t_buckets) if tmax <= self.CAP else self.CAP
        # Lead policy (KYUTAI-20 P1): while some rows are still in their 16-step text lead and every
        # playing row has >= lead_slack_s of audio buffered at the client, run backbone-only steps
        # that advance only the lead rows (at most lead_max_k in a row).
        lead_rows = [r for r in rows if r.n < self.delay_steps]
        lead_only = False
        if self.lead_policy and lead_rows and len(lead_rows) < len(rows) and self._lead_run < self.lead_max_k:
            now = time.perf_counter()
            lead_only = all(r.frames > 0 and r.frames * 0.08 - (now - r.t_first_pcm) >= self.lead_slack_s
                            for r in rows if r.n >= self.delay_steps)
            if lead_only and self._t_full is not None and self._t_lead is not None:
                # Projected RTF of the playing rows over one full step plus the lead-only steps.
                proj = (self._t_full + (self._lead_run + 1) * self._t_lead) / 0.08
                lead_only = proj <= self.lead_rtf_cap
        self._lead_run = self._lead_run + 1 if lead_only else 0
        step_rows = lead_rows if lead_only else rows
        self._run(('main', b, tb), self._main, b, tb)
        self.text_host[:b].copy_(self.text_tok[:b], non_blocking=True)
        ev_text = torch.cuda.Event()
        ev_text.record()
        # Previous step's Mimi ran on the side stream concurrently with this main pass.
        self._deliver_pending()
        ev_text.synchronize()
        if prof is not None:
            tp1 = time.perf_counter()
            prof['main'] = prof.get('main', 0.0) + tp1 - tp0
        th = self.text_host.numpy()
        fh = self.fsm_host.numpy()
        fh[:b] = th[:b]
        for r in step_rows:
            out_tok, _ = self.tts.machine.process(r.n, r.fsm, int(th[r.slot]))
            fh[r.slot] = out_tok
        self.text_tok[:b].copy_(self.fsm_host[:b], non_blocking=True)
        if prof is not None:
            tp2 = time.perf_counter()
            prof['fsm'] = prof.get('fsm', 0.0) + tp2 - tp1
        if lead_only:
            mh = self.exec_mask_h.numpy()
            mh[:] = False
            for r in lead_rows:
                mh[r.slot] = True
            self.exec_mask[:b].copy_(self.exec_mask_h[:b], non_blocking=True)
            self._run(('postlead', b), self._post_lead, b)
            for r in lead_rows:
                r.n += 1
            self.stats['lead_only_steps'] += 1
            self.stats['steps'] += 1
            # exec_mask_h is reused next step: make sure the H2D copy has been consumed.
            torch.cuda.current_stream().synchronize()
            dt = time.perf_counter() - t_step_start
            self._t_lead = dt if self._t_lead is None else 0.8 * self._t_lead + 0.2 * dt
            self._t_step0 = None
            return True
        use_depth = any(r.n >= self.delay_steps for r in rows)
        full_depth = any(r.n >= self.delay_steps + self.max_delay for r in rows)
        if full_depth:
            self._run(('depth', b), self._depth, b)
        elif use_depth:
            self._run(('depth1', b), self._depth, b, 1)
        self._run(('post', b, use_depth), self._post, b, use_depth)
        if prof is not None:
            torch.cuda.synchronize()
            tp3 = time.perf_counter()
            prof['depth+post'] = prof.get('depth+post', 0.0) + tp3 - tp2
            prof[f'depth_b{b}_n'] = prof.get(f'depth_b{b}_n', 0) + int(full_depth)
        # PCM for rows whose frame index passes the audio delay (upstream: frames[delay_steps:]).
        # After this step the row has n+1 steps; LMGen returns frame number n+1-max_delay and
        # the reference decodes frames with number > delay_steps.
        pcm_rows = [r for r in rows if r.n + 1 - self.max_delay > self.delay_steps]
        if pcm_rows:
            mh = self.mimi_mask_h.numpy()
            mh[:] = False
            for r in pcm_rows:
                mh[r.slot] = True
            if self._mimi_ev is not None:
                # The previous decode on the Mimi stream may still read these input buffers.
                torch.cuda.current_stream().wait_event(self._mimi_ev)
            self.mimi_mask[:b].copy_(self.mimi_mask_h[:b], non_blocking=True)
            self.mimi_codes[:b].copy_(self.frame[:b, 1:, None].clamp(min=0))
            if self.use_graphs and self.overlap_mimi:
                ev_post = torch.cuda.Event()
                ev_post.record()
                with torch.cuda.stream(self.mimi_stream):
                    self.mimi_stream.wait_event(ev_post)
                    self.mimi_graphs[b].replay()
                    self.pcm_host[:b].copy_(self.mimi_pcm[:b], non_blocking=True)
                    ev_mimi = torch.cuda.Event()
                    ev_mimi.record()
                self._mimi_ev = ev_mimi
                self._pend = {'event': ev_mimi, 'rows': [(r, r.slot) for r in pcm_rows]}
            else:
                if self.use_graphs:
                    self.mimi_graphs[b].replay()
                else:
                    from moshi.utils.compile import no_cuda_graph
                    with no_cuda_graph():
                        self.mimi.set_streaming_state(self.mimi_views[b])
                        self.mimi.set_exec_mask(self.mimi_mask[:b])
                        self.mimi_pcm[:b].copy_(self.mimi.decode(self.mimi_codes[:b])[:, 0, :])
                        self.mimi._stop_streaming()
                self.pcm_host[:b].copy_(self.mimi_pcm[:b], non_blocking=True)
                ev_mimi = torch.cuda.Event()
                ev_mimi.record()
                self._pend = {'event': ev_mimi, 'rows': [(r, r.slot) for r in pcm_rows]}
                self._deliver_pending()
            if prof is not None:
                torch.cuda.synchronize()
                prof['mimi'] = prof.get('mimi', 0.0) + time.perf_counter() - tp3
        else:
            # mimi_mask_h is reused: the copy above (if any) must be consumed before rewriting.
            pass
        for r in rows:
            r.n += 1
        if full_depth:
            # Host wall time of a full step (the GPU work of this step is mostly done by the next
            # step's text sync, so the previous step's end-to-end time is used as the estimate).
            if self._t_step0 is not None:
                dt = t_step_start - self._t_step0
                if dt < 1.0:
                    self._t_full = dt if self._t_full is None else 0.8 * self._t_full + 0.2 * dt
            self._t_step0 = t_step_start
        else:
            self._t_step0 = None
        self.stats['steps'] += 1
        self.stats[f'b{b}'] += 1
        self.stats['row_steps'] += len(rows)
        return True

    def loop(self):
        torch.set_grad_enabled(False)  # grad mode is per thread
        while True:
            with self._lock:
                while not self._stop and not self.pending and not self.rows:
                    self._lock.wait()
                if self._stop:
                    return
            try:
                self.step()
            except Exception as error:  # fail every in-flight row, keep serving
                import traceback
                traceback.print_exc()
                with self._lock:
                    self._pend = None
                    for row in list(self.rows.values()):
                        self._finish(row, 'error', type(error).__name__)
                    self._deliver_pending()
                    torch.cuda.synchronize()
                    self.reset_all()
