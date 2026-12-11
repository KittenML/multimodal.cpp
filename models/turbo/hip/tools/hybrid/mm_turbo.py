"""Chatterbox Turbo on the native T3 engine (Python-hosted reference).

The speech-token LM (T3, GPT-2 medium) runs in the native engine (libturbo_t3.so: continuous batching, shared
voice-prefix KV, graph replay per bucket, on-device sampler). Text normalisation, tokenisation, the S3Gen render
and the Perth watermark are the pinned reference code, called exactly as ChatterboxTurboTTS.generate calls them.
All math is FP32 (the reference precision).
"""
from __future__ import annotations

import collections
import ctypes
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

D, VS, VS_PAD, NL = 1024, 6563, 6592, 24
START, STOP = 6561, 6562


def load_lib(path):
    lib = ctypes.CDLL(str(path))
    vp, i, f, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint64
    ip, fp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    lib.t3_last_error.restype = ctypes.c_char_p
    lib.t3_create.restype = vp
    lib.t3_create.argtypes = [ctypes.POINTER(ctypes.c_uint64), i, i, i, i, i]
    lib.t3_free_pages.argtypes = [vp]
    lib.t3_destroy.argtypes = [vp]
    lib.t3_set_graphs.argtypes = [vp, i]
    lib.t3_set_prefix.argtypes = [vp, fp, i]
    lib.t3_admit.argtypes = [vp, i, ip, i, f, i, f, f, u64, i]
    lib.t3_release.argtypes = [vp, i]
    lib.t3_step.argtypes = [vp, ip, i]
    lib.t3_forward_logits.argtypes = [vp, ip, i, ip, i, fp]
    lib.t3_prefix_len.argtypes = [vp]
    lib.t3_profile.argtypes = [vp, i, i, fp]
    return lib


def weight_pointers(t3):
    """Device pointers in the order turbo_t3.h documents; returns (pointers, tensors kept alive)."""
    tf = t3.tfmr
    keep = []

    def ptr(t, shape):
        t = t.detach()
        assert t.dtype == torch.float32 and t.is_cuda and t.is_contiguous(), (t.dtype, t.device)
        assert tuple(t.shape) == tuple(shape), (tuple(t.shape), shape)
        keep.append(t)
        return t.data_ptr()

    W = t3.speech_head.weight.detach()
    assert tuple(W.shape) == (VS, D)
    head_t = torch.zeros(D, VS_PAD, dtype=torch.float32, device=W.device)
    head_t[:, :VS] = W.t()
    head_b = torch.zeros(VS_PAD, dtype=torch.float32, device=W.device)
    head_b[:VS] = t3.speech_head.bias.detach()
    p = [ptr(tf.wpe.weight, (tf.wpe.weight.shape[0], D)), ptr(t3.text_emb.weight, (t3.text_emb.weight.shape[0], D)),
         ptr(t3.speech_emb.weight, (VS, D)), ptr(tf.ln_f.weight, (D,)), ptr(tf.ln_f.bias, (D,)),
         ptr(head_t, (D, VS_PAD)), ptr(head_b, (VS_PAD,))]
    assert len(tf.h) == NL
    for blk in tf.h:
        p += [ptr(blk.ln_1.weight, (D,)), ptr(blk.ln_1.bias, (D,)),
              ptr(blk.attn.c_attn.weight, (D, 3 * D)), ptr(blk.attn.c_attn.bias, (3 * D,)),
              ptr(blk.attn.c_proj.weight, (D, D)), ptr(blk.attn.c_proj.bias, (D,)),
              ptr(blk.ln_2.weight, (D,)), ptr(blk.ln_2.bias, (D,)),
              ptr(blk.mlp.c_fc.weight, (D, 4 * D)), ptr(blk.mlp.c_fc.bias, (4 * D,)),
              ptr(blk.mlp.c_proj.weight, (4 * D, D)), ptr(blk.mlp.c_proj.bias, (D,))]
    return p, keep


class T3Engine:
    PAGE_BYTES = NL * 2 * 64 * D * 4  # one 64-position page of K and V over all layers, fp32 (12.6 MB)

    def __init__(self, lib_path, t3, conds_t3, max_slots=64, max_suffix=1152, max_rows=256, graphs=True,
                 kv_budget_mb=2048):
        self.lib = load_lib(lib_path)
        ptrs, self._keep = weight_pointers(t3)
        arr = (ctypes.c_uint64 * len(ptrs))(*ptrs)
        torch.cuda.synchronize()
        self.kv_pages = max(2, int(kv_budget_mb * 2**20 // self.PAGE_BYTES))
        self.h = self.lib.t3_create(arr, len(ptrs), max_slots, max_suffix, max_rows, self.kv_pages)
        if not self.h:
            raise RuntimeError(self.lib.t3_last_error().decode())
        self.lib.t3_set_graphs(self.h, 1 if graphs else 0)
        with torch.inference_mode():
            cond = t3.prepare_conditioning(conds_t3)  # (1, P, 1024): speaker projection + prompt speech embeddings
        cond = cond[0].float().contiguous().cpu().numpy()
        self.P = cond.shape[0]
        self._check(self.lib.t3_set_prefix(self.h, cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.P))
        self.max_slots, self.max_suffix, self.max_rows = max_slots, max_suffix, max_rows

    def _check(self, rc):
        if rc < 0:
            raise RuntimeError(self.lib.t3_last_error().decode())
        return rc

    def forward_logits(self, rows, samp):
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int32).reshape(-1, 4))
        samp = np.ascontiguousarray(np.asarray(samp, dtype=np.int32))
        out = np.zeros((len(samp), VS_PAD), dtype=np.float32)
        self._check(self.lib.t3_forward_logits(self.h, rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(rows),
                                               samp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(samp),
                                               out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return out[:, :VS]


class Request:
    __slots__ = ("text_tokens", "seed", "settings", "tokens", "event", "pcm", "error", "t_submit", "t_t3_done",
                 "t_render_done", "wav")

    def __init__(self, text_tokens, seed, settings):
        self.text_tokens, self.seed, self.settings = text_tokens, seed, settings
        self.tokens = []
        self.event = threading.Event()
        self.pcm = None
        self.wav = None
        self.error = None
        self.t_submit = time.perf_counter()
        self.t_t3_done = self.t_render_done = None


def _render_worker(assets, threads, inq, outq):
    """Separate process: reference S3Gen (FP32) + reference Perth, the same calls as ChatterboxTurboTTS.generate."""
    import torch as _t
    from safetensors.torch import load_file
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.s3gen.const import S3GEN_SIL
    from chatterbox.tts_turbo import Conditionals
    import perth
    _t.set_num_threads(threads)
    _t.backends.cuda.matmul.allow_tf32 = False
    _t.backends.cudnn.allow_tf32 = False
    s3 = S3Gen(meanflow=True)
    s3.load_state_dict(load_file(Path(assets) / "s3gen_meanflow.safetensors"), strict=True)
    s3.to("cuda").eval()
    conds = Conditionals.load(Path(assets) / "conds.pt").to("cuda")
    wm = perth.PerthImplicitWatermarker()
    outq.put(("ready", None, None))
    while True:
        item = inq.get()
        if item is None:
            return
        rid, tokens, seed = item
        try:
            toks = _t.tensor([t for t in tokens if t < 6561] + [S3GEN_SIL] * 3, dtype=_t.long, device="cuda")
            _t.manual_seed(seed)
            with _t.inference_mode():
                wav, _ = s3.inference(speech_tokens=toks, ref_dict=conds.gen, n_cfm_timesteps=2)
            wav = wav.squeeze(0).detach().cpu().numpy()
            outq.put((rid, wm.apply_watermark(wav, sample_rate=24000), None))
        except Exception as error:  # noqa: BLE001
            outq.put((rid, None, type(error).__name__ + ": " + str(error)[:200]))


class TurboPipeline:
    """Continuous-batching T3 thread -> render thread (reference S3Gen) -> watermark pool (reference Perth)."""

    def __init__(self, model, lib_path, max_slots=64, max_suffix=1152, max_rows=256, graphs=True,
                 watermark_workers=4, max_new=1001, render_workers=0, assets=None, render_threads=2,
                 kv_budget_mb=2048):
        self.model = model
        self.engine = T3Engine(lib_path, model.t3, model.conds.t3, max_slots, max_suffix, max_rows, graphs,
                               kv_budget_mb)
        self.max_new = max_new
        self.incoming: "queue.Queue[Request]" = queue.Queue()
        self.render_q: "queue.Queue[Request]" = queue.Queue()
        self.wm_pool = ThreadPoolExecutor(max_workers=watermark_workers, thread_name_prefix="perth")
        self.stats = {"steps": 0, "rows": 0, "t3_s": 0.0, "render_s": 0.0, "preempted": 0, "pool_full": 0}
        self.retry = collections.deque()
        self._stop = False
        self.t3_thread = threading.Thread(target=self._t3_loop, name="t3", daemon=True)
        if render_workers > 0:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            self.r_in, self.r_out = ctx.Queue(), ctx.Queue()
            self.procs = [ctx.Process(target=_render_worker, args=(str(assets), render_threads, self.r_in, self.r_out),
                                      daemon=True) for _ in range(render_workers)]
            for p in self.procs:
                p.start()
            for _ in self.procs:
                kind, _, err = self.r_out.get(timeout=900)
                assert kind == "ready", err
            self._pending = {}
            self._rid = 0
            self._plock = threading.Lock()
            self.render_thread = threading.Thread(target=self._dispatch_loop, name="render-dispatch", daemon=True)
            self.collect_thread = threading.Thread(target=self._collect_loop, name="render-collect", daemon=True)
            self.collect_thread.start()
        else:
            self.render_thread = threading.Thread(target=self._render_loop, name="render", daemon=True)
        self.t3_thread.start()
        self.render_thread.start()

    # ---- front end: the reference's own normalisation and tokenizer ----
    def tokenize(self, text):
        from chatterbox.tts_turbo import punc_norm
        text = punc_norm(text)
        ids = self.model.tokenizer(text, return_tensors="pt", padding=True, truncation=True).input_ids[0]
        return [int(t) for t in ids]

    def submit(self, text, seed, settings):
        req = Request(self.tokenize(text), seed, settings)
        self.incoming.put(req)
        return req

    def _t3_loop(self):
        lib, h = self.engine.lib, self.engine.h
        cap = self.engine.max_slots
        out = (ctypes.c_int * (3 * cap))()
        free = list(range(cap))[::-1]
        active = {}
        while not self._stop:
            block = not active and not self.retry
            while free:
                if self.retry:
                    req = self.retry.popleft()
                else:
                    try:
                        req = self.incoming.get(timeout=0.5) if block else self.incoming.get_nowait()
                    except queue.Empty:
                        break
                block = False
                s = req.settings
                toks = (ctypes.c_int * len(req.text_tokens))(*req.text_tokens)
                slot = free.pop()
                rc = lib.t3_admit(h, slot, toks, len(req.text_tokens), float(s["temperature"]), int(s["top_k"]),
                                  float(s["top_p"]), float(s["repetition_penalty"]), int(req.seed), self.max_new)
                if rc == 1:  # KV pool full: retry after a release
                    free.append(slot)
                    self.retry.appendleft(req)
                    self.stats["pool_full"] += 1
                    break
                if rc < 0:
                    free.append(slot)
                    req.error = lib.t3_last_error().decode()
                    req.event.set()
                    continue
                active[slot] = req
            if not active:
                continue
            t0 = time.perf_counter()
            n = lib.t3_step(h, out, cap)
            self.stats["t3_s"] += time.perf_counter() - t0
            self.stats["steps"] += 1
            if n < 0:
                err = lib.t3_last_error().decode()
                for req in active.values():
                    req.error = err
                    req.event.set()
                raise RuntimeError(err)
            self.stats["rows"] += n
            for k in range(n):
                slot, tok, done = out[3 * k], out[3 * k + 1], out[3 * k + 2]
                req = active.get(slot)
                if req is None:
                    continue
                if tok == -2:  # preempted for KV pages: recompute later (same seed -> same tokens)
                    del active[slot]
                    free.append(slot)
                    req.tokens = []
                    self.retry.append(req)
                    self.stats["preempted"] += 1
                    continue
                if tok >= 0:
                    req.tokens.append(tok)
                if done:
                    lib.t3_release(h, slot)
                    del active[slot]
                    free.append(slot)
                    req.t_t3_done = time.perf_counter()
                    self.render_q.put(req)

    def _render_loop(self):
        from chatterbox.models.s3gen.const import S3GEN_SIL
        m = self.model
        dev = m.device
        while not self._stop:
            req = self.render_q.get()
            try:
                t0 = time.perf_counter()
                toks = torch.tensor([t for t in req.tokens if t < 6561] + [S3GEN_SIL] * 3, dtype=torch.long,
                                    device=dev)
                torch.manual_seed(req.seed)
                with torch.inference_mode():
                    wav, _ = m.s3gen.inference(speech_tokens=toks, ref_dict=m.conds.gen, n_cfm_timesteps=2)
                wav = wav.squeeze(0).detach().cpu().numpy()
                self.stats["render_s"] += time.perf_counter() - t0
                self.wm_pool.submit(self._finish, req, wav)
            except Exception as error:  # noqa: BLE001
                req.error = type(error).__name__ + ": " + str(error)[:200]
                req.event.set()

    def _dispatch_loop(self):
        while not self._stop:
            req = self.render_q.get()
            with self._plock:
                self._rid += 1
                rid = self._rid
                self._pending[rid] = req
            self.r_in.put((rid, list(req.tokens), int(req.seed)))

    def _collect_loop(self):
        while not self._stop:
            rid, wav, err = self.r_out.get()
            with self._plock:
                req = self._pending.pop(rid, None)
            if req is None:
                continue
            if err:
                req.error = err
            else:
                req.wav = wav
                req.t_render_done = time.perf_counter()
            req.event.set()

    def _finish(self, req, wav):
        try:
            req.wav = self.model.watermarker.apply_watermark(wav, sample_rate=self.model.sr)
            req.t_render_done = time.perf_counter()
        except Exception as error:  # noqa: BLE001
            req.error = type(error).__name__
        req.event.set()
