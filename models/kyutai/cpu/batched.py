"""Continuous-batching scheduler for the Kyutai CPU engine.

Re-implements the per-row semantics of moshi `TTSModel.generate` + `LMGen._step` (pinned
e6a55d27) so that rows can join and leave a running batch between steps:
  * per-row token cache with the model's delays, initial tokens and frame gathering;
  * per-row torch.Generator seeded with the request seed: every row draws exactly the random
    numbers the B=1 reference draws (text top-25 every step, 32 x top-250 from step 16), so a
    row's output does not depend on which other rows share the batch;
  * the TTS state machine, the lead (no depformer before `delay_steps`) and the audio delay mask;
  * the reference stop rule (end_step + delay_steps + final_padding).
Heavy math runs in the C++ core (slot-addressed backbone KV caches, frame-local depformer).
Mimi decodes all rows of a step in one batched, exec-masked call on its own thread.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from collections import defaultdict

import torch

from adapters.worker import pcm16


def sample_row(logits, temp, top_k, gen):
    """moshi.utils.sampling.sample_token(use_sampling=True, top_k) with an explicit generator."""
    probs = torch.softmax(logits / temp, dim=-1)
    probs, indices = torch.topk(probs, top_k, dim=-1)
    input_ = probs.reshape(-1, probs.shape[-1])
    q = torch.empty_like(input_).exponential_(1, generator=gen)
    q = input_ / q
    out = q.argmax(dim=-1, keepdim=True).reshape(*probs.shape[:-1], 1)
    return int(indices.gather(-1, out).view(-1)[0])


class Row:
    __slots__ = ('slot', 'spec', 'state', 'gen', 'offset', 'cache', 'frames', 'out', 'cancelled', 'record')

    def __init__(self, slot, spec, state, out, cancelled, ungenerated, n_streams, ct):
        self.slot = slot
        self.spec = spec
        self.state = state
        self.gen = torch.Generator().manual_seed(int(spec['seed']))
        self.offset = 0
        self.cache = torch.full((n_streams, ct), ungenerated, dtype=torch.long)
        self.frames = 0
        self.out = out
        self.cancelled = cancelled
        self.record = [] if spec.get('_record') else None


class Scheduler:
    def __init__(self, tts, engine, condition, max_batch=4):
        self.tts, self.engine, self.lm = tts, engine, tts.lm
        self.core = engine.core
        self.max_batch = max_batch
        lm = self.lm
        self.delays = list(lm.delays)
        self.n_streams = lm.num_codebooks            # 33 = text + 32 audio
        self.dep_q = lm.dep_q
        self.max_delay = max(self.delays)
        self.ct = self.max_delay + 2
        self.initial = lm._get_initial_token().view(-1)  # [33]
        self.zero = lm.zero_token_id
        self.ungenerated = lm.ungenerated_token_id
        self.delay_steps = tts.delay_steps
        self.final_padding = tts.final_padding
        self.max_gen_length = tts.max_gen_length
        self.temp = tts.temp
        self.audio_offset = lm.audio_offset
        with torch.no_grad():
            ct = lm.condition_provider.prepare_and_provide([condition])
            self.condition_sum = lm.fuser.get_sum(ct).to(torch.float32)  # [1, 1, D]; fp32 as in the fp32 reference
            cross = lm.fuser.get_cross(ct).to(torch.float32)
        assert torch.equal(cross[:1], engine._cross_src), 'cross K/V cache must match the served voice'
        # Exact C++ ports of the per-step embedding/sampling glue (same ATen ops and shapes).
        self.cpp_glue = os.environ.get('MM_GLUE', 'cpp') == 'cpp'
        if self.cpp_glue:
            core = self.core
            for e in lm.emb:
                assert e.norm is None and e.low_rank is None and not e.demux_second_stream
                core.add_audio_emb(e.weight.detach())
            te = lm.text_emb
            assert te.demux_second_stream and te.norm is None
            core.set_text_emb(te.weight.detach(), te.out1.weight.detach(), te.out2.weight.detach())
            for e in lm.depformer_emb:
                assert e.norm is None and e.low_rank is not None and not e.demux_second_stream
                core.add_dep_emb(e.weight.detach(), e.low_rank.weight.detach())
            de = lm.depformer_text_emb
            assert de.demux_second_stream and de.norm is None
            core.set_dep_text_emb(de.weight.detach(), de.out1.weight.detach(), de.out2.weight.detach())
            core.set_sampling(self.condition_sum, float(self.temp), 25, 250)
        if os.environ.get('MM_MIMI_CONVTR', 'gemm') == 'gemm':
            import mimi_fast
            self.mimi_patched = mimi_fast.patch_mimi(tts.mimi)
        self.core.reset(max_batch)
        self.free = list(range(max_batch))
        self.rows: list[Row] = []
        self.submit_q: queue.Queue = queue.Queue()
        self.mimi_q: queue.Queue = queue.Queue()
        self.step_count = 0
        self.prof = os.environ.get('MM_PROFILE') == '1'
        self.prof_t = defaultdict(float)
        self.prof_n = defaultdict(int)
        self.mimi_thread = threading.Thread(target=self._mimi_loop, name='vc-mimi', daemon=True)
        self.thread = threading.Thread(target=self._loop, name='vc-scheduler', daemon=True)
        self.mimi_thread.start()
        self.thread.start()

    # ---------------------------------------------------------------- public
    def submit(self, spec, out, cancelled):
        entries = self.tts.prepare_script([spec['text']], padding_between=spec['settings']['padding_between'])
        self.submit_q.put((spec, entries, out, cancelled))

    # ---------------------------------------------------------------- Mimi thread
    def _mimi_loop(self):
        cpus = os.environ.get('MM_MIMI_CPUS')
        if cpus:  # Linux: pid 0 = this thread only; keeps Mimi off the LM cores and their SMT siblings
            os.sched_setaffinity(0, {int(c) for c in cpus.split(',')})
        mimi = self.tts.mimi
        with torch.no_grad():
            mimi.streaming_forever(self.max_batch)
            while True:
                cmd = self.mimi_q.get()
                kind = cmd[0]
                try:
                    if kind == 'reset':
                        mimi.reset_streaming(reset_mask=cmd[1])
                    elif kind == 'decode':
                        _, codes, mask, targets = cmd
                        mimi.set_exec_mask(mask)
                        tm = time.perf_counter()
                        pcm = mimi.decode(codes)
                        if self.prof:
                            self.prof_t['mimi.decode'] += time.perf_counter() - tm
                            self.prof_n['mimi'] += 1
                        for slot, out in targets:
                            out.put(('audio', pcm16(pcm[slot, 0])))
                    elif kind == 'finish':
                        cmd[1].put(cmd[2])
                except Exception as error:  # fail every row that had work in this command
                    traceback.print_exc()
                    if kind == 'decode':
                        for _, out in cmd[3]:
                            out.put(('error', error))

    # ---------------------------------------------------------------- scheduler thread
    def _admit(self, block):
        while self.free:
            try:
                spec, entries, out, cancelled = self.submit_q.get(block=block and not self.rows, timeout=0.05)
            except queue.Empty:
                return
            slot = self.free.pop(0)
            state = self.tts.machine.new_state(entries)
            row = Row(slot, spec, state, out, cancelled, self.ungenerated, self.n_streams, self.ct)
            self.core.reset_slot(slot)
            mask = torch.zeros(self.max_batch, dtype=torch.bool)
            mask[slot] = True
            self.mimi_q.put(('reset', mask))
            self.rows.append(row)
            block = False

    def _finish(self, row, item):
        if row.record is not None:
            row.out.put(('frames', torch.stack(row.record, -1)))
        self.rows.remove(row)
        self.free.append(row.slot)
        self.free.sort()
        self.mimi_q.put(('finish', row.out, item))

    def _loop(self):
        with torch.no_grad():
            while True:
                try:
                    self._admit(block=True)
                    if not self.rows:
                        continue
                    self._step()
                except Exception as error:
                    traceback.print_exc()
                    for row in list(self.rows):
                        self._finish(row, ('error', error))

    def _embed(self, seq):
        """Vendor LMModel.forward_text embedding sum for one row: seq [1, 33, 1] -> [1, D]."""
        lm = self.lm
        x = None
        for cb in range(lm.num_audio_codebooks):
            e = lm.emb[cb](seq[:, cb + self.audio_offset])
            x = e if x is None else x + e
        x = x + lm.text_emb(seq[:, 0])
        x = x + self.condition_sum.to(x)
        return x.reshape(1, -1)

    def _step(self):
        lm = self.lm
        # Stop rule (checked before stepping, as in TTSModel.generate) and cancellation.
        for row in list(self.rows):
            if row.cancelled.is_set():
                self._finish(row, ('error', InterruptedError('request cancelled')))
            elif row.state.end_step is not None and row.offset >= row.state.end_step + self.delay_steps + self.final_padding:
                self._finish(row, ('done', None))
            elif row.offset >= self.max_gen_length:
                self._finish(row, ('error', RuntimeError('upstream generation limit truncated speech')))
        rows = list(self.rows)
        if not rows:
            return
        tp = time.perf_counter
        t0 = tp()
        # 1. inputs and embeddings (per row, so each row's bits are independent of the batch)
        seqs = torch.empty(len(rows), self.n_streams, dtype=torch.long)
        for r, row in enumerate(rows):
            o = row.offset
            for k, d in enumerate(self.delays):
                seqs[r, k] = self.initial[k] if o <= d else row.cache[k, o % self.ct]
        if self.cpp_glue:
            x = self.core.embed_rows(seqs)
        else:
            x = torch.cat([self._embed(seqs[r].view(1, -1, 1)) for r in range(len(rows))])
        t1 = tp()
        hid, logits = self.core.backbone_step_slots(x, [r.slot for r in rows])
        t2 = tp()
        # 2. text token + state machine
        if self.cpp_glue:
            sampled = self.core.sample_text(logits, [row.gen for row in rows])
        else:
            sampled = [sample_row(logits[i].view(1, 1, 1, -1), self.temp, 25, row.gen) for i, row in enumerate(rows)]
        text = []
        for i, row in enumerate(rows):
            out_tok, _ = self.tts.machine.process(row.offset, row.state, sampled[i])
            text.append(out_tok)
        t3 = tp()
        # 3. depformer for rows past the lead
        audio = [None] * len(rows)
        t_dc = t_ds = t_de = 0.0
        full = [i for i, row in enumerate(rows) if row.offset >= self.delay_steps]
        if full and self.cpp_glue:
            tb = tp()
            codes = self.core.depformer_frame(hid[full], [text[i] for i in full], [rows[i].gen for i in full])
            t_dc += tp() - tb
            for j, i in enumerate(full):
                audio[i] = codes[j].tolist()
        elif full:
            h = hid[full]
            prev = [text[i] for i in full]
            codes = [[0] * self.dep_q for _ in full]
            for cb in range(self.dep_q):
                ta = tp()
                embs = []
                for p in prev:
                    t = torch.tensor([[p]], dtype=torch.long)
                    e = lm.depformer_text_emb(t) if cb == 0 else lm.depformer_emb[cb - 1](t)
                    embs.append(e.reshape(1, -1))
                tb = tp()
                dl = self.core.depformer_substep(cb, h, torch.cat(embs))
                tc = tp()
                for j, i in enumerate(full):
                    tok = sample_row(dl[j].view(1, 1, 1, -1), self.temp, 250, rows[i].gen)
                    codes[j][cb] = tok
                    prev[j] = tok
                t_de += tb - ta; t_dc += tc - tb; t_ds += tp() - tc
            for j, i in enumerate(full):
                audio[i] = codes[j]
        t4 = tp()
        # 4. delay mask, cache update, frames
        decode_targets = []
        frame_codes = torch.zeros(self.max_batch, self.dep_q, 1, dtype=torch.long)
        for i, row in enumerate(rows):
            o = row.offset
            a = audio[i] if audio[i] is not None else [self.zero] * self.dep_q
            a = [self.zero if o < self.delays[q + self.audio_offset] + self.delay_steps else a[q] for q in range(self.dep_q)]
            row.offset = o + 1
            pos = row.offset % self.ct
            row.cache[0, pos] = text[i]
            row.cache[1:1 + self.dep_q, pos] = torch.tensor(a, dtype=torch.long)
            if row.offset > self.max_delay:
                idx = [(row.offset - self.max_delay + d) % self.ct for d in self.delays[:self.dep_q + 1]]
                frame = torch.tensor([row.cache[k, idx[k]] for k in range(self.dep_q + 1)], dtype=torch.long)
                row.frames += 1
                if row.record is not None:
                    row.record.append(frame.clone())
                if row.frames > self.delay_steps:
                    if not bool((frame != -1).all()):
                        self._finish(row, ('error', RuntimeError('invalid upstream frame')))
                        continue
                    frame_codes[row.slot, :, 0] = frame[1:]
                    decode_targets.append((row.slot, row.out))
        if decode_targets:
            mask = torch.zeros(self.max_batch, dtype=torch.bool)
            for slot, _ in decode_targets:
                mask[slot] = True
            self.mimi_q.put(('decode', frame_codes, mask, decode_targets))
        self.step_count += 1
        if self.prof:
            t5 = tp()
            key = f"b{len(rows)}_{'full' if full else 'lead'}"
            for name, v in (('embed', t1 - t0), ('backbone', t2 - t1), ('text_sample', t3 - t2), ('dep_emb', t_de),
                            ('dep_core', t_dc), ('dep_sample', t_ds), ('bookkeep', t5 - t4), ('total', t5 - t0)):
                self.prof_t[key + '.' + name] += v
            self.prof_n[key] += 1
            if self.step_count % 200 == 0:
                print('MM_PROFILE ' + ' '.join(f"{k}={1000 * v / self.prof_n[k.split('.')[0]]:.1f}ms"
                                                 for k, v in sorted(self.prof_t.items())), file=sys.stderr, flush=True)


def build_batched_backend(assets, max_batch):
    import os
    import sys
    from pathlib import Path
    from adapters_native.kyutai_reference import Backend as Reference
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import engine as mm_engine

    class BatchedBackend(Reference):
        def __init__(self):
            # MM_LOAD=bf16 keeps the checkpoint's bf16 tensors as the only copy of the big weights (no fp32 model).
            super().__init__(assets, 'cpu', 'bfloat16' if os.environ.get('MM_LOAD', 'fp32') == 'bf16' else 'float32')
            self.engine = mm_engine.HybridEngine(self.tts, self.condition, free_fp32=True)
            self.scheduler = Scheduler(self.tts, self.engine, self.condition, max_batch=max_batch)
            rev_file = here / 'REVISION'
            self.identity.update({
                "engine": "multimodal_kyutai_cpu_hybrid",
                "multimodal_revision": rev_file.read_text().strip() if rev_file.exists() else 'unknown',
                "dtype": "torch.float32",
                "weight_storage": "checkpoint bf16 kept as bf16 and widened to fp32 in registers (exact); fp32 arithmetic",
                "precision_tier": "X (reference CPU dtype: fp32 arithmetic on the checkpoint's exact weights)",
                "lm_threads": os.environ.get('MM_LM_THREADS'), "lm_cpus": os.environ.get('MM_LM_CPUS'),
                "torch_threads": torch.get_num_threads(), "mimi_pipeline": True,
                "load": os.environ.get('MM_LOAD', 'fp32'), "mimi_dtype": str(next(self.tts.mimi.parameters()).dtype),
                "batching": f"continuous, max_batch={max_batch}, per-row torch.Generator seeded per request",
                "seed_policy": "per_request_generator_same_draws_as_b1_reference",
            })

        def chunks(self, spec, cancelled):
            out: queue.Queue = queue.Queue()
            self.scheduler.submit(spec, out, cancelled)
            while True:
                try:
                    kind, value = out.get(timeout=0.05)
                except queue.Empty:
                    if cancelled.is_set():
                        return
                    continue
                if kind == 'done':
                    return
                if kind == 'error':
                    raise value
                yield value

    return BatchedBackend()
