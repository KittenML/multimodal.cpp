"""Multimodal.cpp Kyutai CPU engine, Python-hosted comparison implementation.

The vendor's Python TTSModel keeps the text front end, the TTS state machine, sampling (same
torch RNG stream), embeddings and the Mimi decoder.  The two heavy, memory-bound parts of every
step -- the 16-layer backbone and the 32 depformer sub-steps -- run in C++ (kyutai_cpu_ext.cpp)
on the checkpoint's bf16 weights with fp32 arithmetic (X tier).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load_ext(verbose=False):
    import sys
    from torch.utils.cpp_extension import load
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')  # venv ninja
    build = Path(os.environ.get('MM_KYUTAI_BUILD', 'build/kyutai_cpu'))
    build.mkdir(parents=True, exist_ok=True)
    return load(name='mm_kyutai_cpu', sources=[str(HERE / 'kyutai_cpu_ext.cpp')],
                extra_cflags=['-O3', '-mavx2', '-mfma', '-mf16c', '-ffp-contract=off', '-std=c++17'],
                build_directory=str(build), verbose=verbose)


def _drop(linear: nn.Module):
    """Free the fp32 copy after the bf16 copy was handed to C++ (keeps dtype/device for moshi state init)."""
    w = linear.weight
    linear.weight = nn.Parameter(torch.empty(0, dtype=w.dtype, device=w.device), requires_grad=False)


class HybridEngine:
    def __init__(self, tts, condition, free_fp32=True):
        # bf16-loaded model (MM_LOAD=bf16): the C++ core shares the checkpoint's bf16 tensors (no copy), and the
        # small modules whose maths stays in Python are upcast to fp32 (exact), matching the fp32 reference.
        self.bf16_load = tts.lm.dtype == torch.bfloat16
        if self.bf16_load:
            free_fp32 = False
            lm0 = tts.lm
            for mod in (lm0.emb, lm0.text_emb, lm0.depformer_emb, lm0.depformer_text_emb):
                mod.float()
        self.ext = load_ext()
        self.core = self.ext.KyutaiCpu()
        self.tts = tts
        lm = tts.lm
        self.lm = lm
        D = lm.dim
        kv_w = []
        for layer in lm.transformer.layers:
            sa, ca, gate = layer.self_attn, layer.cross_attention, layer.gating
            assert len(sa.in_projs) == 1 and ca is not None
            self.core.add_backbone_layer(
                layer.norm1.alpha.detach().view(-1), sa.in_projs[0].weight.detach(), sa.out_projs[0].weight.detach(),
                layer.norm_cross.weight.detach(), layer.norm_cross.bias.detach(), ca.in_projs[0].weight.detach(),
                ca.out_projs[0].weight.detach(), layer.norm2.alpha.detach().view(-1),
                gate.linear_in.weight.detach(), gate.linear_out.weight.detach())
            kv_w.append(ca.in_projs[0].weight.detach()[D:].float())   # fp32 values == vendor fp32 weights
        self.core.set_backbone_head(lm.out_norm.alpha.detach().view(-1), lm.text_linear.weight.detach())
        assert lm.text_linear.bias is None
        for layer in lm.depformer.layers:
            sa = layer.self_attn
            self.core.add_dep_layer(
                layer.norm1.alpha.detach().view(-1), layer.norm2.alpha.detach().view(-1),
                [m.weight.detach() for m in sa.in_projs], [m.weight.detach() for m in sa.out_projs],
                [g.linear_in.weight.detach() for g in layer.gating], [g.linear_out.weight.detach() for g in layer.gating])
        sched = list(lm.depformer_weights_per_step_schedule)
        self.core.set_dep_io([m.weight.detach() for m in lm.depformer_in], [m.weight.detach() for m in lm.linears], sched)
        assert all(isinstance(n, nn.Identity) for n in lm.depformer_norms)
        # Cross K/V for the configured voice, with the vendor's exact fp32 math (nn.functional.linear on fp32 weights).
        self._kv_w_bf16 = [w.to(torch.bfloat16).contiguous() for w in kv_w]
        with torch.no_grad():
            ct = lm.condition_provider.prepare_and_provide([condition])
            src = lm.fuser.get_cross(ct).to(torch.float32)   # vendor fp32 path: .to(fp32) is a no-op
            self._set_cross(src, kv_w)
        del kv_w
        if free_fp32:
            for layer in lm.transformer.layers:
                for m in (layer.self_attn.in_projs[0], layer.self_attn.out_projs[0], layer.cross_attention.in_projs[0],
                          layer.cross_attention.out_projs[0], layer.gating.linear_in, layer.gating.linear_out):
                    _drop(m)
            _drop(lm.text_linear)
            for layer in lm.depformer.layers:
                for m in list(layer.self_attn.in_projs) + list(layer.self_attn.out_projs):
                    _drop(m)
                for g in layer.gating:
                    _drop(g.linear_in); _drop(g.linear_out)
            for m in list(lm.depformer_in) + list(lm.linears):
                _drop(m)
        self._last_state = None
        lm.forward_text = self.forward_text
        lm.forward_depformer = self.forward_depformer

    def _set_cross(self, src, kv_w=None):
        # src: [1, Tc, D] fp32
        D = self.lm.dim
        if kv_w is not None:
            ks, vs = [], []
            for w in kv_w:
                kv = F.linear(src, w)[0]          # [Tc, 2D] exactly as _compute_cross_attention
                ks.append(kv[:, :D]); vs.append(kv[:, D:])
            K, V = torch.stack(ks), torch.stack(vs)
        else:
            K, V = self.core.project_cross(src[0], self._kv_w_bf16)
        self.core.set_cross(K, V)
        self._cross_src = src[:1].clone()

    def forward_text(self, sequence, sum_condition=None, cross_attention_src=None):
        lm = self.lm
        B, K, S = sequence.shape
        assert S == 1, 'decode steps only'
        input_ = None
        for cb_index in range(lm.num_audio_codebooks):
            audio_emb = lm.emb[cb_index](sequence[:, cb_index + lm.audio_offset])
            input_ = audio_emb if input_ is None else input_ + audio_emb
        text_emb = lm.text_emb(sequence[:, 0])
        input_ = text_emb if input_ is None else input_ + text_emb
        if sum_condition is not None:
            input_ = input_ + sum_condition.to(input_)
        state = lm.transformer._streaming_state
        if state is not self._last_state:
            self._last_state = state
            self.core.reset(B)
            src = cross_attention_src.to(input_)
            if not all(torch.equal(src[b:b + 1], self._cross_src) for b in range(src.shape[0])):
                assert all(torch.equal(src[b:b + 1], src[:1]) for b in range(src.shape[0])), 'one voice per batch'
                self._set_cross(src[:1])
        hid, logits = self.core.backbone_step(input_.reshape(B, -1))
        return hid.view(B, 1, -1), logits.view(B, 1, 1, -1)

    def forward_depformer(self, depformer_cb_index, sequence, transformer_out):
        lm = self.lm
        B = sequence.shape[0]
        if depformer_cb_index == 0:
            tok = lm.depformer_text_emb(sequence[:, 0])
        else:
            tok = lm.depformer_emb[depformer_cb_index - 1](sequence[:, 0])
        logits = self.core.depformer_substep(depformer_cb_index, transformer_out.reshape(B, -1), tok.reshape(B, -1))
        return logits.view(B, 1, 1, -1)
