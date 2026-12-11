#!/usr/bin/env python3
"""Export Mithi v1 Flash (publisher package, HF rev 01716823) to the Multimodal.cpp mithi-hip pack.

Offline tool (build/packaging step, never in the serving path). Run on a rented host with the publisher env:
    python export_pack.py --assets assets/mithi --out path/to/pack
Writes <out>/mithi.safetensors (fp32 tensors; the checkpoint is bf16, so every value is exactly representable) and
<out>/mithi.json (vocab, voices, settings, code tables, front-end constants).

Layouts (row-major):
  linear W        (Out, In)            PyTorch layout; the engine computes X @ W^T
  conv1d taps     (K, Cout, Cin)       one (Cout, Cin) matrix per tap           [kokoro-hip convention]
  convT as GEMM   (K*Cout, Cin)        row k*Cout+co holds W_pt[:, co, k]       [kokoro-hip convention]
  LSTM            wih (2*4H, In) fwd|bwd, b (2*4H) = b_ih+b_hh, whhT_{f,b} (H, 4H)
Weight norm (torch.nn.utils.parametrizations) is resolved by reading module.weight.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    from mithi_tts import frontend as fe
    from mithi_tts import prosody as P
    from safetensors.torch import save_file

    m = Mithi(a.assets, device='cpu')
    T = {}

    def put(name, t):
        assert name not in T, name
        T[name] = t.detach().float().contiguous().cpu().clone()

    def lin(name, mod, bias=True):
        put(name + '.w', mod.weight)
        if bias:
            put(name + '.b', mod.bias)

    def conv(name, mod, bias=True):
        put(name + '.w', mod.weight.permute(2, 0, 1))
        if bias and mod.bias is not None:
            put(name + '.b', mod.bias)

    def convT(name, mod):
        w = mod.weight
        cin, cout, k = w.shape
        put(name + '.w', w.permute(2, 1, 0).reshape(k * cout, cin))
        put(name + '.b', mod.bias)

    def lstm(name, mod):
        put(name + '.wih', torch.cat([mod.weight_ih_l0, mod.weight_ih_l0_reverse], 0))
        put(name + '.b', torch.cat([mod.bias_ih_l0 + mod.bias_hh_l0, mod.bias_ih_l0_reverse + mod.bias_hh_l0_reverse], 0))
        put(name + '.whhT_f', mod.weight_hh_l0.t())
        put(name + '.whhT_b', mod.weight_hh_l0_reverse.t())

    def adain(name, mod):
        lin(name + '.fc', mod.fc)
        put(name + '.inw', mod.norm.weight)
        put(name + '.inb', mod.norm.bias)

    def resblk1d(name, blk):
        adain(name + '.n1', blk.norm1)
        adain(name + '.n2', blk.norm2)
        conv(name + '.c1', blk.conv1)
        conv(name + '.c2', blk.conv2)
        if blk.learned_sc:
            put(name + '.sc.w', blk.conv1x1.weight[:, :, 0])
        if blk.upsample_type != 'none':
            put(name + '.pool.w', blk.pool.weight[:, 0, :])
            put(name + '.pool.b', blk.pool.bias)

    def adainres1(name, blk):
        for j in range(3):
            adain(f'{name}.{j}.n1', blk.adain1[j])
            adain(f'{name}.{j}.n2', blk.adain2[j])
            conv(f'{name}.{j}.c1', blk.convs1[j])
            conv(f'{name}.{j}.c2', blk.convs2[j])
            put(f'{name}.{j}.a1', blk.alpha1[j].reshape(-1))
            put(f'{name}.{j}.a2', blk.alpha2[j].reshape(-1))

    # ---- IndicBERT (ALBERT, shared layer) ----
    b = m.text_enc.bert
    e = b.embeddings
    put('ib.wemb', e.word_embeddings.weight)
    put('ib.pemb', e.position_embeddings.weight)
    put('ib.temb', e.token_type_embeddings.weight[0])
    put('ib.eln.g', e.LayerNorm.weight)
    put('ib.eln.b', e.LayerNorm.bias)
    lin('ib.map', b.encoder.embedding_hidden_mapping_in)
    L = b.encoder.albert_layer_groups[0].albert_layers[0]
    at = L.attention
    put('ib.qkv.w', torch.cat([at.query.weight, at.key.weight, at.value.weight], 0))
    put('ib.qkv.b', torch.cat([at.query.bias, at.key.bias, at.value.bias], 0))
    lin('ib.o', at.dense)
    put('ib.aln.g', at.LayerNorm.weight)
    put('ib.aln.b', at.LayerNorm.bias)
    lin('ib.ffn', L.ffn)
    lin('ib.ffo', L.ffn_output)
    put('ib.fln.g', L.full_layer_layer_norm.weight)
    put('ib.fln.b', L.full_layer_layer_norm.bias)
    cfgb = b.config
    assert cfgb.hidden_act == 'gelu' and cfgb.num_hidden_layers == 12 and cfgb.hidden_size == 768, cfgb

    # ---- prosody writer ----
    w = m.writer
    put('wr.tok', w.tok.weight)
    lin('wr.word', w.word)
    put('wr.no_word', w.no_word)
    put('wr.spk', w.spk.weight)
    put('wr.lang', w.lang.weight)
    put('wr.enc_pos.w', w.enc_pos.weight[:, 0, :])     # (384, 7)
    put('wr.enc_pos.b', w.enc_pos.bias)
    for i, lay in enumerate(w.enc.layers):
        p = f'wr.enc{i}.'
        assert lay.norm_first
        put(p + 'qkv.w', lay.self_attn.in_proj_weight)
        put(p + 'qkv.b', lay.self_attn.in_proj_bias)
        lin(p + 'o', lay.self_attn.out_proj)
        lin(p + 'ff1', lay.linear1)
        lin(p + 'ff2', lay.linear2)
        lin(p + 'n1', lay.norm1)
        lin(p + 'n2', lay.norm2)
    lin('wr.enc_norm', w.enc_norm)
    for k, emb in enumerate(w.code_emb):
        put(f'wr.code{k}', emb.weight)
    put('wr.start', w.start)
    for i, lay in enumerate(w.dec.layers):
        p = f'wr.dec{i}.'
        assert lay.norm_first
        put(p + 'qkv.w', lay.self_attn.in_proj_weight)
        put(p + 'qkv.b', lay.self_attn.in_proj_bias)
        lin(p + 'o', lay.self_attn.out_proj)
        D = w.d
        ipw, ipb = lay.multihead_attn.in_proj_weight, lay.multihead_attn.in_proj_bias
        put(p + 'caq.w', ipw[:D]); put(p + 'caq.b', ipb[:D])
        put(p + 'cakv.w', ipw[D:]); put(p + 'cakv.b', ipb[D:])      # (2D, D): k rows then v rows
        lin(p + 'cao', lay.multihead_attn.out_proj)
        lin(p + 'ff1', lay.linear1)
        lin(p + 'ff2', lay.linear2)
        lin(p + 'n1', lay.norm1)
        lin(p + 'n2', lay.norm2)
        lin(p + 'n3', lay.norm3)
    lin('wr.dec_norm', w.dec_norm)
    for k, hd in enumerate(w.depth):
        lin(f'wr.h{k}.1', hd[0])
        lin(f'wr.h{k}.2', hd[2])

    # ---- Kokoro text encoder + iSTFTNet decoder (same names as kokoro-hip) ----
    t = m.kokoro.text_encoder
    put('te.emb', t.embedding.weight)
    for i in range(3):
        conv(f'te.cnn{i}', t.cnn[i][0])
        put(f'te.cnn{i}.ln.g', t.cnn[i][1].gamma)
        put(f'te.cnn{i}.ln.b', t.cnn[i][1].beta)
    lstm('te.lstm', t.lstm)
    d = m.kokoro.decoder
    put('dec.F0conv.w', d.F0_conv.weight.reshape(-1))
    put('dec.F0conv.b', d.F0_conv.bias)
    put('dec.Nconv.w', d.N_conv.weight.reshape(-1))
    put('dec.Nconv.b', d.N_conv.bias)
    put('dec.asr.w', d.asr_res[0].weight[:, :, 0])
    put('dec.asr.b', d.asr_res[0].bias)
    resblk1d('dec.enc', d.encode)
    for i in range(4):
        resblk1d(f'dec.dec{i}', d.decode[i])
    g = d.generator
    put('gen.src.w', g.m_source.l_linear.weight.reshape(-1))
    put('gen.src.b', g.m_source.l_linear.bias)
    nc0 = g.noise_convs[0]
    assert nc0.kernel_size == (12,) and nc0.stride == (6,) and nc0.padding == (3,)
    put('gen.nc0.w', nc0.weight.permute(0, 2, 1).reshape(nc0.weight.shape[0], -1))
    put('gen.nc0.b', nc0.bias)
    put('gen.nc1.w', g.noise_convs[1].weight[:, :, 0])
    put('gen.nc1.b', g.noise_convs[1].bias)
    adainres1('gen.nres0', g.noise_res[0])
    adainres1('gen.nres1', g.noise_res[1])
    convT('gen.ups0', g.ups[0])
    convT('gen.ups1', g.ups[1])
    for i in range(6):
        adainres1(f'gen.rb{i}', g.resblocks[i])
    conv('gen.post', g.conv_post)

    for v in m.voices:
        pk = m.packs[v]
        put(f'voice.{v}', pk.reshape(pk.shape[0], -1))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(T, str(out / 'mithi.safetensors'))
    s = m.settings
    meta = {
        'format': 'mithi-hip-pack-1', 'model': 'Oomni/mithi-v1-flash', 'revision': '01716823f690fe90d986d2deeb2d52e589fbf157',
        'vocab': m.vocab, 'voices': m.voices, 'settings': s, 'writer_langs': P.WRITER_LANGS, 'langs': list(fe.LANGS),
        'pause_ids': sorted(int(x) for x in fe.PAUSE_IDS), 'breath_id': int(fe.BREATH_ID),
        'abs_classes': P.ABS_CLASSES, 'rel_classes': P.REL_CLASSES, 'names': P.NAMES,
        'D_P': P.D_P, 'D_E': P.D_E, 'N_ST': P.N_ST, 'N_E': P.N_E, 'PITCH_NONE': P.PITCH_NONE, 'REF_P': P.REF_P,
        'REF_E': P.REF_E, 'voice_pack_rows': {v: int(m.packs[v].shape[0]) for v in m.voices},
    }
    (out / 'mithi.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    n = sum(x.numel() for x in T.values())
    print(json.dumps({'tensors': len(T), 'params': n, 'mb': round(n * 4 / 1e6, 1)}))


if __name__ == '__main__':
    main()
