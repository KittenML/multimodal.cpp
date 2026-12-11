"""Build the vieneu-hip weight pack (one safetensors file) from the vendor VieNeu-TTS v3 Turbo model + MOSS codec.

Run after verifying the publisher's checkpoint and codec at the revisions in the asset manifest.

  python make_pack.py --source SOURCE --assets ASSETS --out vieneu-hip.safetensors

Tensor names are the contract with models/vieneu/hip/vn_engine.cc (load_weights). Values are copied bit for bit
(bf16 LM, fp32 codec); derived tensors are computed by the vendor's own modules on the device:
  lm.rope_cs   the backbone rotary table: semantic_backbone.rotary_emb(x_bf16, positions) -> cos | sin (bf16 values)
  lm.anchors   per preset voice: model.xvec_proj(speaker_emb) in the model dtype (the anchor _build_inputs_embeds adds)
  codec.rlfq   per quantizer i and code c: quantizer_i.decode_code(c) (codebook -> weight-normed out_proj + bias)
"""
import argparse, hashlib, json, math, os, sys
from pathlib import Path

import torch

def load_vendor(source, assets, device):
    root = Path(assets).resolve()
    pin = {
        'model_revision': '61b85e3d937fbbacb387714180e8182823512523',
        'code_revision': '22dd2ef2a89bba24a77da6dbc84c75f7f4fda05b',
        'model_subfolder': 'update',
        'voice': 'Hải Đăng',
    }
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VIENEU_WATERMARK='0')
    sys.path[:0] = [str(Path(source) / 'src'), str(source)]
    from vieneu import Vieneu
    tts = Vieneu(mode='v3turbo', backend='pytorch', device=device, precision='fp32',
                 backbone_repo=str(root / 'model'), model_subfolder=pin['model_subfolder'],
                 moss_tokenizer=str(root / 'codec'), dtype='bfloat16', threads=0, max_streams=1)
    if torch.device(device).type == 'cpu':
        # The vendor CPU route loads the language model as FP32. The HIP pack
        # still needs BF16 model weights and derived tensors, with the FP32 codec.
        tts.engine.model.to(dtype=torch.bfloat16)
    return tts, pin, root


def bf(t):
    t = t.detach()
    assert t.dtype == torch.bfloat16, t.dtype
    return t.contiguous().cpu()


def f32(t):
    t = t.detach()
    assert t.dtype == torch.float32, t.dtype
    return t.contiguous().cpu()


@torch.no_grad()
def build(tts, pin, max_pos):
    eng = tts.engine          # VieNeuTTSv3Turbo (model, codec, tokenizer, speaker anchor)
    m = eng.model
    cfg = m.config
    T = {}
    T['lm.text_emb'] = bf(m.text_embeddings.weight)
    head = torch.zeros(432, cfg.hidden_size, dtype=torch.bfloat16)
    head[:cfg.text_vocab_size] = bf(m.text_lm_head.weight)
    T['lm.text_head'] = head
    assert all(m.audio_lm_heads[c].weight.data_ptr() == m.audio_embeddings[c].weight.data_ptr() or
               torch.equal(m.audio_lm_heads[c].weight, m.audio_embeddings[c].weight) for c in range(cfg.n_vq))
    assert torch.equal(m.text_lm_head.weight, m.text_embeddings.weight)
    T['lm.audio_emb'] = torch.stack([bf(m.audio_embeddings[c].weight) for c in range(cfg.n_vq)])
    bb = m.semantic_backbone
    for l, L in enumerate(bb.layers):
        p = f'lm.bb.{l}.'
        a = L.self_attn
        T[p + 'in_norm'] = bf(L.input_layernorm.weight)
        T[p + 'qkv'] = torch.cat([bf(a.q_proj.weight), bf(a.k_proj.weight), bf(a.v_proj.weight)])
        assert a.q_proj.bias is None and a.k_proj.bias is None and a.v_proj.bias is None
        T[p + 'q_norm'] = bf(a.q_norm.weight)
        T[p + 'k_norm'] = bf(a.k_norm.weight)
        T[p + 'o'] = bf(a.o_proj.weight)
        T[p + 'post_norm'] = bf(L.post_attention_layernorm.weight)
        T[p + 'gate_up'] = torch.cat([bf(L.mlp.gate_proj.weight), bf(L.mlp.up_proj.weight)])
        T[p + 'down'] = bf(L.mlp.down_proj.weight)
    T['lm.bb.norm'] = bf(bb.norm.weight)
    ad = m.acoustic_decoder
    assert len(ad.layers) == 1, f'acoustic decoder has {len(ad.layers)} layers; the HIP engine implements 1'
    A = ad.layers[0]
    T['lm.ad.pe'] = bf(ad.slot_pos_emb.weight)
    T['lm.ad.norm1'] = bf(A.norm1.weight)
    T['lm.ad.qkv'] = bf(A.attn.qkv.weight)
    T['lm.ad.q_norm'] = bf(A.attn.q_norm.weight)
    T['lm.ad.k_norm'] = bf(A.attn.k_norm.weight)
    T['lm.ad.o'] = bf(A.attn.o_proj.weight)
    T['lm.ad.norm2'] = bf(A.norm2.weight)
    T['lm.ad.gate_up'] = torch.cat([bf(A.ff_gate.weight), bf(A.ff_up.weight)])
    T['lm.ad.down'] = bf(A.ff_down.weight)
    T['lm.ad.norm'] = bf(ad.norm.weight)
    dev = bb.norm.weight.device
    pos = torch.arange(max_pos, device=dev).view(1, -1)
    x = torch.zeros(1, max_pos, cfg.hidden_size, device=dev, dtype=torch.bfloat16)
    cos, sin = bb.rotary_emb(x, pos)
    assert cos.shape[-1] == 64 and torch.equal(cos[..., :32], cos[..., 32:])
    T['lm.rope_cs'] = torch.cat([cos[0, :, :32].float(), sin[0, :, :32].float()], dim=1).contiguous().cpu()
    # voices: speaker anchors (+ reference codes when the voice prompt carries them)
    voices = []
    anchors = []
    presets = tts._preset_voices
    order = [pin['voice']] + [n for n in presets if n != pin['voice']]   # the board voice is voice 0
    for name in order:
        v = presets[name]
        spk = eng._resolve_speaker_emb(v['speaker_emb'])           # (1, 192) fp32 on the device
        rc = v.get('codes')
        rc = [] if rc is None else [[int(c) for c in fr] for fr in __import__('numpy').asarray(rc).reshape(-1, 16).tolist()]
        entry = {'name': name, 'anchor': -1, 'ref_codes': rc}
        assert all(len(fr) == 16 for fr in entry['ref_codes'])
        if spk is not None and m.xvec_proj is not None:
            an = m.xvec_proj(spk.to(m.text_embeddings.weight.dtype))[0]   # as _build_inputs_embeds computes it
            entry['anchor'] = len(anchors)
            anchors.append(bf(an))
        voices.append(entry)
    if anchors:
        T['lm.anchors'] = torch.stack(anchors)
    # codec
    tok = eng.audio_tokenizer
    q = tok.quantizer
    nq = len(q.quantizers)
    codes = torch.arange(1024, device=next(tok.parameters()).device).view(1, 1024)
    T['codec.rlfq'] = torch.stack([f32(q.quantizers[i].decode_code(codes).float()[0].transpose(0, 1)) for i in range(nq)])
    T['codec.q_out_w'] = f32(q.output_proj.weight.squeeze(-1))
    T['codec.q_out_b'] = f32(q.output_proj.bias)
    mods = list(tok.decoder)
    stages = []
    tpf = 1
    patch_before = []
    si = 0
    for i, mod in enumerate(mods):
        name = type(mod).__name__
        if name.endswith('PatchedPretransform'):
            if i < len(mods) - 1:
                tpf *= mod.patch_size
                patch_before.append(mod.patch_size)
            else:
                assert mod.patch_size == 240
            continue
        tr = mod.transformer
        p = f'codec.s{si}.'
        T[p + 'in'] = f32(mod.input_proj.weight)
        T[p + 'out'] = f32(mod.output_proj.weight)
        layers = list(tr.layers)
        ctx = int(layers[0].self_attn.context)
        for l, L in enumerate(layers):
            q_ = f'{p}{l}.'
            assert type(L.norm1).__name__ == 'LayerNorm' and abs(L.norm1.eps - 1e-5) < 1e-12
            T[q_ + 'n1_w'] = f32(L.norm1.weight)
            T[q_ + 'n1_b'] = f32(L.norm1.bias)
            T[q_ + 'in_proj'] = f32(L.self_attn.in_proj.weight)
            T[q_ + 'out_proj'] = f32(L.self_attn.out_proj.weight)
            T[q_ + 'ls1'] = f32(L.layer_scale_1.scale)
            T[q_ + 'n2_w'] = f32(L.norm2.weight)
            T[q_ + 'n2_b'] = f32(L.norm2.bias)
            T[q_ + 'ff1'] = f32(L.ffn[0].weight)
            T[q_ + 'ff2'] = f32(L.ffn[2].weight)
            T[q_ + 'ls2'] = f32(L.layer_scale_2.scale)
            assert int(L.self_attn.context) == ctx
        maxp = float(tr.rope.max_period)
        stages.append({'din': mod.input_proj.weight.shape[1], 'dout': mod.output_proj.weight.shape[0],
                       'layers': len(layers), 'context': ctx, 'tpf': tpf, 'max_period': maxp})
        si += 1
    assert patch_before == [4, 2, 2, 2], patch_before
    fc = float(torch.tensor(-math.log(stages[0]['max_period']) * 2 / 64, dtype=torch.float32).item())
    config = {'rms_eps': float(cfg.rms_norm_eps), 'rep_window': 64, 'hidden': cfg.hidden_size,
              'text_vocab': cfg.text_vocab_size, 'n_vq': cfg.n_vq, 'max_pos': max_pos,
              'codec': {'ln_eps': 1e-5, 'fc': fc, 'stages': stages}}
    return T, config, voices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-pos', type=int, default=2048)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    tts, pin, _ = load_vendor(a.source, a.assets, a.device)
    T, config, voices = build(tts, pin, a.max_pos)
    from safetensors.torch import save_file
    vocab = {}
    tk = getattr(tts.engine, 'tokenizer', None)
    if tk is not None and hasattr(tk, 'get_vocab'):
        vocab = tk.get_vocab()
    meta = {'config': json.dumps(config), 'voices': json.dumps(voices), 'vocab': json.dumps(vocab, ensure_ascii=False),
            'source': json.dumps({'model_revision': pin['model_revision'], 'code_revision': pin['code_revision']})}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(T, str(out), metadata=meta)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({'pack': str(out), 'sha256': h, 'tensors': len(T), 'voices': [v['name'] for v in voices],
                      'config': config}, indent=1))


if __name__ == '__main__':
    main()
