"""Turbo pack exporter (asset preparation, NOT the serving path).

Loads the pinned Chatterbox Turbo reference (chatterbox-tts from adapters/requirements-turbo.lock.txt) on CPU in
fp32 and writes one safetensors pack that the C++ plugin (models/turbo) memory-maps:

  t3.*      GPT-2 medium T3 weights in the layout of models/turbo/t3/turbo_t3.h (HF Conv1D [in][out]), plus
            t3.prefix [P,1024]: the built-in voice's conditioning embeddings (T3.prepare_conditioning, before wpe).
  s3.*      the S3Gen state_dict under its own names (flow.*, mel2wav.* with weight norm folded once, exactly
            remove_parametrizations(leave_parametrized=True)).
  voice.*   built-in voice for S3Gen: prompt_token [Np] int32, prompt_feat [P,80], spk_cond [80]
            (= spk_embed_affine_layer(F.normalize(embedding))), all computed by the reference modules.
  perth.*   Perth implicit watermarker encoder (7 Conv1d) state_dict.
  meta      JSON (in the safetensors __metadata__): source pins, shapes, special tokens, tokenizer files copied next
            to the pack (vocab.json, merges.txt, added_tokens.json / tokenizer.json).

usage: python export_pack.py --assets assets/turbo --out path/to/turbo-x-f32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from safetensors.torch import save_file
    import chatterbox
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = ChatterboxTurboTTS.from_local(a.assets, device='cpu')
    t = {}
    meta = {'format': 'multimodal-turbo-pack-1', 'chatterbox_version': getattr(chatterbox, '__version__', '?'),
            'chatterbox_file': chatterbox.__file__}
    with torch.inference_mode():
        # ---- T3 ----
        t3 = m.t3
        tf = t3.tfmr
        t['t3.wpe'] = tf.wpe.weight
        t['t3.text_emb'] = t3.text_emb.weight
        t['t3.speech_emb'] = t3.speech_emb.weight
        t['t3.ln_f.w'] = tf.ln_f.weight
        t['t3.ln_f.b'] = tf.ln_f.bias
        t['t3.head.w'] = t3.speech_head.weight                     # [V,1024] (nn.Linear)
        t['t3.head.b'] = t3.speech_head.bias if t3.speech_head.bias is not None else torch.zeros(t3.speech_head.weight.shape[0])
        for i, blk in enumerate(tf.h):
            p = f't3.h.{i}.'
            t[p + 'ln_1.w'] = blk.ln_1.weight; t[p + 'ln_1.b'] = blk.ln_1.bias
            t[p + 'attn.w'] = blk.attn.c_attn.weight; t[p + 'attn.b'] = blk.attn.c_attn.bias
            t[p + 'proj.w'] = blk.attn.c_proj.weight; t[p + 'proj.b'] = blk.attn.c_proj.bias
            t[p + 'ln_2.w'] = blk.ln_2.weight; t[p + 'ln_2.b'] = blk.ln_2.bias
            t[p + 'fc.w'] = blk.mlp.c_fc.weight; t[p + 'fc.b'] = blk.mlp.c_fc.bias
            t[p + 'fcp.w'] = blk.mlp.c_proj.weight; t[p + 'fcp.b'] = blk.mlp.c_proj.bias
            assert blk.ln_1.eps == 1e-5 and blk.ln_2.eps == 1e-5
        assert tf.ln_f.eps == 1e-5
        meta['t3'] = {'n_layer': len(tf.h), 'input_pos_emb': str(getattr(t3.hp, 'input_pos_emb', None)),
                      'start_speech': int(t3.hp.start_speech_token), 'stop_speech': int(t3.hp.stop_speech_token),
                      'start_text': int(t3.hp.start_text_token), 'stop_text': int(t3.hp.stop_text_token),
                      'activation': str(tf.config.activation_function), 'n_positions': int(tf.config.n_positions)}
        dummy = torch.tensor([[0]])
        start = torch.tensor([[t3.hp.start_speech_token]])
        emb, len_cond = t3.prepare_input_embeds(t3_cond=m.conds.t3, text_tokens=dummy, speech_tokens=start, cfg_weight=0.0)
        t['t3.prefix'] = emb[0, :len_cond].contiguous()
        # check: the text and speech parts are plain table lookups (no learned text/speech pos emb in Turbo)
        assert torch.equal(emb[0, len_cond], t3.text_emb.weight[0]), 'text embedding is not a plain lookup'
        assert torch.equal(emb[0, len_cond + 1], t3.speech_emb.weight[t3.hp.start_speech_token]), 'speech embedding is not a plain lookup'
        meta['t3']['prefix_len'] = int(len_cond)
        # ---- S3Gen ----
        s3 = m.s3gen
        from torch.nn.utils import parametrize
        folded = 0
        for mod in s3.mel2wav.modules():
            if parametrize.is_parametrized(mod, 'weight'):
                parametrize.remove_parametrizations(mod, 'weight', leave_parametrized=True)
                folded += 1
        for mod in s3.mel2wav.modules():       # old-style weight_norm hooks, if any
            if hasattr(mod, 'weight_g'):
                torch.nn.utils.remove_weight_norm(mod)
                folded += 1
        meta['s3_weight_norm_folded'] = folded
        for k, v in s3.state_dict().items():
            if k.startswith('tokenizer.') or k.startswith('speaker_encoder.'):
                continue
            t['s3.' + k] = v
        g = m.conds.gen
        emb_spk = F.normalize(torch.atleast_2d(g['embedding']).float(), dim=1)
        t['voice.spk_cond'] = s3.flow.spk_embed_affine_layer(emb_spk)[0]
        t['voice.prompt_token'] = torch.atleast_2d(g['prompt_token'])[0].to(torch.int32)
        pf = g['prompt_feat']
        while pf.ndim > 2:
            pf = pf[0]
        t['voice.prompt_feat'] = pf.float()
        meta['voice'] = {'prompt_tokens': int(t['voice.prompt_token'].numel()), 'prompt_frames': int(pf.shape[0])}
        meta['s3'] = {'trim_fade_len': int(len(s3.trim_fade)), 'sr': int(m.sr)}
        t['s3.trim_fade'] = s3.trim_fade.float()
        # ---- Perth ----
        try:
            import perth
            wm = perth.PerthImplicitWatermarker()
            for k, v in wm.perth_net.encoder.state_dict().items():
                t['perth.encoder.' + k] = v
            hp = wm.perth_net.hp
            meta['perth'] = dict(hp._asdict()) if hasattr(hp, '_asdict') else {}
            meta['perth']['subband'] = int(wm.perth_net.encoder.subband)
        except Exception as e:  # recorded; the plugin refuses to start with watermark on and no perth tensors
            meta['perth_error'] = repr(e)
    t = {k: v.detach().contiguous().clone() for k, v in t.items()}
    meta['shapes'] = {k: [list(v.shape), str(v.dtype)] for k, v in t.items()}
    # tokenizer files
    tok = m.tokenizer
    tdir = out / 'tokenizer'
    tdir.mkdir(exist_ok=True)
    tok.save_pretrained(str(tdir))
    meta['tokenizer_class'] = type(tok).__name__
    meta['tokenizer_files'] = sorted(os.listdir(tdir))
    pack = out / 'turbo-x-f32.safetensors'
    save_file(t, str(pack), metadata={'meta': json.dumps(meta)})
    meta['pack_sha256'] = sha(pack)
    (out / 'pack-manifest.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps({'tensors': len(t), 'bytes': os.path.getsize(pack), 'sha256': meta['pack_sha256'],
                      'prefix_len': meta['t3']['prefix_len'], 'folded': folded}, indent=1))


if __name__ == '__main__':
    main()
