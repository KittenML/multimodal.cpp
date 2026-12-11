#!/usr/bin/env python3
"""Vendor voice presets (voices_v3_turbo.json) -> voices.vcpk + voices.tsv for the plugin.

Per preset: the speaker anchor [768] computed by the vendor's own numpy code (OnnxV3LiteEngine._speaker_anchor:
xvec Linear + LayerNorm, fp32) and the reference codes after strip_encoder_pad_frame (int32 [T,16]).
voices.tsv: index, name, aliases ('|'-joined), default flag. Runs in the vendor venv."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcpk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    src = Path(a.source); sys.path.insert(0, str(src / 'src')); sys.path.insert(0, str(src))
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.core_utils import strip_encoder_pad_frame
    vd = Path(a.assets) / 'model' / 'onnx_update'
    lite = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    c = json.loads((vd / 'config.json').read_text(encoding='utf-8'))
    lite.use_speaker_embedding = bool(c.get('use_speaker_embedding', False))
    z = np.load(vd / 'vieneu_v3_heads.npz')
    lite.xvec_w = z['xvec_w'].astype(np.float32); lite.xvec_b = z['xvec_b'].astype(np.float32)
    lite.xvec_ln_w = z['xvec_ln_w'].astype(np.float32); lite.xvec_ln_b = z['xvec_ln_b'].astype(np.float32)
    lite.xvec_ln_eps = float(z['xvec_ln_eps'])
    voices = json.loads((src / 'src/vieneu/assets/voices_v3_turbo.json').read_text(encoding='utf-8'))
    T, rows = {}, []
    default = voices.get('default_voice')
    for i, (name, v) in enumerate(voices.get('presets', {}).items()):
        spk = np.asarray(v['speaker_emb'], np.float32)
        anchor = lite._speaker_anchor(spk)
        T[f'v.{i}.anchor'] = np.zeros(int(c['hidden_size']), np.float32) if anchor is None else anchor.astype(np.float32)
        codes = strip_encoder_pad_frame(np.asarray(v['codes'], np.int64)) if v.get('codes') is not None else None
        T[f'v.{i}.codes'] = (np.zeros((0, int(c['n_vq'])), np.int32) if codes is None else codes.astype(np.int32))
        T[f'v.{i}.has_anchor'] = np.array([0 if anchor is None else 1], np.int32)
        aliases = [x for x in (v.get('aliases') or []) if x]
        assert '\t' not in name and all('|' not in x and '\t' not in x for x in aliases)
        rows.append(f"{i}\t{name}\t{'|'.join(aliases)}\t{1 if name == default else 0}")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sha = vcpk.write(str(out / 'voices.vcpk'), T)
    (out / 'voices.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    keys = ['n_vq', 'hidden_size', 'audio_pad_token_id', 'text_prompt_start_token_id', 'text_prompt_end_token_id',
            'speech_generation_start_token_id', 'audio_ref_slot_token_id', 'default_style_token_id']
    cfg = {k: c.get(k) for k in keys}
    cfg['default_style_token_id'] = int(c.get('default_style_token_id', 16))
    (out / 'model.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps({'voices': len(rows), 'default': default, 'sha256': sha, 'config': cfg}, ensure_ascii=False))


if __name__ == '__main__':
    main()
