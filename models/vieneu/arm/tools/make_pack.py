#!/usr/bin/env python3
"""Builds the vieneu-v3-turbo arm64 pack directory (lane vieneu-phone tool; build host, vendor venv; never on device).

  OUT/vieneu.vcpk            LM pack (models/vieneu/cpu/convert_pack.py output; hard-linked)
  OUT/tokenizer.json         vendor onnx_update tokenizer (phoneme BPE)
  OUT/sea_g2p.bin            SEA-G2P 0.9.1 dictionary (text frontend)
  OUT/config.json            vendor onnx_update config
  OUT/voices/index.json      [{"id","name","language"}], one entry per vendor v3 Turbo preset
  OUT/voices/<id>.anchor.f32 vendor OnnxV3LiteEngine._speaker_anchor(speaker_emb)  [768] fp32
  OUT/voices/<id>.codes.i32  vendor strip_encoder_pad_frame(codes)                  [n][16] int32
  OUT/codec_spec.txt         streaming decode state spec (codec_browser_onnx_meta.json, flattened)
  OUT/codec/...              moss_audio_tokenizer_decode_step_dyn.onnx (+ shared .data)
  OUT/lanes.json             the lanes.json entries this backend needs (android-arm64 / cpu-arm64 -> vcn-arm64)
  OUT/pack.json              sha256 of every file
Run: path/to/python -I make_pack.py --assets assets/vieneu \
       --source path/to/code --vcpk path/to/vieneu.vcpk --out path/to/pack
"""
import argparse, hashlib, json, os, re, sys, unicodedata
from pathlib import Path

import numpy as np


def slug(name):
    s = unicodedata.normalize('NFKD', name).replace('đ', 'd').replace('Đ', 'D')
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(Path(src).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--vcpk', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    src = Path(a.source)
    sys.path.insert(0, str(src / 'src'))
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.core_utils import strip_encoder_pad_frame

    root = Path(a.assets)
    vd, cd = root / 'model' / 'onnx_update', root / 'codec'
    out = Path(a.out)
    (out / 'voices').mkdir(parents=True, exist_ok=True)
    lite = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    c = json.loads((vd / 'config.json').read_text(encoding='utf-8'))
    lite.use_speaker_embedding = bool(c.get('use_speaker_embedding', False))
    z = np.load(vd / 'vieneu_v3_heads.npz')
    lite.xvec_w = z['xvec_w'].astype(np.float32); lite.xvec_b = z['xvec_b'].astype(np.float32)
    lite.xvec_ln_w = z['xvec_ln_w'].astype(np.float32); lite.xvec_ln_b = z['xvec_ln_b'].astype(np.float32)
    lite.xvec_ln_eps = float(z['xvec_ln_eps'])
    voices = json.loads((src / 'src/vieneu/assets/voices_v3_turbo.json').read_text(encoding='utf-8'))
    index = []
    for name, v in voices['presets'].items():
        vid = slug(name)
        anchor = np.ascontiguousarray(lite._speaker_anchor(np.asarray(v['speaker_emb'], np.float32)), np.float32)
        codes = np.ascontiguousarray(strip_encoder_pad_frame(np.asarray(v['codes'], np.int64)).astype(np.int32))
        assert anchor.shape == (768,) and codes.ndim == 2 and codes.shape[1] == 16, (name, anchor.shape, codes.shape)
        anchor.tofile(out / 'voices' / f'{vid}.anchor.f32')
        codes.tofile(out / 'voices' / f'{vid}.codes.i32')
        index.append(dict(id=vid, name=name, language='vi'))
    # default voice first: the board's preset
    index.sort(key=lambda e: (e['name'] != 'Hải Đăng', e['id']))
    (out / 'voices' / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1))
    link(a.vcpk, out / 'vieneu.vcpk')
    link(vd / 'tokenizer.json', out / 'tokenizer.json')
    import sea_g2p  # the vendor's pinned SEA-G2P 0.9.1 wheel: its dictionary is the text frontend's sea_g2p.bin
    link(Path(sea_g2p.__file__).parent / 'sea_g2p.bin', out / 'sea_g2p.bin')
    link(vd / 'config.json', out / 'config.json')
    for f in ('moss_audio_tokenizer_decode_step_dyn.onnx', 'moss_audio_tokenizer_decode_shared.data'):
        link(cd / f, out / 'codec' / f)
    m = json.loads((cd / 'codec_browser_onnx_meta.json').read_text(encoding='utf-8'))['streaming_decode']
    lines = []
    for t in m['transformer_offsets']:
        lines.append(f"{t['input_name']} {t['output_name']} i32 0 " + ' '.join(map(str, t['shape'])))
    for x in m['attention_caches']:
        lines.append(f"{x['offset_input_name']} {x['offset_output_name']} i32 0 " + ' '.join(map(str, x['offset_shape'])))
        lines.append(f"{x['cached_keys_input_name']} {x['cached_keys_output_name']} f32 0 " + ' '.join(map(str, x['cache_shape'])))
        lines.append(f"{x['cached_values_input_name']} {x['cached_values_output_name']} f32 0 " + ' '.join(map(str, x['cache_shape'])))
        lines.append(f"{x['cached_positions_input_name']} {x['cached_positions_output_name']} i32 -1 " + ' '.join(map(str, x['positions_shape'])))
    (out / 'codec_spec.txt').write_text('\n'.join(lines) + '\n')
    lanes = {"schema": "multimodal.lanes.v1", "entries": [
        {"model": "vieneu-v3-turbo", "lane": ln, "mode": "default", "backend": "vcn-arm64", "tier": "X",
         "precision": "bf16w-fp32+dq8-acoustic+fp32-codec", "evidence": "vieneu-phone-m2", "status": "active"}
        for ln in ("android-arm64", "cpu-arm64")]}
    (out / 'lanes.json').write_text(json.dumps(lanes, indent=1))
    files = {}
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name != 'pack.json':
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for b in iter(lambda: f.read(1 << 20), b''):
                    h.update(b)
            files[str(p.relative_to(out))] = h.hexdigest()
    (out / 'pack.json').write_text(json.dumps(dict(model='vieneu-v3-turbo', revision='61b85e3d937fbbacb387714180e8182823512523',
                                                   vendor_code='22dd2ef2a89bba24a77da6dbc84c75f7f4fda05b', files=files), indent=1))
    print(json.dumps(dict(voices=len(index), default=index[0], files=len(files))))


if __name__ == '__main__':
    main()
