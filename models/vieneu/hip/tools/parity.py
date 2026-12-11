"""vieneu-hip parity harness: the C++/HIP engine (libvnh.so through its C test ABI) against the vendor PyTorch model
on the same device. Tool only; runs on the rented XTX host in the vendor venv.

  python parity.py --lib work/vn/build/libvnh.so --pack work/vn/pack/vieneu-hip.safetensors --out work/vn/ev/parity.json

Checks (all on identical prompt rows built by the vendor's own prompt code):
  prefill   last-token hidden after the final norm: ours vs vendor BatchedBackbone.prefill (cosine, max |diff|)
  frames    greedy rollout (temperature 0, no penalty): codes per frame, EOS flags, hidden per frame vs the vendor's
            acoustic_frame_gpu + StaticBackbone (first divergence frame; hidden cosine before it)
  codec     the vendor rollout's codes decoded by ours (streaming, K-frame calls) vs the vendor's offline batch_decode
            (SNR dB, max |diff|)
"""
import argparse, ctypes, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_pack import load_vendor  # noqa: E402


def lib_open(path):
    L = ctypes.CDLL(path)
    L.vnh_open.restype = ctypes.c_void_p
    L.vnh_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_char_p, ctypes.c_int]
    L.vnh_close.argtypes = [ctypes.c_void_p]
    L.vnh_test_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    L.vnh_test_frames.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                                  ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    L.vnh_test_codec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    L.vnh_test_frames_tf.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_void_p]
    L.vnh_synth.restype = ctypes.c_int
    L.vnh_synth.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                            ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    L.vnh_stats.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    return L


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def cos_sim(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def snr_db(ref, x):
    ref = np.asarray(ref, np.float64); x = np.asarray(x, np.float64)
    n = min(len(ref), len(x)); ref, x = ref[:n], x[:n]
    return float(10 * math.log10((ref ** 2).sum() / max(((ref - x) ** 2).sum(), 1e-30)))


def vendor_prompt(tts, text, voice_name):
    """The vendor's prompt rows + speaker for one text (same calls as infer_stream + the batch engine)."""
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
    ph = phonemize_text_with_emotions(text)
    eng = tts.engine
    spk_np, ref_codes = tts._resolve_ref(voice_name, None, True, True)
    spk = eng._resolve_speaker_emb(spk_np)
    rows = eng._build_prompt_2d(ph, None, ref_codes, eng._resolve_style_id())
    return ph, rows, spk


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=48)
    ap.add_argument('--rms-bb', type=int, default=0)
    ap.add_argument('--rms-ad', type=int, default=0)
    ap.add_argument('--text', default='Xin chào, hôm nay trời đẹp quá, chúng ta đi dạo công viên nhé.')
    a = ap.parse_args()
    tts, pin, root = load_vendor('work/vn/code', 'work/vn/assets', 'cuda')
    m = tts.engine.model
    voice = tts.resolve_voice_name(pin['voice'])
    ph, rows, spk = vendor_prompt(tts, a.text, voice)
    rows_np = rows.to(torch.int32).cpu().numpy().copy()
    T = rows_np.shape[0]
    L = lib_open(a.lib)
    err = ctypes.create_string_buffer(512)
    h = L.vnh_open(a.pack.encode(), 4, 1024, 0, a.rms_bb, a.rms_ad, err, 512)
    assert h, err.value.decode()
    import json as _j
    pack_voices = []
    from safetensors import safe_open
    with safe_open(a.pack, 'pt') as f:
        pack_voices = _j.loads(f.metadata().get('voices', '[]'))
    vidx = next((i for i, v in enumerate(pack_voices) if v['name'] == voice), -1)
    res = {'text': a.text, 'phonemes': ph, 'T': T, 'voice': voice, 'voice_index': vidx,
           'rms_bb': a.rms_bb, 'rms_ad': a.rms_ad}
    # ---- prefill
    dev = next(m.parameters()).device
    emb = m._build_inputs_embeds(rows.unsqueeze(0).to(dev), speaker_emb=spk)[0]
    from vieneu.v3_turbo_serve.batched_backbone import BatchedBackbone
    bbk = BatchedBackbone(m)
    last_h, cache, mask, cur_pos = bbk.prefill([emb])
    ours = np.zeros(768, np.float32)
    assert L.vnh_test_prefill(h, ptr(rows_np), T, vidx, ptr(ours)) == 0
    ref = last_h[0].float().cpu().numpy()
    res['prefill'] = {'cos': cos_sim(ref, ours), 'max_abs': float(np.abs(ref - ours).max()),
                      'ref_rms': float(np.sqrt((ref ** 2).mean()))}
    print('prefill', res['prefill'], flush=True)
    # ---- greedy frames: vendor
    from vieneu.v3_turbo_serve.fused import StaticBackbone, acoustic_frame_gpu
    sb = StaticBackbone(m, 1, 1024)
    sb.load(cache, mask, cur_pos)
    hcur = last_h.clone()
    v_codes, v_eos, v_h = [], [], []
    for f in range(a.frames):
        codes, is_eos = acoustic_frame_gpu(m, hcur, temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
                                           rep=None)
        v_codes.append(codes[0].cpu().numpy().astype(np.int32)); v_eos.append(int(is_eos[0]))
        slot = torch.full((1, 1, m.config.n_vq + 1), m.config.audio_pad_token_id, dtype=torch.long, device=dev)
        slot[:, :, 0] = m.config.speech_generation_start_token_id
        slot[:, 0, 1:] = codes
        se = m._build_inputs_embeds(slot, speaker_emb=spk)
        hcur = sb.step(se)
        v_h.append(hcur[0].float().cpu().numpy())
    # ours
    oc = np.zeros((a.frames, 16), np.int32); oe = np.zeros(a.frames, np.int32); oh = np.zeros((a.frames, 768), np.float32)
    assert L.vnh_test_prefill(h, ptr(rows_np), T, vidx, ptr(ours)) == 0
    assert L.vnh_test_frames(h, a.frames, 0.0, 0, 1.0, 1.0, 0, ptr(oc), ptr(oe), ptr(oh)) == 0
    vc = np.stack(v_codes)
    first_div = next((f for f in range(a.frames) if not np.array_equal(vc[f], oc[f])), None)
    upto = first_div if first_div is not None else a.frames
    res['frames'] = {'n': a.frames, 'first_divergence': first_div,
                     'codes_equal_frames': int(sum(np.array_equal(vc[f], oc[f]) for f in range(a.frames))),
                     'eos_vendor': [int(x) for x in v_eos], 'eos_ours': [int(x) for x in oe],
                     'hidden_cos_min_before_div': min([cos_sim(v_h[f], oh[f]) for f in range(upto)] or [1.0]),
                     'code0_ref': vc[0].tolist(), 'code0_ours': oc[0].tolist()}
    print('frames', {k: v for k, v in res['frames'].items() if k not in ('eos_vendor', 'eos_ours')}, flush=True)
    # ---- teacher forcing: the vendor samples a realistic trajectory (temperature 0.8, top-k 25, top-p 0.95, its own
    # RNG); both engines are then driven by exactly those codes and their raw codebook logits are compared.
    torch.manual_seed(1234)
    sb2 = StaticBackbone(m, 1, 1024)
    _, cache2, mask2, cur2 = bbk.prefill([emb])
    sb2.load(cache2, mask2, cur2)
    hcur = last_h.clone()
    tf_codes, tf_logits, tf_eos, tf_h = [], [], [], []
    from vieneu.v3_turbo_serve.fused import sample_gpu
    for f in range(a.frames):
        rec = []
        def sfn(logits, ch):
            rec.append(logits[0].float().cpu().numpy())
            return sample_gpu(logits, 0.8, 25, 0.95)
        codes, is_eos = acoustic_frame_gpu(m, hcur, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
                                           rep=None, sample_fn=sfn)
        tf_codes.append(codes[0].cpu().numpy().astype(np.int32)); tf_logits.append(np.stack(rec)); tf_eos.append(int(is_eos[0]))
        slot = torch.full((1, 1, m.config.n_vq + 1), m.config.audio_pad_token_id, dtype=torch.long, device=dev)
        slot[:, :, 0] = m.config.speech_generation_start_token_id
        slot[:, 0, 1:] = codes
        hcur = sb2.step(m._build_inputs_embeds(slot, speaker_emb=spk))
        tf_h.append(hcur[0].float().cpu().numpy())
    fc = np.ascontiguousarray(np.stack(tf_codes))
    ol = np.zeros((a.frames, 16, 1024), np.float32); oe2 = np.zeros(a.frames, np.int32); oh2 = np.zeros((a.frames, 768), np.float32)
    assert L.vnh_test_prefill(h, ptr(rows_np), T, vidx, ptr(ours)) == 0
    assert L.vnh_test_frames_tf(h, a.frames, ptr(fc), ptr(ol), ptr(oe2), ptr(oh2)) == 0
    vl = np.stack(tf_logits)                       # (n, 16, 1024)
    def softmax(x, t):
        z = x / t; z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)
    pv, po = softmax(vl.astype(np.float64), 0.8), softmax(ol.astype(np.float64), 0.8)
    kl = (pv * (np.log(pv + 1e-30) - np.log(po + 1e-30))).sum(-1)      # (n, 16)
    top1 = (vl.argmax(-1) == ol.argmax(-1))
    gap = np.sort(vl, -1)[..., -1] - np.sort(vl, -1)[..., -2]
    res['teacher_forced'] = {
        'n_frames': a.frames, 'kl_mean': float(kl.mean()), 'kl_p99': float(np.percentile(kl, 99)), 'kl_max': float(kl.max()),
        'top1_agree': float(top1.mean()), 'top1_disagree_with_vendor_gap_over_0p125': int(((~top1) & (gap > 0.125)).sum()),
        'logit_max_abs': float(np.abs(vl - ol).max()), 'logit_rms_diff': float(np.sqrt(((vl - ol) ** 2).mean())),
        'eos_agree': float((np.asarray(tf_eos) == oe2).mean()),
        'hidden_cos_min': float(min(cos_sim(tf_h[f], oh2[f]) for f in range(a.frames))),
        'hidden_cos_mean': float(np.mean([cos_sim(tf_h[f], oh2[f]) for f in range(a.frames)]))}
    print('teacher_forced', res['teacher_forced'], flush=True)
    # ---- codec on the vendor's codes
    tok = tts.engine.audio_tokenizer
    n = a.frames
    codes_t = torch.as_tensor(vc, device=dev).T.contiguous()  # (16, n)
    out = tok.batch_decode([codes_t], num_quantizers=16)
    ref_pcm = out.audio[0].float().mean(0).cpu().numpy()[: n * 3840]
    pcm = np.zeros(n * 3840, np.float32)
    assert L.vnh_test_codec(h, ptr(vc), n, ptr(pcm)) == 0
    res['codec'] = {'snr_db': snr_db(ref_pcm, pcm), 'max_abs': float(np.abs(ref_pcm - pcm[:len(ref_pcm)]).max()),
                    'ref_rms': float(np.sqrt((ref_pcm ** 2).mean())), 'n_ref': int(len(ref_pcm))}
    print('codec', res['codec'], flush=True)
    L.vnh_close(h)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
