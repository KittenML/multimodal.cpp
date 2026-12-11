"""Dump reference (PyTorch) goldens for the Multimodal.cpp Turbo CPU parity tests (reference env, rented host only).

For each (text, seed) it runs the reference pipeline stage by stage (exactly the calls of
ChatterboxTurboTTS.generate -> S3Token2Wav.inference -> HiFTGenerator.inference -> Perth) and writes raw
little-endian arrays to OUT/<case>/:
  norm.txt, text_tokens.i32, speech_tokens.i32 (reference sampler), flow_tokens.i32 (+3 silence),
  z.f32 [80][T2] (the CFM noise the reference actually used), mu.f32 [80][T2], mel.f32 [80][Tm],
  f0.f32 [Tm], src.f32 [L], wav_raw.f32 [L'], wav_fade.f32, wm.f32 (Perth output, 24 kHz),
  src0.f32 (SineGen source with phase=0 and noise=0, for a deterministic source check), e2e.f32
  (ChatterboxTurboTTS.generate with the same seed: must equal wm.f32).
Also writes OUT/tokens.jsonl: HF token ids for every fixture text (tokenizer parity).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def save(p, a, dt):
    np.ascontiguousarray(np.asarray(a), dtype=dt).tofile(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixtures", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, str(a.board))
    import torch
    torch.set_num_threads(a.threads)
    from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm
    from chatterbox.models.s3gen.const import S3GEN_SIL
    m = ChatterboxTurboTTS.from_local(a.assets, device="cpu")
    a.out.mkdir(parents=True, exist_ok=True)

    # tokenizer parity corpus
    texts = []
    for f in a.fixtures:
        for ln in Path(f).read_text().splitlines():
            if ln.strip():
                texts.append(json.loads(ln)["text"])
    extra = ["hello [laugh] there", "[chuckle]Well, that's: odd…", "  multiple   spaces\tand\nnewlines ",
             "naïve café — “quoted” ‘single’ – dash", "", "ünïcödé lower start", "Numbers 1234 and 3.14!",
             "[clear throat] Ahem. [sigh]", "it's we're they've I'm you'll he'd", "emoji 😀 test", "tab\tend\t",
             "a  [laugh]  b", "x[cough]y", "Hello world:"]
    with open(a.out / "tokens.jsonl", "w") as fo:
        for s in texts + extra:
            n = punc_norm(s)
            ids = m.tokenizer(n, return_tensors="pt", padding=True, truncation=True).input_ids[0].tolist()
            fo.write(json.dumps({"text": s, "norm": n, "ids": ids}, ensure_ascii=False) + "\n")

    s3 = m.s3gen
    fl = s3.flow
    est = fl.decoder.estimator
    h = s3.mel2wav
    cases = [("c0", "The quick brown fox jumps over the lazy dog near the riverbank.", 1234),
             ("c1", "Hello there [laugh], this is a longer sentence to check the full Multimodal.cpp pipeline end to end.", 77)]
    for name, text, seed in cases:
        d = a.out / name
        d.mkdir(exist_ok=True)
        cap = {}
        orig_fwd = est.forward

        def fwd(x, mask, mu, t, spks=None, cond=None, r=None, _o=orig_fwd):
            if "z" not in cap:
                cap["z"] = x.detach().clone(); cap["mu"] = mu.detach().clone()
            return _o(x, mask, mu, t, spks=spks, cond=cond, r=r)

        est.forward = fwd
        with torch.inference_mode():
            torch.manual_seed(seed)
            norm = punc_norm(text)
            ids = m.tokenizer(norm, return_tensors="pt", padding=True, truncation=True).input_ids
            sp = m.t3.inference_turbo(t3_cond=m.conds.t3, text_tokens=ids, temperature=0.8, top_k=1000, top_p=0.95,
                                      repetition_penalty=1.2)
            sp = sp[sp < 6561]
            toks = torch.cat([sp, torch.tensor([S3GEN_SIL] * 3).long()])
            mel = s3.flow_inference(toks, ref_dict=m.conds.gen, n_cfm_timesteps=2, finalize=True)
            mel = mel.float()
            f0 = h.f0_predictor(mel)
            s = h.f0_upsamp(f0[:, None]).transpose(1, 2)
            src, _, _ = h.m_source(s)
            src = src.transpose(1, 2)
            wav = h.decode(x=mel, s=src)
            wav_fade = wav.clone()
            wav_fade[:, :len(s3.trim_fade)] *= s3.trim_fade
            wm = m.watermarker.apply_watermark(wav_fade.squeeze(0).numpy(), sample_rate=m.sr)
            # deterministic source: SineGen with phase 0 and no noise
            sg = h.m_source.l_sin_gen
            fm = torch.zeros((1, sg.harmonic_num + 1, s.size(1)))
            ff = s.transpose(1, 2)
            for i in range(sg.harmonic_num + 1):
                fm[:, i:i + 1, :] = ff * (i + 1) / sg.sampling_rate
            theta = 2 * np.pi * (torch.cumsum(fm, dim=-1) % 1)
            uv = (ff > sg.voiced_threshold).float()
            sine = sg.sine_amp * torch.sin(theta) * uv
            src0 = h.m_source.l_tanh(h.m_source.l_linear(sine.transpose(1, 2)))
        est.forward = orig_fwd
        with torch.inference_mode():
            torch.manual_seed(seed)
            e2e = m.generate(text)
        (d / "norm.txt").write_text(norm)
        save(d / "text_tokens.i32", ids[0].numpy(), np.int32)
        save(d / "speech_tokens.i32", sp.numpy(), np.int32)
        save(d / "flow_tokens.i32", toks.numpy(), np.int32)
        save(d / "z.f32", cap["z"][0].numpy(), np.float32)
        save(d / "mu.f32", cap["mu"][0].numpy(), np.float32)
        save(d / "mel.f32", mel[0].numpy(), np.float32)
        save(d / "f0.f32", f0[0].numpy(), np.float32)
        save(d / "src.f32", src[0, 0].numpy(), np.float32)
        save(d / "src0.f32", src0[0, :, 0].numpy(), np.float32)
        save(d / "wav_raw.f32", wav[0].numpy(), np.float32)
        save(d / "wav_fade.f32", wav_fade[0].numpy(), np.float32)
        save(d / "wm.f32", np.asarray(wm, np.float32), np.float32)
        save(d / "e2e.f32", e2e[0].numpy(), np.float32)
        info = {"text": text, "seed": seed, "n_text": int(ids.shape[1]), "n_speech": int(sp.numel()),
                "T2": int(cap["z"].shape[-1]), "Tm": int(mel.shape[-1]), "L": int(src.shape[-1]),
                "wav": int(wav.shape[-1]), "wm": int(len(wm)),
                "e2e_equals_staged": bool(np.array_equal(e2e[0].numpy(), np.asarray(wm, np.float32)))}
        (d / "info.json").write_text(json.dumps(info, indent=1))
        print(json.dumps({name: info}))


if __name__ == "__main__":
    main()
