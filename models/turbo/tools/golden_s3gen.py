"""Reference S3Gen goldens for the C++ renderer (parity tool; offline, never the serving path).

For a few texts: reference T3 speech tokens (seeded), then the pinned reference S3Gen with
  - the CFM noise z injected (one N(0,1) tensor over prompt + generated frames),
  - SineGen phases and noise set to zero (so HiFT is deterministic),
and dumps tokens / z / mu (encoder_proj output) / mel / f0 / wav as float32 .bin files + meta.json.
Run in the reference env with NVIDIA_TF32_OVERRIDE=0:
  python golden_s3gen.py --assets assets/turbo --out path/to/s3 [--device cuda]
Then: turbo-cli render-parity --pack <pack> --golden path/to/s3 [--batch]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Turbo renders the whole utterance, prompt included, in thirty-two bit floating point.",
    "Hello there! How are you doing today? I hope everything is going well.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm
    from chatterbox.models.s3gen import hifigan
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = ChatterboxTurboTTS.from_local(a.assets, device=a.device)
    s3 = m.s3gen
    gen = m.conds.gen
    dev = a.device

    def sine_forward(self, f0):  # SineGen.forward with zero phases and zero noise
        F_mat = torch.zeros((f0.size(0), self.harmonic_num + 1, f0.size(-1))).to(f0.device)
        for i in range(self.harmonic_num + 1):
            F_mat[:, i: i + 1, :] = f0 * (i + 1) / self.sampling_rate
        theta_mat = 2 * np.pi * (torch.cumsum(F_mat, dim=-1) % 1)
        sine_waves = self.sine_amp * torch.sin(theta_mat)
        uv = self._f02uv(f0)
        sine_waves = sine_waves * uv
        return sine_waves, uv, torch.zeros_like(sine_waves)
    hifigan.SineGen.forward = sine_forward

    caps = {}
    s3.flow.encoder_proj.register_forward_hook(lambda mod, i, o: caps.__setitem__('mu', o.detach()))
    s3.mel2wav.f0_predictor.register_forward_hook(lambda mod, i, o: caps.__setitem__('f0', o.detach()))
    meta = {'cases': []}
    for ci, text in enumerate(TEXTS):
        torch.manual_seed(1234 + ci)
        tt = m.tokenizer(punc_norm(text), return_tensors='pt').input_ids.to(dev)
        with torch.inference_mode():
            sp = m.t3.inference_turbo(t3_cond=m.conds.t3, text_tokens=tt, temperature=0.8, top_k=1000, top_p=0.95,
                                      repetition_penalty=1.2)
        sp = sp[sp < 6561].to(dev)
        full = torch.cat([sp, torch.tensor([4299, 4299, 4299], device=dev)])
        pt = torch.atleast_2d(gen['prompt_token']).to(dev)
        T = pt.shape[1] + full.numel()
        g = torch.Generator(device='cpu').manual_seed(99 + ci)
        z = torch.randn(1, 80, 2 * T, generator=g).to(dev)
        real_randn_like = torch.randn_like
        torch.randn_like = lambda x, **k: z.clone().to(dtype=x.dtype)
        try:
            with torch.inference_mode():
                ref = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in gen.items()}
                mel, _ = s3.flow.inference(token=full[None], token_len=torch.tensor([full.numel()], device=dev),
                                           finalize=True, n_timesteps=2, noised_mels=None, meanflow=True, **ref)
        finally:
            torch.randn_like = real_randn_like
        with torch.inference_mode():
            wav, _ = s3.mel2wav.inference(speech_feat=mel, cache_source=torch.zeros(1, 1, 0, device=dev))
            wav[:, :len(s3.trim_fade)] *= s3.trim_fade
        name = f'case{ci}'
        np.asarray(sp.cpu().numpy(), dtype=np.int32).tofile(out / f'{name}.tokens.bin')
        z[0].float().cpu().numpy().tofile(out / f'{name}.z.bin')
        caps['mu'][0].float().cpu().numpy().tofile(out / f'{name}.mu.bin')       # [T2, 80]
        mel[0].float().cpu().numpy().tofile(out / f'{name}.mel.bin')            # [80, Tm]
        caps['f0'][0].float().cpu().numpy().tofile(out / f'{name}.f0.bin')      # [Tm]
        wav[0].float().cpu().numpy().tofile(out / f'{name}.wav.bin')
        meta['cases'].append({'name': name, 'text': text, 'n_tokens': int(sp.numel()), 'T': int(T),
                              'mel_frames': int(mel.shape[-1]), 'samples': int(wav.shape[-1])})
        print(meta['cases'][-1], flush=True)
    # reference run-to-run floor: case0 rendered twice
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
