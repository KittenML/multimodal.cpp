# ACE-Step 1.5 music generation

ACE-Step 1.5 turns a description and lyrics into a song, as a 48 kHz stereo WAV. A language model writes the song's plan
(tempo, key, length and audio codes), and a diffusion transformer turns the plan into audio.

It is [ACE-Music/Ace-Step1.5](https://huggingface.co/ACE-Music/Ace-Step1.5) (MIT), turbo variant.

## Models

| Model | Precisions |
| --- | --- |
| `ace-step` | `bf16`, `f16`, `f32`, `q8_0` |

| Feature | Verified or checked on |
| --- | --- |
| Text to music | NVIDIA GPUs with 24 GB, an AMD Radeon RX 7900 XT and an x86-64 or ARM64 CPU on Linux; an Apple M6 Mac with 16 GB, on its GPU and CPU; an x86-64 CPU on Windows with 32 GB; an NVIDIA L4 on Windows; iPhone 17 Pro (`q8_0`); Pixel 10 Pro XL with 16 GB (`q8_0`, `bf16` and `f16`) |

The release packages include it for x86-64 Linux (CPU, NVIDIA or AMD), ARM64 Linux (CPU), x86-64 Windows (CPU or NVIDIA), Apple silicon Macs, Android and iPhone. The publisher's editing modes (cover, repaint,
extend, track extraction), reference audio and LoRA are not supported yet.

## Run it

```sh
multimodal pull ace-step
multimodal serve
```

Open the address that it prints and choose **Music**, or use the command line:

```sh
multimodal run ace-step 'An upbeat pop song with bright synths' --lyrics '[verse]
Walking down the street tonight
[chorus]
We are alive' --duration 30 --seed 42 -o song.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/music \
  -H 'Content-Type: application/json' \
  -d '{"model":"ace-step","prompt":"A calm piano ballad","lyrics":"[verse]\nRain on the window","duration":30}' \
  | jq -er .audio_b64 | base64 -d > song.wav
```

The reply holds the WAV in `audio_b64`. `effective` lists the settings that were used, with the tempo, key, time
signature, caption and audio codes the language model wrote.

For an [iPhone connected by USB](../hardware/iphone.md), use `ace-step:q8_0` and add `--device iphone` to the run command.

## Settings

`--lyrics`, `--duration`, `--steps` and `--seed` are flags of `multimodal run`; the others take `--set key=value`.
Over HTTP they are fields of the request. Names and defaults follow the publisher's.

| Setting | Default | Meaning |
|---|---|---|
| `lyrics` | empty | words to sing, with tags such as `[verse]` and `[chorus]`; `[Instrumental]` for none |
| `vocal_language` | `unknown` | language code of the lyrics |
| `duration` | chosen by the model | 10 to 600 seconds |
| `bpm`, `keyscale`, `timesignature` | chosen by the model | fix the tempo, key or time signature |
| `steps` | 8 | denoising steps |
| `shift` | 3.0 | shift of the noise schedule |
| `seed` | 42 | same seed, same music; -1 draws one |
| `thinking` | true | the language model writes audio codes for the song; off is faster and follows the text less closely |
| `use_cot_metas`, `use_cot_caption`, `use_cot_language` | true | the language model writes the plan, a longer caption, the language |
| `use_constrained_decoding` | true | force the plan into its fields |
| `lm_temperature`, `lm_cfg_scale`, `lm_top_k`, `lm_top_p`, `lm_repetition_penalty`, `lm_negative_prompt` | 0.85, 2.0, 0, 0.9, 1.0, `NO USER INPUT` | sampling of the language model |
| `audio_codes` | unset | codes of an earlier reply, to render them again |
| `sampler_mode` | `euler` | `euler` or `heun` |
| `infer_method` | `ode` | `ode` or `sde` |
| `timesteps` | unset | a custom noise schedule |
| `dcw_enabled`, `dcw_mode`, `dcw_scaler`, `dcw_high_scaler` | true, `double`, 0.05, 0.02 | the publisher's wavelet correction |
| `velocity_norm_threshold`, `velocity_ema_factor` | 0, 0 | the publisher's velocity controls |
| `latent_shift`, `latent_rescale` | 0, 1 | applied to the latent before decoding |
| `enable_normalization`, `normalization_db` | true, -1 | peak level of the output |
| `fade_in_duration`, `fade_out_duration` | 0, 0 | seconds |

The same seed does not give the same music as the publisher's PyTorch code: the two draw different noise.

## Precision

`bf16` is the publisher's precision and the default. `f16` keeps the language model, text encoder and audio decoder in
`bf16`: the language model's values are too large for FP16. `q8_0` changes the plan the language model writes, so its
music differs from `bf16`'s with the same seed.

On a Mac GPU the default is `q8_0`. A 16 GB Mac runs all four on its GPU, and `bf16`, `f16` and `q8_0` on its CPU;
`f32` needs more memory on the CPU.

On Android and iPhone the default is `q8_0`. On the 16 GB Pixel 10 Pro XL, `bf16` and `f16` also ran and used swap.
