# AST AudioSet sound classification

AST names the sounds in a recording, such as speech, music, a dog bark or rain, from the 527 AudioSet classes.

## Models

| Model | Precision | Download |
| --- | --- | --- |
| `ast-audioset` | `f32` (default) | About 350 MB |
| `ast-audioset` | `f16`, `bf16` | About 175 MB |
| `ast-audioset` | `q8_0` | About 95 MB |

Smaller weights give scores that differ slightly from `f32`. The weights are [BSD-3-Clause](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). [Licences](../licences.md)

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull ast-audioset
multimodal serve
```

### Sound classification

Give AST a recording. It reads the first 10.24 seconds and returns the five most likely sounds with their scores.

CLI:

```sh
multimodal run ast-audioset speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=ast-audioset -F file=@speech.wav \
  -F response_format=text
```

### Scores for every class

Ask for `verbose_json` to get each label with its class index, score and raw logit.

| Setting | Values |
| --- | --- |
| `top_k` | How many labels come back, up to 527 |
| `function_to_apply` | `softmax` (default), `sigmoid` for independent per-class scores, or `none` |
| `attention` | `flash` or `exact` (see [Precisions and memory](#precisions-and-memory)) |

CLI:

```sh
multimodal run ast-audioset speech.wav --set top_k=10 --set function_to_apply=sigmoid -o sounds.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=ast-audioset -F file=@speech.wav \
  -F response_format=verbose_json \
  -F 'control={"top_k":527,"function_to_apply":"sigmoid"}'
```

### Batch classification

Give AST up to 16 recordings at once. It returns one result per recording, in the order given.

```sh
multimodal run ast-audioset --in audio=speech.wav --in audio=speech.wav
```

## Precisions and memory

Pick a precision with `model:precision`:

```sh
multimodal run ast-audioset:f16 speech.wav
```

| Platform | Runs on | Precisions |
| --- | --- | --- |
| Linux x86-64 | CPU or CUDA | All four with CUDA. No `q8_0` on the CPU: use another precision there, or CUDA or ROCm |
| Linux ARM64 | CPU | |
| Windows CPU | CPU | `f32`, `f16`, `bf16` |
| Windows with CUDA | CUDA | All four |
| Apple silicon Macs | CPU or Metal | |
| Android phones | CPU | All four |
| iPhone | Metal: add `--device iphone` | |
| AMD GPUs | ROCm | All four |

## AST notes

Attention and matrix maths:

- On CUDA and ROCm, attention keeps its keys and values in 16-bit by default.
- For 32-bit attention, which is slower, pass `--set attention=exact`, or `"attention":"exact"` in `control`, or set the load option `attention` in the model's server `options`.
- CUDA matrix multiplies still use TF32, a reduced-precision 32-bit mode, unless the server runs with `NVIDIA_TF32_OVERRIDE=0`.
- Metal multiplies matrices in 16-bit.

On an Apple silicon Mac CPU, F16 uses Accelerate for large matrix products. Pass `--set apple_cpu_sgemm=false` to use the standard F16 path. In the API, set `"apple_cpu_sgemm":false` in `control` for one request, or in the model's `options` to set the server default.

[Build from source](../build.md)
