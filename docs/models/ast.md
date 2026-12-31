# AST AudioSet sound classification

AST names the sounds in a recording, such as speech, music, a dog bark or rain, from the 527 AudioSet classes.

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

```sh
multimodal run ast-audioset speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=ast-audioset -F file=@speech.wav \
  -F response_format=text
```

### Scores for every class

Ask for `verbose_json` to get each label with its class index, score and raw logit. `top_k` sets how many labels come back, up to 527. `function_to_apply` is `softmax` (the default), `sigmoid` for independent per-class scores, or `none`. `attention` is `flash` or `exact` (see [Precisions and memory](#precisions-and-memory)).

```sh
multimodal run ast-audioset speech.wav --set top_k=10 --set function_to_apply=sigmoid -o sounds.verbose_json
```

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

`ast-audioset` is `f32` and downloads about 350 MB. Smaller weights are `f16` and `bf16` (about 175 MB) and `q8_0` (about 95 MB); their scores differ slightly from `f32`. Pick one with `model:precision`:

```sh
multimodal run ast-audioset:f16 speech.wav
```

On an Apple silicon Mac CPU, F16 uses Accelerate for large matrix products. Pass `--set apple_cpu_sgemm=false` to use the standard F16 path. In the API, set `"apple_cpu_sgemm":false` in `control` for one request, or in the model's `options` to set the server default.

It runs on Linux x86-64, on a CPU or with CUDA, on Linux ARM64 CPUs; on Windows, on a CPU (`f32`, `f16` and `bf16`) or with CUDA (all four precisions); and on Apple silicon Macs, on the CPU or with Metal; `q8_0` on an x86-64 Linux CPU is not offered (use another precision there, or CUDA or ROCm). All four precisions run on Android phones, on the CPU. On an iPhone it runs with Metal: add `--device iphone`. All four precisions also run on AMD GPUs with ROCm. On CUDA and ROCm, attention keeps its keys and values in 16-bit by default. For 32-bit attention, pass `--set attention=exact`, or `"attention":"exact"` in `control`, or set the load option `attention` in the model's server `options`; it is slower. CUDA matrix multiplies still use TF32, a reduced-precision 32-bit mode, unless the server runs with `NVIDIA_TF32_OVERRIDE=0`. Metal multiplies matrices in 16-bit.

The weights are [BSD-3-Clause](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). [Licences](../licences.md)

[Build from source](../build.md)
