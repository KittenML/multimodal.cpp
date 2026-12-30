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

AST reads the first 10.24 seconds and returns the five most likely sounds with their scores.

```sh
multimodal run ast-audioset speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=ast-audioset -F file=@speech.wav \
  -F response_format=text
```

### Batch classification

Give up to 16 recordings at once. You get one result for each, in the order given.

```sh
multimodal run ast-audioset --in audio=speech.wav --in audio=speech.wav
```

### Settings

Ask for `verbose_json` to get the class index, score and raw logit of each label.

```sh
multimodal run ast-audioset speech.wav --set top_k=10 --set function_to_apply=sigmoid -o sounds.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=ast-audioset -F file=@speech.wav \
  -F response_format=verbose_json \
  -F 'control={"top_k":527,"function_to_apply":"sigmoid"}'
```

| Setting | Values | Default |
| --- | --- | --- |
| `top_k` | How many labels to return, 1 to 527 | 5 |
| `function_to_apply` | `softmax`, `sigmoid` for independent scores, or `none` | `softmax` |
| `attention` | `flash`, or `exact` for 32-bit attention on a GPU, which is slower | `flash` |
| `apple_cpu_sgemm` | `false` computes `f16` on a Mac's CPU without Accelerate | `true` |

## Precisions and memory

| Precision | Download | Memory on a CPU |
| --- | --- | --- |
| `f32` (default) | 350 MB | 0.5 GB |
| `f16`, `bf16` | 175 MB | 0.3 GB |
| `q8_0` | 95 MB | not on x86-64 CPUs |

Choose one with a suffix, such as `ast-audioset:f16`. Scores differ slightly from `f32`. On an iPhone, add `--device iphone`.

The weights are [BSD-3-Clause](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). [Licences](../licences.md) · [Build from source](../build.md)
