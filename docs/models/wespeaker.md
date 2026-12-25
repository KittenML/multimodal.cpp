# WeSpeaker ResNet34-LM

WeSpeaker turns a recording of one speaker into a speaker embedding: 256 numbers that are close for the same voice and far apart for different voices. It can also [say who speaks when](#diarization) in a recording of several people. The server refuses `stream` and live sessions for this model.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull wespeaker-resnet34-lm
multimodal serve
```

### Embedding

The transcript is the embedding as a JSON array. Request `verbose_json` to get it as `segments[0].embedding`.

```sh
multimodal run wespeaker-resnet34-lm speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav \
  -F response_format=verbose_json
```

For an embedding, a recording needs at least 105 milliseconds of audio and takes at most 10 minutes. Mixed-down mono is used for multi-channel files.

### Leave out silence

With `vad`, Silero VAD finds the speech, and the speech alone, joined together, gives the embedding. This is the publisher's `--vad`, as it runs with torchaudio 2.8 and older: a 16-bit WAV or FLAC file reaches the detector as 16-bit values, which counts more of a quiet voice as speech. A recording with no speech is refused.

```sh
multimodal run wespeaker-resnet34-lm speech.wav --set vad=true
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav -F vad=true
```

`multimodal serve` works on up to eight requests at once, on a CPU or a GPU; more wait in line.

### Compare and recognise speakers

Send 2 to 16 recordings with `similarity`. Every recording after the first gets a score against the first one, `(cosine + 1) / 2`, as the publisher computes it. To recognise a speaker among enrolled voices, send the unknown recording first and pick the highest score.

```sh
multimodal run wespeaker-resnet34-lm --in audio=speech.wav --in audio=speech.wav --set similarity=true -o scores.json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav -F file=@speech.wav \
  -F 'control={"similarity":true}'
```

Without `similarity`, several files return one embedding each, in the order given.

### Diarization

With `diarization`, the answer is who speaks when: one segment for each speaker turn, numbered in the order the speakers are first heard. `multimodal run` prints subtitles with the speaker as the caption.

```sh
multimodal run wespeaker-resnet34-lm meeting.wav --set diarization=true
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@meeting.wav \
  -F 'control={"diarization":true}' -F response_format=verbose_json
```

It follows the steps of the publisher's `wespeaker --task diarization`: Silero VAD finds the speech, an embedding is computed for every 1.5 seconds of it, 0.75 seconds apart, and the embeddings are clustered with UMAP, HDBSCAN and a merge of close clusters. The clustering uses its own random numbers, so a few windows can be labelled differently from the publisher's program. Only one speaker is named at a time.

[Nemotron 3 Diarization](nemotron-diar.md) is the other model for this. It hears overlapping speech and works on live audio.

## Precisions and memory

| Precision | Download | On a CPU | With CUDA | With ROCm |
|---|---|---|---|---|
| `f32` (default) | 27 MB | FP32 | FP32 | FP32 weights, FP16 convolution products, FP32 feature maps |
| `f16` | 13 MB | FP16 weights, FP32 arithmetic | FP16 weights and products, FP32 feature maps | the same |
| `bf16` | 13 MB | BF16 weights; BF16 products in most convolutions with AVX-512 BF16 (AMD Zen 4, Intel Cooper Lake or newer), else FP32 arithmetic | BF16 weights and products, FP32 feature maps; needs an Ampere or newer GPU | BF16 weights held as FP16, FP16 products, FP32 feature maps |

Choose one with `multimodal pull wespeaker-resnet34-lm:bf16`. It runs on Linux x86-64. On a CPU it uses one thread per physical core; set the load option `threads` in the model's server `options`, or `--threads` with the CLI, to change that.

The weights are [CC BY 4.0](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), by the WeSpeaker authors. [Licences](../licences.md)

[Build from source](../build.md)
