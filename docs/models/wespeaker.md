# WeSpeaker ResNet34-LM speaker embedding and diarization

WeSpeaker turns a recording of one speaker into a speaker embedding.

- The embedding is 256 numbers that are close for the same voice and far apart for different voices.
- It can also [say who speaks when](#diarization) in a recording of several people.
- The server refuses `stream` and live sessions for this model.

## Models

| Model | Precisions | Download |
| --- | --- | --- |
| `wespeaker-resnet34-lm` | `f32` (default), `f16`, `bf16` | 27 MB (`f32`), 13 MB (`f16`, `bf16`) |

The weights are [CC BY 4.0](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), by the WeSpeaker authors. [Licences](../licences.md)

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, CUDA or ROCm |
| Linux ARM64 | CPU |
| Android phones | CPU |
| Apple silicon Macs | CPU or Metal (which holds `bf16` weights in FP16) |
| Windows | CPU or CUDA |
| iPhone | Metal: add `--device iphone` |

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

`multimodal serve` works on up to eight requests at once, on a CPU or a GPU. More wait in line.

### Embedding

The transcript is the embedding as a JSON array. Request `verbose_json` to get it as `segments[0].embedding`. On the [local page](../ui.md), **Save** has the whole reply as JSON.

CLI:

```sh
multimodal run wespeaker-resnet34-lm speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav \
  -F response_format=verbose_json
```

- A recording needs at least 105 milliseconds of audio and takes at most 10 minutes.
- Multi-channel files are mixed down to mono.

### Leave out silence

With `vad`, Silero VAD finds the speech, and the speech alone, joined together, gives the embedding.

- This is the publisher's `--vad`, as it runs with torchaudio 2.8 and older.
- A 16-bit WAV or FLAC file reaches the detector as 16-bit values, which counts more of a quiet voice as speech.
- A recording with no speech is refused.

CLI:

```sh
multimodal run wespeaker-resnet34-lm speech.wav --set vad=true
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav -F vad=true
```

### Compare and recognise speakers

Send 2 to 16 recordings with `similarity`. Every recording after the first gets a score against the first one, `(cosine + 1) / 2`, as the publisher computes it.

- To recognise a speaker among enrolled voices, send the unknown recording first and pick the highest score.
- On the [local page](../ui.md), tick **Similarity** in Settings and choose the recordings together.
- Without `similarity`, several files return one embedding each, in the order given.

CLI:

```sh
multimodal run wespeaker-resnet34-lm --in audio=speech.wav --in audio=speech.wav --set similarity=true -o scores.json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav -F file=@speech.wav \
  -F 'control={"similarity":true}'
```

### Diarization

With `diarization`, the answer is who speaks when.

- There is one segment for each speaker turn. Speakers are numbered in the order they are first heard.
- Only one speaker is named at a time.
- `multimodal run` prints subtitles with the speaker as the caption.
- Diarization is verified on Linux and Windows on the CPU and with CUDA.

CLI:

```sh
multimodal run wespeaker-resnet34-lm meeting.wav --set diarization=true
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@meeting.wav \
  -F 'control={"diarization":true}' -F response_format=verbose_json
```

Output:

- With `verbose_json` and `json`, each entry of `segments` has `start` and `end` in seconds and a `speaker`. `text` holds the names only.
- For the RTTM file that diarization tools read, the publisher's output, use `-o meeting.rttm` or `response_format=rttm`.
- A recording without speech gets no segments.
- The [upload limits](../server.md#post-v1audiotranscriptions) of the route apply, not the 10 minutes of an embedding.

It follows the steps of the publisher's `wespeaker --task diarization`:

1. Silero VAD finds the speech.
2. An embedding is computed for every 1.5 seconds of it, 0.75 seconds apart.
3. The embeddings are clustered with UMAP, HDBSCAN and a merge of close clusters.

The publisher's settings keep their names and defaults:

| Setting | Default | |
|---|---:|---|
| `diar_min_duration` | 0.255 | Shortest stretch of speech, in seconds, that gets a speaker |
| `diar_window_secs` | 1.5 | Seconds of speech behind each embedding |
| `diar_period_secs` | 0.75 | Seconds from one window to the next |
| `diar_subseg_cmn` | `true` | Take each window's mean out of its features |

```sh
multimodal run wespeaker-resnet34-lm meeting.wav --set diarization=true --set diar_window_secs=2
```

Its batch size changes only the speed, and its frame shift has to match the features' 10 ms, so neither is a setting.

The results are close to the publisher's program but not the same:

- The clustering uses its own random numbers.
- Several channels are mixed to mono and resampled to 16 kHz.
- From 4,096 windows the publisher's UMAP looks up neighbours approximately, while this one stays exact.

[Nemotron 3 Diarization](nemotron-diar.md) is the other model for this. It hears overlapping speech and works on live audio.

## Precisions and memory

| Precision | Download | On a CPU | With CUDA | With ROCm |
|---|---|---|---|---|
| `f32` (default) | 27 MB | FP32 | FP32 | FP32 weights, FP16 convolution products, FP32 feature maps |
| `f16` | 13 MB | FP16 weights, FP32 arithmetic | FP16 weights and products, FP32 feature maps | the same |
| `bf16` | 13 MB | BF16 weights; BF16 products in most convolutions with AVX-512 BF16 (AMD Zen 4, Intel Cooper Lake or newer), else FP32 arithmetic | BF16 weights and products, FP32 feature maps; needs an Ampere or newer GPU | BF16 weights held as FP16, FP16 products, FP32 feature maps |

Choose one with `multimodal pull wespeaker-resnet34-lm:bf16`.

On a CPU it uses one thread per physical core. To change that, set the load option `threads` in the model's server `options`, or `--threads` with the CLI.

[Build from source](../build.md)
