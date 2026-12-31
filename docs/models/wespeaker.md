# WeSpeaker ResNet34-LM speaker embedding and diarization

WeSpeaker turns a recording of one speaker into 256 numbers that are close for the same voice. It can also say [who speaks when](#diarization) in a recording of several people.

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

The answer is the embedding as a JSON array, or `segments[0].embedding` in verbose JSON. A recording needs at least 105 ms and can be up to 10 minutes long. `stream` and live sessions are refused.

```sh
multimodal run wespeaker-resnet34-lm speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav \
  -F response_format=verbose_json
```

To leave out silence, add `--set vad=true` or `-F vad=true`. A recording with no speech is then refused.

### Compare and recognise speakers

Send 2 to 16 recordings with `similarity`. Each one after the first gets a score from 0 to 1 against the first. To recognise a speaker, send the unknown recording first and pick the highest score.

On the [local page](../ui.md), tick **Similarity** in Settings and choose the recordings together.

```sh
multimodal run wespeaker-resnet34-lm --in audio=speech.wav --in audio=speech.wav --set similarity=true -o scores.json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@speech.wav -F file=@speech.wav \
  -F 'control={"similarity":true}'
```

Without `similarity`, you get one embedding for each recording.

### Diarization

Each turn of a speaker is one segment, with `start` and `end` in seconds. Use `-o meeting.rttm` or `response_format=rttm` for an RTTM file.

```sh
multimodal run wespeaker-resnet34-lm meeting.wav --set diarization=true
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=wespeaker-resnet34-lm -F file=@meeting.wav \
  -F 'control={"diarization":true}' -F response_format=verbose_json
```

A recording can be as long as the [upload limits](../server.md#post-v1audiotranscriptions) allow, and one without speech gets no segments. It names one speaker at a time, and its results differ a little from the publisher's program. For overlapping speech or live audio, use [Nemotron 3 Diarization](nemotron-diar.md).

| Setting | What it does | Default |
|---|---|---:|
| `diar_min_duration` | Shortest stretch of speech, in seconds, that gets a speaker | 0.255 |
| `diar_window_secs` | Seconds of speech behind each embedding | 1.5 |
| `diar_period_secs` | Seconds from one window to the next | 0.75 |
| `diar_subseg_cmn` | Take each window's mean out of its features | `true` |

Set them with `--set diar_window_secs=2`, or in `control` over HTTP. Diarization is verified on Linux and Windows, on a CPU and with CUDA.

## Precisions and memory

`f32` (the default) is a 27 MB download, `f16` and `bf16` are 13 MB. Choose one with a suffix, such as `wespeaker-resnet34-lm:bf16`. All of them take about 0.3 GB of memory. `bf16` with CUDA needs an Ampere (RTX 30) or newer GPU. A CPU uses one thread per physical core; `--threads` changes that. On an iPhone, add `--device iphone`.

The weights are [CC BY 4.0](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), by the WeSpeaker authors. [Licences](../licences.md) · [Build from source](../build.md)
