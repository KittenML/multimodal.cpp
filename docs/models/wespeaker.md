# WeSpeaker ResNet34-LM

WeSpeaker turns a recording of one speaker into a speaker embedding: 256 numbers that are close for the same voice and far apart for different voices.

Feature support is partial: the publisher's optional voice activity detection (`--vad`) and speaker diarization are not provided. Trim long silences before you send a recording.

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

A recording needs at least 105 milliseconds of audio. Mixed-down mono is used for multi-channel files.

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

## Precisions and memory

`wespeaker-resnet34-lm` is `f32` and downloads about 27 MB. It runs on Linux x86-64, on a CPU or with CUDA. On a CPU it uses one thread per physical core; set the load option `threads` in the model's server `options`, or `--threads` with the CLI, to change that.

The weights are [CC BY 4.0](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), by the WeSpeaker authors. [Licences](../licences.md)

[Build from source](../build.md)
