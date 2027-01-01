# pyannote Community-1 speaker diarization

pyannote Community-1 says who spoke when in a recording.

- It finds the number of speakers itself. You can also set it, or bound it. They are numbered in the order they are first heard.
- It needs the whole recording: it has no live mode. For speakers during a talk, use [Nemotron 3 Diarization](nemotron-diar.md).
- It does not write down the words. To put speakers on a transcript, see [Who said what](../cli.md#who-said-what).

## Models

| Model | Precisions | Size |
| --- | --- | --- |
| `pyannote-community-1` | `f32` (default), `f16`, `bf16` | 33 MB (`f32`), 20 MB (`f16`, `bf16`) |

`f16` and `bf16` round the weights of the speaker embedding network. The segmentation network stays `f32`.

The weights are [CC BY 4.0](https://huggingface.co/pyannote/speaker-diarization-community-1), by pyannote. The PLDA model in them was trained by BUT Speech@FIT. [Licences](../licences.md)

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, CUDA or ROCm |
| Linux arm64 | CPU |
| Windows x64 | CPU or CUDA |
| macOS (Apple silicon) | CPU or Metal |
| Android | CPU |
| iPhone | Metal |

The segmentation network and the clustering always run on the CPU. On a GPU, the speaker embedding network runs there.

## Run it

Save a recording of a conversation as `meeting.wav`.

CLI:

```sh
multimodal pull pyannote-community-1
multimodal run pyannote-community-1 meeting.wav
```

This prints subtitles: one cue for each speaker turn, with its times and `speaker_0`, `speaker_1` and so on in the order they are first heard. Add `-o meeting.srt` to save them.

HTTP, with [`multimodal serve`](../server.md) running in another terminal:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=pyannote-community-1 -F file=@meeting.wav \
  -F response_format=verbose_json
```

Each speaker turn comes back as one segment with `start`, `end` and `speaker`, and turns can overlap. For the RTTM file that diarization tools read, use `-o meeting.rttm` or `response_format=rttm`.

One request takes up to 4 hours of audio. Speakers are numbered within one recording, so the parts of a longer one do not share numbers.

### With a transcript

A speech recognition model that times its words can put the speakers on them, for example:

```sh
multimodal run cohere-transcribe-2.0-nano meeting.wav --set diarizer=pyannote-community-1 -o meeting.srt
```

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `num_speakers` | found | The number of speakers |
| `min_speakers`, `max_speakers` | open | Bounds on the number found |
| `exclusive` | off | One speaker at a time, for matching turns to words. On by itself when the model is a `diarizer`. |
| `speaker_embeddings` | off | Adds `embedding`, 256 numbers, to each speaker's first turn |

On the command line, give one with `--set num_speakers=2`. Over HTTP, send them as JSON:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=pyannote-community-1 -F file=@meeting.wav \
  -F 'control={"num_speakers":2}' -F response_format=verbose_json
```

Embeddings of two recordings can be compared by the cosine of the angle between them.
