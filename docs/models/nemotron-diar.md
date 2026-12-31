# Nemotron 3 speaker diarization

Nemotron 3 Diarization says who spoke when, for up to eight speakers, in recordings or live audio. It does not write down the words. To put speakers on a transcript, see [Who said what](../cli.md#who-said-what).

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull nemotron-3-diarization
multimodal serve
```

### Who spoke when

Each turn of a speaker is one segment, with `start` and `end` in seconds. Turns can overlap. Speakers are numbered in the order they are first heard.

```sh
multimodal run nemotron-3-diarization meeting.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@meeting.wav \
  -F response_format=verbose_json
```

For an RTTM file, use `-o meeting.rttm` or `response_format=rttm`.

An upload can be up to four hours and 256 MiB (25 MiB when the server listens on a network address). Up to 16 recordings can go in one request: repeat `file` and use `response_format=json`.

### Turns as they are found

With `stream=true`, each turn arrives as a `transcript.text.segment` event when it ends.

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@meeting.wav \
  -F stream=true
```

### Live audio

To see who is speaking, run `multimodal listen nemotron-3-diarization` or press the microphone on the [local page](../ui.md).

In your own program, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded.

```json
{"type":"session.config","session":{"model":"nemotron-3-diarization"}}
```

A turn that has ended arrives as `transcript.text.segment`, and one that still goes on as `transcript.text.segment.partial`. A stream can be up to four hours long, and is stopped if it falls more than 30 minutes behind.

## Latency

`latency` sets how much audio each step waits for. A shorter wait needs more computing: `asr_la0` is too slow for live audio on a CPU.

```sh
multimodal run nemotron-3-diarization meeting.wav --set latency=low
```

| `latency` | Audio per step | Default for |
|---|---|---|
| `very_high` | 30.4 s | recordings |
| `low` | 1.04 s | live audio |
| `very_low` | 0.64 s | |
| `ultra_low` | 0.32 s | |
| `asr_la0` | 0.08 s | |
| `asr_la3`, `asr_la6`, `asr_la13` | 0.32, 0.56, 1.12 s | |

Over HTTP, send it in `control`, as in the example below. For live audio, add `"control":{"latency":"very_low"}` to `session`.

## Settings

```sh
multimodal run nemotron-3-diarization meeting.wav --set min_duration_off=0.3
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@meeting.wav \
  -F 'control={"min_duration_off":0.3}' \
  -F response_format=verbose_json
```

| Setting | What it does | Default |
|---|---|---|
| `onset`, `offset` | Probability above which a turn starts, and below which it ends | 0.5 |
| `pad_onset`, `pad_offset` | Seconds added before and after a turn | 0 |
| `min_duration_on` | Drops turns shorter than this many seconds | 0 |
| `min_duration_off` | Joins turns of a speaker that are closer than this many seconds | 0 |
| `filter_speech_first` | Drops short turns before it joins. `false` joins first | true |
| `frame_ms` | Averages probabilities over this many milliseconds, a multiple of 10 | 10 |
| `frame_probabilities` | Returns the probabilities too | false |
| `frame_embeddings` | Returns the model's 512 features for each 80 ms too, as base64 32-bit floats (about 120 MB for an hour), for recordings only. They do not identify a person: see [WeSpeaker](wespeaker.md) | false |
| `attention` | `flash`, or `exact` for more precise and slower | `flash`; `exact` for `bf16` on CUDA |
| `chunk_length`, `right_context` | In place of `latency`: frames of 80 ms in one step, and of look-ahead | from `latency` |
| `fifo_length`, `update_period` | Recent frames that are read again, and how many move on at a time | from `latency` |
| `cache_length` | Frames of memory for the speakers, at least 16 | from `latency` |

## Precisions and memory

| Precision | Download | CPU memory, low latency |
|---|---|---|
| `f32` (default) | 0.4 GB | 0.45 GB |
| `bf16`, `f16` | 0.2 GB | 0.27 GB |
| `q8_0` | 0.1 GB | 0.18 GB |

A turn can start or end slightly differently on a GPU than on a CPU, or when requests run at the same time. The model option `"batch": 1` gives the same result as a request run alone, but serves fewer requests.

On an iPhone, add `--device iphone`. On ROCm under WSL2, set `AMD_SERIALIZE_COPY=3` if `q8_0` with `exact` attention hangs.

The weights are under the [OpenMDW-1.1](https://huggingface.co/nvidia/Nemotron-3-Diarization) licence. See [Licences](../licences.md) and [Benchmarks](../benchmarks/nemotron-3-diarization.md).
