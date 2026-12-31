# Nemotron 3 speaker diarization

Nemotron 3 Diarization says who spoke when, in recordings or in live audio as it arrives. It tells up to eight speakers apart and numbers them in the order they are first heard. It does not write down the words; to put speakers on a transcript, see [Who said what](../cli.md#who-said-what).

## Run it

Save a recording of a conversation as `meeting.wav`.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull nemotron-3-diarization
multimodal serve
```

### Who spoke when

Each speaker turn comes back as one segment, and turns can overlap. `multimodal run` prints subtitles with the speaker as the caption.

```sh
multimodal run nemotron-3-diarization meeting.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@meeting.wav \
  -F response_format=verbose_json
```

Up to 16 recordings can go in one request, each as a `file` field, with `response_format` `json`, the default. Each entry of `transcripts` has the recording's `file` name and its own `segments`.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@monday.wav -F file=@tuesday.wav
```

In `verbose_json`, each entry of `segments` has `start` and `end` in seconds and a `speaker`; `text` repeats the speaker. For the RTTM file that diarization tools read, with the recording's name in every line, use `-o meeting.rttm` or `response_format=rttm`. An upload can be up to four hours long and [256 MiB](../server.md#post-v1audiotranscriptions) large, or 25 MiB when the server listens on a network address. Audio that is still being recorded goes over the [WebSocket route](#live-audio).

### Turns as they are found

With `stream=true`, each turn arrives as a `transcript.text.segment` event when it ends, then `transcript.text.done`.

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

A turn that has ended arrives as `transcript.text.segment`. While someone is talking, `transcript.text.segment.partial` gives their turn so far. A stream that falls more than 30 minutes behind is stopped, and a stream takes up to four hours of audio.

## Latency

The model reads audio in chunks. `latency` sets how much audio each step waits for:

| `latency` | Audio per step | Default for |
|---|---|---|
| `very_high` | 30.4 s | uploads |
| `low` | 1.04 s | live audio |
| `very_low` | 0.64 s | |
| `ultra_low` | 0.32 s | |
| `asr_la0` | 0.08 s | |
| `asr_la3`, `asr_la6`, `asr_la13` | 0.32, 0.56, 1.12 s | |

The first four are the publisher's recommended settings. `asr_la0` is the shortest wait the model supports; the publisher recommends 0.32 s or more. The `asr_la` settings, named as in audio.cpp, read one chunk of Nemotron ASR at a time with no look-ahead. A shorter wait means more steps, and so more computing for each second of audio: with `asr_la0`, 100 s of audio took 7 s on an RTX 4090 and 180 s on a 16-core server CPU, which is too slow there for a live stream.

The five streaming settings can also be set one by one, counted in frames of 80 ms. They override what `latency` chose.

| Setting | What it is |
|---|---|
| `chunk_length` | Frames scored in one step |
| `right_context` | Frames of look-ahead after the chunk |
| `fifo_length` | Recent frames read again with each chunk |
| `update_period` | Frames moved from the FIFO to the speaker cache at a time |
| `cache_length` | Frames the speaker cache holds, at least 16 |

```sh
multimodal run nemotron-3-diarization meeting.wav --set latency=low --set chunk_length=1 --set right_context=0
```

On a live stream, set it in the first message: `"control":{"latency":"very_low"}`. On an upload, pass it in `control`.

## Settings

By default a speaker is talking wherever their probability, measured every 10 ms, is above 0.5. These settings change how turns are made from the probabilities:

| Setting | What it does | Default |
|---|---|---|
| `onset`, `offset` | Probability that starts a turn, and below which it ends | 0.5 |
| `pad_onset`, `pad_offset` | Seconds added before and after a turn | 0 |
| `min_duration_on` | Turns shorter than this many seconds are dropped | 0 |
| `min_duration_off` | A speaker's turns closer together than this are joined | 0 |
| `frame_ms` | Probabilities are averaged over this many milliseconds, a multiple of 10 | 10 |
| `frame_probabilities` | Also returns the probabilities, eight per frame, in `frame_probabilities` | false |
| `filter_speech_first` | Drop short turns, then join across short gaps. `false` joins first, as NeMo can | true |
| `frame_embeddings` | Also returns the model's 512 values for each 80 ms frame, in `frame_embeddings` | false |

```sh
multimodal run nemotron-3-diarization meeting.wav --set min_duration_off=0.3
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization -F file=@meeting.wav \
  -F 'control={"min_duration_off":0.3,"frame_ms":80,"frame_probabilities":true}' \
  -F response_format=verbose_json
```

`frame_embeddings` is what the model makes of each 80 ms of audio before its transformer: internal features, not voice identities, so they do not say whether two recordings have the same speaker ([WeSpeaker](wespeaker.md) does that). audio.cpp calls them speaker embeddings. `data` holds them as base64 of little-endian 32-bit floats, `frames` rows of `dim` (512) values, one row for each `frame_ms` (80). They need a whole recording, not a live one, and an hour of audio makes about 120 MB.

```sh
multimodal run nemotron-3-diarization meeting.wav --set frame_embeddings=true -o meeting.verbose_json
```

```python
import base64, json, numpy
found = json.load(open("meeting.verbose_json"))["frame_embeddings"]
vectors = numpy.frombuffer(base64.b64decode(found["data"]), "<f4").reshape(found["frames"], found["dim"])
```

`attention` chooses how precise the model's attention is: `flash` keeps its keys and values in 16 bits on a GPU, `exact` in 32. The default is `exact` for `bf16` on CUDA and `flash` elsewhere. Pass `--set attention=exact`, or `"attention":"exact"` in `control`; the model option `attention` in the server's `options` changes the default.

## Precisions and memory

`nemotron-3-diarization` is `f32` and downloads about 0.4 GB. It runs on Linux x86-64, on a CPU, with CUDA or with ROCm, on Linux ARM64 CPUs, on the CPU of Android phones, and on Apple silicon Macs, on the CPU or with Metal, and on Windows on a CPU or with CUDA. On an iPhone it runs with Metal: add `--device iphone`.

| Precision | Download | CPU memory, low latency |
|---|---|---|
| `f32` (default) | 0.4 GB | 0.45 GB |
| `bf16`, `f16` | 0.2 GB | 0.27 GB |
| `q8_0` | 0.1 GB | 0.18 GB |

The smaller precisions store only the matrix weights that way. On Linux x86-64, `f32` matrix weights are repacked for faster CPU matrix maths. This also applies to `bf16` on CPUs with AVX-512 BF16 and to `f16`, `bf16` and `q8_0` on x86-64 CPUs with AVX2, FMA and F16C without AVX-512. Repacking gives back the file's own pages, so the weights are held once. On a GPU, `flash` attention keeps keys and values in 16 bits, and CUDA also uses the card's TF32 mode for matrix maths, so a turn can start or end slightly differently than on a CPU. On ROCm under WSL2, `q8_0` with `exact` attention can hang on a new server's first request, and setting `AMD_SERIALIZE_COPY=3` avoids that. On a GPU, `multimodal serve` takes up to 512 requests at once, and requests running at the same time share each pass, up to four at once; on Windows a request with `exact` attention, which is the `bf16` default with CUDA, takes a pass of its own. A request that shares a pass can differ slightly from the same request run alone: on whole meetings, in up to 3% of 10 ms frames with `f32`, `bf16` and `f16` and up to 7% with `q8_0`, while the diarization error rate moves by less than 0.2 points. The model option `"batch": 1` gives identical results and handles fewer requests in a given time. On a CPU on Linux x86-64, or on a Mac with SME2 (M4 and later), `multimodal serve` takes up to 8 requests at once, and up to four short uploads of about the same length (20 s or less) share a pass, with the same results as alone; live streams take their passes one at a time. Other CPUs, M1 to M3 Macs among them, take one request at a time. The weights are [OpenMDW-1.1](https://huggingface.co/nvidia/Nemotron-3-Diarization). [Licences](../licences.md)

## Benchmarks

The [benchmarks](../benchmarks/nemotron-3-diarization.md) run against `multimodal serve` with its default settings, with the model name giving the precision:

```sh
multimodal pull nemotron-3-diarization:bf16
multimodal serve                       # on a CPU: taskset -c 0-7 multimodal serve --device cpu
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3-diarization:bf16 -F file=@meeting.wav -F response_format=verbose_json
```

- Time is the 95th percentile with one request at a time, on 60 s of a meeting (100 s on a CPU). Low latency adds `-F stream=true -F 'control={"latency":"low"}'`.
- The CPU server has 8 cores; `0-7` stands for eight physical cores of the machine.
- Real-time users is the most that two five-minute runs both keep up with. An upload user sends a 10 s clip every 10 s, and 99% are answered within 10 s with the same turns as alone. A live user sends meeting audio over the WebSocket route as it happens, and 99% of turns arrive within 2 s.

[Build from source](../build.md)
