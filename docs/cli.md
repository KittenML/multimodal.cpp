# Command line

```text
multimodal pull <model[:precision]>
multimodal ui
multimodal run [--no-ui]
multimodal run <model[:precision]> ["prompt" | input-file ... | -] [--in role=file ...] [--set key=value ...] [-o file|-] [flags]
multimodal listen <model[:precision]> [--mic NAME] [--set key=value ...] [flags]
multimodal listen --list-mics
multimodal serve [--host 127.0.0.1] [--port 8000] [--keep-alive 5m] [--max-memory 24GB] [--models a,b] [--no-ui] [--allow-origin ORIGIN] [--set key=value ...]
multimodal list [--all]
multimodal show <model>
multimodal rm <model[:precision]>
multimodal ps [--host 127.0.0.1] [--port 8000]
multimodal stop <model[:precision]> [--host 127.0.0.1] [--port 8000]
multimodal mcp
multimodal --version
```

## The Playground

`multimodal ui`, or `multimodal run` with no model, opens the [Playground](ui.md) at http://127.0.0.1:8000. Press Ctrl+C to stop it. `multimodal run --no-ui` serves only the API.

- If port 8000 is in use, the Playground takes the next free port and prints its address. A browser keeps the history for each address, so close the other server to get back to it.
- After a successful model run in a desktop terminal, the Playground also opens, unless another program has port 8000. Opened this way, it stops after five minutes without a connection or download.
- Pipes, redirected output, SSH, `--json`, `--quiet` and `--stream` leave the browser closed.

To run just the model:

```sh
multimodal run kokoro "Hello" -o hello.wav --no-ui
```

## Precision

Leave off `:precision` to use the selected device's default for the model.

| Case | What happens |
| --- | --- |
| The default is not downloaded, and a smaller precision that runs on the device is | `run` uses the largest of those you have and says so |
| The default does not fit the GPU's free memory | Some models take a smaller precision with checked quality, unless you pass `--offload`. `pull` and `run` say which and why. |
| You name a precision, or the default is already downloaded | It is never changed |
| `pull` without a precision | Gets the default, whatever else is downloaded |
| `rm` without a precision | Removes the published default |

## Inputs

- An existing file after the model name fills its main input role, such as an audio file for transcription or a text file for speech.
- Use `--in` for named inputs.
- The CLI checks roles, parameter names and values before it loads the model.
- For speech, image and video models, `-` or `/dev/stdin` reads the text from standard input.
- Speech models also read piped input when no text is given.

```sh
echo "Hello" | multimodal run kokoro -o hello.wav
```

A single word that ends in an accepted file type, such as `notes.txt`, names a file. A missing one is an error. Text without spaces, as in Chinese or Japanese, counts as one word: pipe it if it ends this way.

### Speak text as it arrives

With `--play`, piped text is spoken as it arrives, one or more whole sentences at a time, so you can listen to a program while it is still writing:

```sh
your-program | multimodal run kokoro --play
```

- The `.wav` file is written at the end and holds all of it.
- With `--json`, `run` waits for the whole text first.
- On Linux this needs `pw-play`, `paplay` or `aplay`. It is tested on Linux, not yet on macOS or Windows.

## Flags

See [`serve` options](server.md#server-options) for the server.

| Flag | Use |
| --- | --- |
| `--device cpu\|cuda:N\|rocm:N\|metal` | Choose a device. GPU indices start at zero. See [Device selection](#device-selection). |
| `--offload auto\|none\|SIZE` | Choose how much GPU memory a model may use, where supported. See [Offload](#offload). |
| `--text-encoder NAME` | Load another of the model's text encoders, for models that list some in `multimodal show`, such as `q8_0` in place of `bf16`. For `run`, `pull` and `serve`. |
| `--in role=file` | Pass a file for a named input. Repeat for additional inputs. |
| `--set key=value` | Set a model parameter by its catalog name or its HTTP field name. Repeat for additional parameters. For `serve`, only settings that a model is loaded with, such as `lanes`; a request's own value wins. |
| `--task NAME` | Choose a task supported by the model, such as `translate`. |
| `--seed N`, `--steps N`, `--size WxH` | Set the random seed, generation steps or output dimensions. See [Image and video settings](#image-and-video-settings). |
| `-n N` | For images, make 1 to 10 at once, each with the next seed. `-o kite.png` writes `kite.png`, `kite-2.png`, `kite-3.png` and so on. |
| `--lyrics TEXT`, `--duration SECONDS` | Set the words and length of a song ([ACE-Step](models/ace-step.md)). |
| `--voice NAME`, `--language CODE`, `--instructions TEXT`, `--speed N` | Set speech or transcription options supported by the model. |
| `--threads N` | Set the number of CPU threads. |
| `-y`, `--yes` | For `run` and `pull`: download without asking. |
| `--stream` | Receive output as it is generated, where supported. |
| `--play` | Play the speech when it is ready. The `.wav` file stays. |
| `--mic NAME`, `--list-mics` | For `listen`: choose a microphone, or list them. |
| `-o FILE\|-`, `--output FILE\|-` | Choose a file and format by extension, or use `-` for standard output. |
| `-v`, `--verbose` | Show startup, request and log details on standard error. |
| `-q`, `--quiet` | Show only the result, warnings, errors and a seed picked by `--seed -1`. |
| `--json` | Print machine-readable JSON on standard output. Use a file for binary output. |
| `-h`, `--help` | Show command help. |
| `--version` | Print the release version, or the project version for source builds. |

Raw `.pcm` output is mono signed 16-bit little-endian (`s16le`) at the model's native sample rate, shown by `multimodal show`.

### Device selection

The CLI selects a device if you omit `--device`:

- the GPU, or
- the CPU for a model or precision that this GPU cannot run, if main memory is large enough.

GPUs that `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` hides do not count. With none left, the CLI selects the CPU.

### Offload

| Value | Meaning |
| --- | --- |
| A size such as `8GB` | Sets a limit. What does not fit waits in system memory, which is slower. |
| `auto` | Offloads only when the free GPU memory is too small |
| `none` | Never offloads |
| No flag | Each model uses its own default |

### Image and video settings

- For images and videos, `--seed -1` picks a seed and prints it, also with `--quiet`.
- For images, `--size auto` leaves the size to the model.
- A PNG keeps its model, prompt, seed and settings inside. `--set embed_settings=false` leaves them out.

## What you see

| Output | Where it goes |
| --- | --- |
| Stage timings | Standard error |
| Progress displays | The terminal, if there is one |
| Output path or transcript | Standard output |

A request stops after four hours, or for a recording after its own length if that is longer. To set another limit, give `MULTIMODAL_REQUEST_TIMEOUT` in seconds to `run` or `serve`.

```sh
multimodal run kokoro "Hello" -o hello.wav
```

```text
cached   kokoro:f32                                             0.00 s
loaded   kokoro:f32 on CPU                                      2.06 s
speaking 5 chars (RTF 0.14)                                     0.20 s
wrote    hello.wav   1.4 s, 24 kHz mono
hello.wav
```

With `-v`, you also see the worker command, configuration and log paths, HTTP status and lines prefixed with `[runner]`. Here is the HTTP excerpt.

```sh
multimodal run kokoro "Hello" -o hello.wav -v
```

```text
http     POST /v1/audio/speech
http     200 OK
```

Use `-q` to print just the result and any warnings or errors.

```sh
multimodal run kokoro "Hello" -o hello.wav -q
```

```text
hello.wav
```

With `--json`, `run` prints one object with the model, precision, device, backend, timings in seconds, output path and warnings.

```sh
multimodal run kokoro "Hello" -o hello.wav --json
```

```json
{"backend":"cpu","cache_hit":true,"device":"cpu","model":"kokoro","output_path":"hello.wav","precision":"f32","timings":{"first_output":0.184560558,"load":2.108292245,"pull":4.1743e-05,"total":2.420575768},"warnings":[]}
```

## Several images

`-n` makes several images of one prompt with one start of the model, to choose from. The seeds follow each other from `--seed`, or from the model's default seed, and are printed beside the files. To make one of them again, pass its seed without `-n`.

```sh
multimodal run flux "A red kite over a grassy field" -n 4 -o kite.png
```

## Silence and noise in a recording

A speech recognition model can write words where nobody speaks, such as "Thank you." for the hum of a fan.

- `--set vad=true` gives it only the parts with speech.
- With it, `--set vad_threshold=0.6` changes the speech threshold (0 to 1; default 0.5).

```sh
multimodal run whisper-turbo meeting.m4a --set vad=true
```

## Who said what

`--set diarizer=nemotron-3-diarization` says who spoke each part of a transcript. It works with speech recognition models that time their words: `multimodal show` lists `diarizer` among their settings.

```sh
multimodal run parakeet meeting.wav --set diarizer=nemotron-3-diarization -o meeting.txt
multimodal run whisper-turbo meeting.wav --set diarizer=nemotron-3-diarization -o meeting.srt
```

```text
speaker_0: Shall we start?
speaker_1: Yes, go ahead.
```

`-o meeting.rttm` writes who spoke when, without the words, as diarization tools read it.

- The words are still the speech model's.
- The [diarization model](models/nemotron-diar.md) tells up to eight speakers apart.
- It runs on Linux x86-64 and ARM64, Android, Apple silicon Macs and Windows.
- `--set diarizer=pyannote-community-1` does the same with [pyannote Community-1](models/pyannote.md).
- Times of words are not exact, so a word next to a change of speaker can get the other speaker.

## Your microphone

`multimodal listen` writes down what you say as you speak. Press Ctrl-C to stop: the last words are still written, and a second Ctrl-C stops at once.

It works on Linux, macOS and Windows. On Android the microphone is not supported yet.

Use a model for which `multimodal show` lists `live_microphone` as one of these:

| `live_microphone` | You get |
| --- | --- |
| `now` | Words as you speak |
| `partial` | Words after each pause |

```sh
multimodal listen whisper-turbo
multimodal listen whisper-turbo --language de > notes.txt
```

- Each pause ends a line.
- In a terminal, models that write as you speak also show the words while you say them.
- With a redirect, the file gets the finished lines.
- `multimodal listen nemotron-3-diarization` writes who speaks when, as subtitles, each turn when it ends.

### Say who speaks

With an NVIDIA or AMD graphics card, each finished sentence can say who speaks, for up to eight speakers:

```sh
multimodal listen whisper-turbo --set diarizer=nemotron-3-diarization
```

It works with models for which `multimodal show` lists `live_speakers`.

### Choose a microphone

The default microphone is used. `multimodal listen --list-mics` lists the microphones, and `--mic` takes a name from that list.

| System | Notes |
| --- | --- |
| Linux | Uses PulseAudio or PipeWire, and ALSA where neither runs (`--mic alsa:NAME`) |
| macOS | `--mic` also takes the number in front of the name. If macOS asks, allow your terminal to use the microphone. |
| Windows | `--mic` also takes the number in front of the name. If Windows does not open it, turn on microphone access, also for desktop apps, in Settings under Privacy & security, Microphone. |

### Listen options

- `--set`, `--language` and `--device` work as with `run`.
- `--set vad=false` does not split at pauses and writes the text in long parts.
- `--json` prints every event of the [live transcription](server.md#websocket-speech-and-live-transcription) as a line of JSON, with the start and end of each turn.

## Video files

Give a video in place of a recording, and its sound is written down (`mp4`, `mov`, `webm` or `mkv`, up to 256 MB; needs ffmpeg).

```sh
multimodal run whisper-turbo talk.mp4 -o talk.srt
```

## Several recordings

Give a transcription model several files, and it writes them down one after the other without loading again. With `-o` and only an ending, each text gets the name of its recording and is saved next to it, or in the folder before the ending.

```sh
multimodal run whisper-turbo talks/*.mp3 -o .srt
multimodal run whisper-turbo talks/*.mp3 -o subtitles/.srt
```

In PowerShell, write `(dir talks\*.mp3).FullName` in place of `talks/*.mp3`.

- Without `-o`, the texts go to standard output, each under a line with the name of its file.
- With `--json`, each recording is one line with its name in `input`.
- A recording that fails does not stop the others. The last line on standard error names it, and the exit code is that of the first failure.

### Lists of recordings

The recordings can also come from a list, in the two forms that the publishers' tools read.

| List | Contents |
| --- | --- |
| `.scp`, as Kaldi and WeSpeaker write it | A name and a file on each line |
| `.json` or `.jsonl`, a NeMo manifest | One JSON object on each line with `audio_filepath`, and optionally `uniq_id` for the name and `offset` and `duration` in seconds for a part of the file (a part needs ffmpeg) |

- Each result takes its recording's name (`name` in `--json`), with `_` for a character that a file name cannot have.
- A part's times are those of the whole file, as NeMo's diarizer gives them.
- A relative path is looked for from the current folder, then beside the list.
- A missing file stops the run before it starts.
- A Kaldi command in place of a file is not run.

```sh
multimodal run nemotron-3-diarization meetings.jsonl -o results/.srt
```

## Errors and exit codes

Errors come with a hint on standard error. If a model worker started, the CLI includes its log path and up to 20 lines from the end of the log.

| Exit | Meaning | What to try |
| --- | --- | --- |
| 0 | Success | |
| 1 | Invalid command, input, parameter or output path | Check `multimodal --help` or the options in `multimodal show kokoro` for Kokoro. |
| 2 | Unknown model, unsupported device or unavailable precision | Check `multimodal list --all` and choose a device and precision available in your package. |
| 3 | Download or checksum failure | Retry the pull. If access is gated, accept the licence at the URL in the hint and set `HF_TOKEN`. |
| 4 | Model failed to start or load | Check the log. If memory is low, try a smaller precision or `--offload 8GB` where supported. |
| 5 | Inference or output failed | Check the request and log. After "out of memory", free memory or choose a smaller precision, size or length. A `qwen-image-2.1` edit needs memory for each picture: use fewer, or add `--set output_resolution=768`. |
| 130 | Interrupted | Run the command again to retry. |

An unknown model gets a suggestion when there is a close match.

```sh
multimodal run qwen3-tts "Hello" --device cpu
```

```text
error: no model named 'qwen3-tts'
hint: did you mean qwen3-tts-custom or qwen3-tts-base? See: multimodal list --all
```

An unsupported precision gets the options for that device.

```sh
multimodal run ltx-2.5:f32 "A red kite sways over a grassy field" --device cuda:0
```

```text
error: ltx-2.5:f32 is not available on CUDA
hint: available here: q8_0 (default), bf16, q4_k
```

An out-of-range parameter gets the accepted range.

```sh
multimodal run ltx-2.5 "A red kite sways over a grassy field" --device cuda:0 --set frames=9999
```

```text
error: --set frames=9999 is out of range (1-625) for ltx-2.5
hint: valid --set keys: audio, audio_start_time, flow_shift, fps, frames, guidance, height, negative, retake_audio, retake_end_time, retake_keep_source, retake_start_time, retake_video, seed, size, steps, strength, width
```

## Memory warnings

| Where | `run` warns when |
| --- | --- |
| CUDA or ROCm | The model's memory estimate exceeds free GPU memory (`run` then continues) |
| CPU or Mac | The estimate exceeds the computer's memory |

`pull` warns too, against the computer's or the GPU's whole memory. The CPU, Mac and `pull` warnings are left out for a model that by default streams its weights, or reads them from the file, on that hardware, unless a measured CPU figure says what it needs.

```sh
multimodal run ltx-2.5:q8_0 "A red kite sways over a grassy field" --device cuda:0
```

```text
warning: ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB free (try ltx-2.5:q4_k or --offload 8GB)
```

## Manage models

```sh
multimodal list --all
multimodal show kokoro
multimodal pull kokoro:f32
multimodal list
```

| Command | What it does |
| --- | --- |
| `list` | Shows cached models |
| `list --all` | Shows the full catalog |
| `show` | Lists precisions, supported devices, input roles, output formats and parameters |
| `pull` | Downloads ahead of time; `--set key=value` adds the files that the setting needs, `--extras` all of them |
| `rm` | Removes a cached precision |

### Downloads

- `run` downloads any missing model files.
- Some models keep files that only some settings need out of their download; `multimodal show` lists them. `run` gets one for the first request that has the setting. Before going offline, or for `serve`, which downloads nothing by itself: `multimodal pull <model> --set key=value`, or `--extras` for all of them.
- On a terminal, `run` and `pull` say the download size first.
- A command typed at a shell also asks before a download of 20 GB or more; `--yes` skips the question.
- Scripts, background jobs, containers and Windows are never asked: the download goes ahead.
- `run` of a downloaded model does not wait for other downloads.
- Downloads are resumable and checked with SHA-256.
- If a model needs local preparation, `pull` prints the preparation command.
- Set `HF_ENDPOINT` to use a Hugging Face mirror.

### Remove a model

```sh
multimodal rm kokoro:f32
```

Files shared with other pulled models or precisions stay in the cache, and so do files that a stopped download of another one has.

### Loaded models

A running [`serve`](server.md) keeps a model loaded after a request.

```sh
multimodal ps
multimodal stop kokoro
```

- `ps` lists what it holds, with the memory counted for each, the main memory its process really uses and the time left before it unloads. When a model has a copy on two devices, it also names each one's device.
- `stop` unloads a model without restarting the server. A model that is answering a request stays loaded.

## Use a running server

While `serve` runs on this computer, `run` sends its work to it, so a model is loaded once and stays loaded for the next command. The first command shows how long loading took; a later one has nothing to load.

```sh
multimodal serve
```

In a second terminal:

```sh
multimodal run kokoro "Hello" -o hello.wav
multimodal run kokoro "Hello again" -o again.wav
```

`run` loads the model itself, as without a server, when the server cannot do exactly what you asked:

- it was started with another `--device`, `--threads` or `--offload`,
- it was started with a `--text-encoder` that your command leaves out,
- it is another version,
- its GPU settings such as `CUDA_VISIBLE_DEVICES` differ from your terminal's.

The same goes for `--verbose`, `--device iphone` and a server that listens on a network address.

If the server is busy with that model, or with others that leave no memory for it, `run` waits its turn. Ctrl-C cancels your command and leaves the server running.

## Pauses in speech

`[pause:4s]`, `[pause:1.5s]` and `[pause:500ms]` leave that much silence, with every speech model.

```sh
multimodal run kokoro "Breathe in. [pause:4s] And out." -o calm.wav
```

## Several voices in one text

`[voice:NAME]` changes the voice for the words after it. It works for every model with voices of its own, and `multimodal show kokoro` lists them.

```sh
multimodal run kokoro "[voice:af_bella] Did you hear that? [voice:am_michael] No. What was it?" -o talk.wav
```

## Saved voices

Models that copy a voice take the name of a saved one. Save it in one of three ways:

- on the [local page](ui.md),
- over [HTTP](server.md#save-a-voice),
- by copying two files to `~/.multimodal/voices`: `anna.wav`, a mono 16-bit recording of 5 to 30 seconds, and `anna.txt` with its words.

```sh
multimodal run qwen3-tts-base "Hello" --voice anna -o hello.wav
```

The folder is `%LOCALAPPDATA%\multimodal\voices` on Windows, or `voices` in `MULTIMODAL_HOME` if you set it.

## Use from an assistant

`multimodal mcp` gives an assistant the downloaded models as tools through the [Model Context Protocol](https://modelcontextprotocol.io): `list_models`, `speak`, `transcribe`, `make_image` and `make_video`. The assistant starts the command itself. In Claude Code, add it once.

```sh
claude mcp add multimodal -- multimodal mcp
```

Claude Desktop, Cursor and others read a settings file.

```json
{"mcpServers": {"multimodal": {"command": "multimodal", "args": ["mcp"]}}}
```

If the assistant does not find `multimodal`, write its full path. Then ask, for example, "Read notes.txt aloud with Kokoro".

- Results are new files in your Downloads folder, or where you ask for them.
- The tools never replace a file and never download a model.
- Each call loads its model and frees the memory afterwards, unless `multimodal serve` is running.
- A call that you cancel stops.
- Some assistants stop a long call. [Use it from coding agents](agents.md) has the setting for each.

## Files and offline use

Set `MULTIMODAL_HOME` to use a different cache. The default is `~/.cache/multimodal` on Linux and macOS or `%LOCALAPPDATA%\multimodal` on Windows.

| Directory | Contents |
| --- | --- |
| `models/<repo>/<revision>/` | Model files |
| `runners/` | Generated model worker configurations |
| `logs/` | Model worker logs |

While online, use `multimodal pull kokoro:f32`. Once it finishes, use the same model, precision and `MULTIMODAL_HOME` offline.

```sh
multimodal run kokoro:f32 "Hello" -o hello.wav
```
