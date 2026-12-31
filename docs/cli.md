# Command line

```text
multimodal pull <model[:precision]>
multimodal run <model[:precision]> ["prompt" | input-file ... | -] [--in role=file ...] [--set key=value ...] [-o file|-] [flags]
multimodal run [--no-ui]
multimodal listen <model[:precision]> [--mic NAME] [--set key=value ...] [flags]
multimodal serve [--host 127.0.0.1] [--port 8000] [--keep-alive 5m] [--max-memory 24GB] [--models a,b] [--no-ui] [--allow-origin ORIGIN] [--set key=value ...]
multimodal list [--all]
multimodal show <model>
multimodal rm <model[:precision]>
multimodal ps [--host 127.0.0.1] [--port 8000]
multimodal stop <model[:precision]> [--host 127.0.0.1] [--port 8000]
multimodal mcp
```

Leave off `:precision` to use the default for your device. If you have only a smaller one, `run` uses it and says so. When the default does not fit the GPU's free memory, some models use a smaller one, unless you pass `--offload`. A precision that you name is never changed. `pull` and `rm` without one mean the default.

A file after the model name fills its main input, such as a recording to transcribe. Use `--in` for the other inputs. `multimodal show` lists the inputs and settings of a model.

`multimodal run` without a model opens the [local page](ui.md) in your browser. After `run` with a model in a desktop terminal, the page opens too, and stops after five minutes without use. Pipes, SSH, `--json`, `--quiet`, `--stream` and `--no-ui` do not open it. If port 8000 is in use, `multimodal run` takes the next free port, with its own history. See [`serve` options](server.md).

| Flag | Use |
| --- | --- |
| `--device cpu\|cuda:N\|rocm:N\|metal\|iphone` | Choose a device. GPU indices start at zero. If omitted, the CLI takes the GPU, or the CPU for a model that the GPU cannot run. The CPU is taken only if main memory is large enough. It takes the CPU too if `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` hides every GPU. |
| `--offload auto\|none\|SIZE` | Choose how much GPU memory a model may use, where supported. A size such as `8GB` sets a limit: what does not fit waits in system memory, which is slower. `auto` does this only when the free GPU memory is too small, and `none` never. |
| `--text-encoder NAME` | Load a smaller text encoder, such as `q8_0`, for models that list some. Also for `pull` and `serve`. |
| `--in role=file` | Pass a file for a named input. Repeat for additional inputs. |
| `--set key=value` | Set a model parameter. Repeat for additional parameters. For `serve`, only settings that a model is loaded with, such as `lanes`; a request's own value wins. |
| `--task NAME` | Choose a task supported by the model, such as `translate`. |
| `--seed N`, `--steps N`, `--size WxH` | Set the random seed, generation steps or output dimensions. For images and videos, `--seed -1` picks a seed and prints it. |
| `-n N` | Make 1 to 10 images at once. |
| `--voice NAME`, `--language CODE`, `--instructions TEXT`, `--speed N` | Set speech or transcription options supported by the model. A voice name can be in any case. |
| `--threads N` | Set the number of CPU threads. |
| `--stream` | Receive output as it is generated, where supported. |
| `--play` | Play the speech. The `.wav` file stays. |
| `--mic NAME`, `--list-mics` | For `listen`: choose a microphone, or list them. |
| `-o FILE\|-`, `--output FILE\|-` | Choose a file and format by extension, or use `-` for standard output. |
| `-y`, `--yes` | Download without asking. |
| `--no-ui` | Do not open the local page. `multimodal run --no-ui` serves only the API. |
| `-v`, `--verbose` | Show startup, request and log details on standard error. |
| `-q`, `--quiet` | Show only the result, warnings and errors. |
| `--json` | Print machine-readable JSON on standard output. Use a file for binary output. |
| `-h`, `--help` | Show command help. |
| `--version` | Print the version. |

Raw `.pcm` output is mono signed 16-bit little-endian (`s16le`) at the model's native sample rate, shown by `multimodal show`.

## What you see

Stage timings go to standard error. The output path or transcript goes to standard output.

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

Use `-q` to print just the result and any warnings or errors. With `--json`, `run` prints one object with the model, precision, device, timings in seconds, output path and warnings.

```sh
multimodal run kokoro "Hello" -o hello.wav --json
```

```json
{"backend":"cpu","cache_hit":true,"device":"cpu","model":"kokoro","output_path":"hello.wav","precision":"f32","sample_rate":24000,"timings":{"first_output":0.184560558,"load":2.108292245,"pull":4.1743e-05,"total":2.420575768},"warnings":[]}
```

## Speech

### Text from another program

Pipe text to a speech model. With `--play`, it speaks each sentence as it arrives.

```sh
echo "Hello" | multimodal run kokoro -o hello.wav
your-program | multimodal run kokoro --play
```

The `.wav` file is written at the end. With `--json`, `run` waits for the whole text first.

A single word such as `notes.txt` names a file, and a missing one is an error: pipe it to have it read as text.

Image and video models read a prompt from standard input with `-`. `--play` is tested on Linux only, where it needs `pw-play`, `paplay` or `aplay`.

### Pauses in speech

`[pause:4s]`, `[pause:1.5s]` and `[pause:500ms]` leave that much silence, with every speech model.

```sh
multimodal run kokoro "Breathe in. [pause:4s] And out." -o calm.wav
```

### Several voices in one text

`[voice:NAME]` changes the voice for the words after it, in models with voices of their own. `multimodal show kokoro` lists the voices.

```sh
multimodal run kokoro "[voice:af_bella] Did you hear that? [voice:am_michael] No. What was it?" -o talk.wav
```

### Saved voices

Models that copy a voice take the name of a saved one. Save it on the [local page](ui.md) or over [HTTP](server.md#save-a-voice).

```sh
multimodal run qwen3-tts-base "Hello" --voice anna -o hello.wav
```

You can also copy two files to `~/.multimodal/voices` (`%LOCALAPPDATA%\multimodal\voices` on Windows): `anna.wav`, a mono 16-bit recording of 5 to 30 seconds, and `anna.txt` with its words.

## Transcription

### Your microphone

`multimodal listen` writes down what you say on Linux, macOS and Windows. Each pause ends a line. Press Ctrl-C to stop.

```sh
multimodal listen whisper-turbo
multimodal listen whisper-turbo --language de > notes.txt
```

A second Ctrl-C stops at once, without the last words. Android microphones are not supported yet.

It works with models that list `live_microphone` in `multimodal show`: `now` writes words as you speak, `partial` after each pause. With `nemotron-3-diarization` it writes who speaks when.

`--list-mics` lists the microphones, `--set vad=false` does not split at pauses, and `--json` prints every event as a line of JSON.

`--mic` takes a name from the list, or its number on macOS and Windows. Linux without PulseAudio or PipeWire takes `alsa:NAME`. If the microphone does not open, allow it for your terminal (macOS), or for desktop apps under Privacy & security (Windows).

### Video files

Give a video of up to 256 MB in place of a recording (`mp4`, `mov`, `webm` or `mkv`). This needs ffmpeg.

```sh
multimodal run whisper-turbo talk.mp4 -o talk.srt
```

### Several recordings

Give several files, and only an ending after `-o`. Each text is saved next to its recording, or in the folder before the ending.

```sh
multimodal run whisper-turbo talks/*.mp3 -o .srt
multimodal run whisper-turbo talks/*.mp3 -o subtitles/.srt
```

In PowerShell, write `(dir talks\*.mp3).FullName` in place of `talks/*.mp3`. A recording that fails does not stop the others: the last line on standard error names it, and the exit code is that of the first failure. Without `-o`, the texts go to standard output.

The recordings can also come from a list: a Kaldi `.scp` file with a name and a file on each line, or a NeMo `.json` or `.jsonl` manifest. A manifest has `audio_filepath` on each line, and optionally `uniq_id`, `offset` and `duration` (a part needs ffmpeg). Relative paths are looked for from the current folder, then beside the list. A missing file stops the run before it starts.

```sh
multimodal run nemotron-3-diarization meetings.jsonl -o results/.srt
```

### Silence and noise in a recording

A model can write words where nobody speaks. `--set vad=true` gives it only the parts with speech. `vad_threshold` sets how sure it must be, from 0 to 1 (default 0.5).

```sh
multimodal run whisper-turbo meeting.m4a --set vad=true
```

### Who said what

`diarizer` puts the speakers on the transcript, for models that list it in `multimodal show`. It tells up to eight speakers apart.

```sh
multimodal run parakeet meeting.wav --set diarizer=nemotron-3-diarization -o meeting.txt
```

```text
speaker_0: Shall we start?
speaker_1: Yes, go ahead.
```

`-o meeting.rttm` writes who spoke when, without the words. Times of words are not exact, so a word next to a change of speaker can get the other speaker.

## Images

### Several images

`-n` makes several images of one prompt: `kite.png`, `kite-2.png` and so on. Each has the next seed, which is printed beside the file.

```sh
multimodal run flux "A red kite over a grassy field" -n 4 -o kite.png
```

A PNG keeps its model, prompt, seed and settings inside. `--set embed_settings=false` leaves them out.

## Errors and exit codes

Errors come with a hint on standard error. If a model worker started, the CLI includes its log path and the end of the log. `run` warns, and goes on, when a model seems to need more memory than there is.

| Exit | Meaning | What to try |
| --- | --- | --- |
| 0 | Success | |
| 1 | Invalid command, input, parameter or output path | Check `multimodal --help` or the options in `multimodal show kokoro` for Kokoro. |
| 2 | Unknown model, unsupported device or unavailable precision | Check `multimodal list --all` and choose a device and precision available in your package. |
| 3 | Download or checksum failure | Retry the pull. If access is gated, accept the licence at the URL in the hint and set `HF_TOKEN`. |
| 4 | Model failed to start or load | Check the log. If memory is low, try a smaller precision or `--offload 8GB` where supported. |
| 5 | Inference or output failed | Check the request and log. After "out of memory", free memory or choose a smaller precision, size or length. For a `qwen-image-2.1` edit, use fewer pictures or `--set output_resolution=768`. |
| 130 | Interrupted | Run the command again to retry. |

For example, an unsupported precision gets the options for that device.

```text
error: ltx-2.5:f32 is not available on CUDA
hint: available here: q8_0 (default), bf16, q4_k
```

## Manage models

```sh
multimodal list --all
multimodal show kokoro
multimodal pull kokoro:f32
multimodal list
```

`list` shows downloaded models, and `list --all` shows the full catalog. `run` downloads any missing model files; `pull` downloads ahead of time. Downloads are resumable and checked with SHA-256. In a Linux or macOS terminal, a download of 20 GB or more asks first; `-y` skips the question. Scripts, containers and Windows are never asked.

Remove a downloaded precision with `rm`. Files that other downloaded models use stay.

```sh
multimodal rm kokoro:f32
```

While `multimodal serve` runs on this computer, `run` uses it, so the model stays loaded for the next command. `ps` lists the loaded models with their memory, and `stop` unloads one.

```sh
multimodal ps
multimodal stop kokoro
```

`run` loads the model itself if you ask for another `--device`, `--offload`, `--threads` or `--text-encoder` than the server has. It does the same with `--verbose`, and with a server of another version, with other GPU variables such as `CUDA_VISIBLE_DEVICES`, or on a network address. If the server is busy, `run` waits its turn. Ctrl-C cancels your command, not the server.

## Use from an assistant

`multimodal mcp` lets an assistant speak, transcribe and make images and videos with your downloaded models, through the [Model Context Protocol](https://modelcontextprotocol.io). In Claude Code, add it once.

```sh
claude mcp add multimodal -- multimodal mcp
```

Claude Desktop, Cursor and others read a settings file.

```json
{"mcpServers": {"multimodal": {"command": "multimodal", "args": ["mcp"]}}}
```

If the assistant does not find `multimodal`, write its full path. Results are new files in your Downloads folder. The tools never replace a file and never download a model. Without `multimodal serve`, each call loads its model again.

## Files and offline use

| Directory | Contents |
| --- | --- |
| `models/<repo>/<revision>/` | Model files |
| `runners/` | Generated model worker configurations |
| `logs/` | Model worker logs |

They are in `~/.cache/multimodal` on Linux and macOS, and in `%LOCALAPPDATA%\multimodal` on Windows. Set these variables to change that and more:

| Variable | What it does |
| --- | --- |
| `MULTIMODAL_HOME` | Use a different folder, also for saved voices |
| `HF_TOKEN` | Your Hugging Face token, for models that need approval |
| `HF_ENDPOINT` | Use a Hugging Face mirror |
| `MULTIMODAL_REQUEST_TIMEOUT` | Seconds before a request stops, for `run` and `serve`. The default is four hours, or the length of a longer recording |

Models that you have pulled work offline, with the same precision and `MULTIMODAL_HOME`.
