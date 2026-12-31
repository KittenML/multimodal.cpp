---
name: multimodal
description: Make speech, transcripts, pictures and videos on this computer with Multimodal.cpp. Use when the user wants a text read aloud, a recording or a video's sound written down, or a picture or video made or changed, without sending it to a cloud service.
---

# Multimodal.cpp

The `multimodal` program runs speech, transcription, image and video models on this computer.

If the tools `list_models`, `speak`, `transcribe`, `make_image` and `make_video` of the `multimodal` server are available, use them. Otherwise use the commands below.

## Check first

```sh
multimodal --version
multimodal list
multimodal list --all
multimodal show kokoro
```

- `list` shows the downloaded models, `list --all` every model.
- `show` lists a model's precisions, settings, voices and memory.
- A download can be many gigabytes. Ask the user before you pull a model, or run one that is not downloaded.
- If `multimodal` is not found, point the user to https://github.com/KittenML/multimodal.cpp to install it.

## Commands

Add `-q` to get only the result.

| Task | Command |
| --- | --- |
| Download a model | `multimodal pull kokoro` |
| Read a text aloud | `multimodal run kokoro "Hello" -o hello.wav -q` |
| Read a text file aloud | `multimodal run kokoro notes.txt -o notes.wav -q` |
| Write down a recording | `multimodal run whisper-turbo meeting.m4a -o meeting.txt -q` |
| Make subtitles of a video | `multimodal run whisper-turbo talk.mp4 -o talk.srt -q` |
| Make a picture | `multimodal run flux-3-image-klein:q4_k "A red kite" -o kite.png -q` |
| Change a picture | `multimodal run flux-3-image-klein:q4_k "Make the kite blue" --in image=kite.png -o blue.png -q` |
| Make a video | `multimodal run wan2.2-ti2v-5b "A red kite in the wind" -o kite.mp4 -q` |

## Good to know

- Name a model in each call. Without one, `speak` takes the first downloaded speech model.
- Choose a new file name. The tools never replace a file.
- Pictures, videos and long recordings can take minutes. Run such a command in the background if your shell tool has a time limit.
- Several calls are faster while `multimodal serve` is running, as the model stays loaded.
- An error comes with a `hint:` line. Follow it.
