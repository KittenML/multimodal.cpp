# Local page

Make speech, transcripts, images and video in your browser. The page runs on your computer and works offline once a model is downloaded.

![The Speech screen with one finished recording and the player](ui/speech.png)

## Open it

```sh
multimodal run
```

If no browser opens, go to the address that it prints, normally http://127.0.0.1:8000. Press Ctrl+C in the terminal to stop.

The **Playground** has a screen for **Speech**, **Transcribe**, **Images** and **Video**. On each one:

1. Choose a model with the model button. The page offers to download one if you have none.
2. Type a text or a description and press **Generate**. On **Transcribe**, add a recording.

The **GPU** or **CPU** button at the top chooses where the model runs.

## Speech

| To | Do this |
|---|---|
| Change the voice | Press the voice button beside the model |
| Copy a voice | Press the voice button and add 5 to 30 seconds of one person, from a file or the microphone |
| Use a copied voice again | Save it. You can rename it, or export it for another computer |
| Use several voices | Start each line with a voice, such as `Bella: Hello.` |
| Make a pause | Press **Add pause**, or type `[pause:2s]` |
| Add more work while one runs | Type the next text and press **Queue speech**. **Cancel** removes a waiting request, **Stop** ends the current one |
| Change one line of a recording | Press **Make editable lines**, then redo, edit, move or remove a line under **Recording lines** |
| Hear it only when all of it is ready | Turn off **Play while it is made** |

![A saved voice on the Speech screen and a recording made with it](ui/voice.png)

Choose the **precision** beside the model. **Advanced settings** has **Run on**, which chooses the graphics card or the processor.

![The Speech screen with Advanced settings open, showing Precision and Run on](ui/settings.png)

## Transcribe

Drop sound or video files of up to 250 MB each, or press the microphone and speak. Several files run one after another, and **Stop** ends them all. If a long video is refused, save its sound as MP3. The microphone leaves out silence and noise.

![The Transcribe screen with a transcript that marks tone, pauses and emphasis](ui/transcribe.png)

| To | Do this |
|---|---|
| Save the transcript | Press **Save**: text or JSON, and subtitles (SRT, WebVTT) with models that give times. With speakers, also RTTM |
| See who spoke | Choose a model under **Speaker labels** in Settings, where offered. The labels come when the recording is finished |
| See who is speaking | Use Nemotron 3 Diarization with the microphone |
| See tone, pauses and emphasis | Use a KittenASR Enhanced model. Switch between **Emotion-aware** and **Clean text** |
| Hide words until the end | Turn off **Show words as they come** in Settings |
| Listen faster or slower | Change **Playback speed**, 0.75× to 2×. The saved file does not change |

## Images and video

![The Images screen with a picture changed from another one](ui/images.png)

| To | Do this |
|---|---|
| Try an example | Choose one and press **Use prompt** |
| Make several pictures | Set **How many**, up to 10 |
| Change a picture | Add it, then describe the change |
| See the picture while it is made | Turn on **Show rough preview while generating**, where offered |
| Make the same picture again | Add a saved picture on the Images screen and press **Use its settings**. This brings back its prompt, seed and settings, but not the pictures an edit started from. Videos and recordings do not keep settings |
| Share a picture without its prompt | Turn off **Keep these settings in the picture** before you make it |
| Turn a picture into a video | Press **Make a video from it** |
| Make a longer video | Press **Continue from the last frame**, then describe the next clip |
| Put things in their places | With FLUX.3 Klein, use **Things and their places** in the settings: press **Add a thing**, then move the box and pull its corner |
| Need less memory | Choose a smaller **Precision** in the settings. Some image models also have a smaller **Text encoder** |
| Change a part of a video | On an NVIDIA card under Linux, drop the video with LTX-2.5, set **From second** and **To second**, and describe the scene and what happens. Best when the part runs to the end |

A video can start from a picture. With LTX-2.5, it can also end on one. A larger **Size** allows a shorter **Length**. The model button marks models without sound as **Video only**.

![The Video screen with a finished clip and the picture it continues from](ui/video.png)

## Models

Download and delete models, and see their size, licence and memory.

![The Models screen with downloaded models, their sizes and licences](ui/models.png)

| You see | Meaning |
|---|---|
| **How to run** | The commands for this model |
| **Engine not installed** | Your package has no engine for this model. See [Install](install.md) |
| **Memory**, in the sidebar | What loaded models use. Open it to unload them |

## KittenML Cloud

KittenML Cloud is by invitation. Press **Cloud access** to ask for one. This sends your email address and, if you fill it in, what you want to run.

## Good to know

- Each result can be played, downloaded, edited, repeated or kept as a favourite. **Command and API request** shows how to make it without the page.
- Your results stay in this browser: the last 500, and all favourites.
- **Go to** (Ctrl+K, ⌘K on a Mac, or the magnifying glass on a phone) jumps to a screen, model, voice or saved settings.
- The page is in English, Español, 简体中文 and العربية. Changing the language reloads it, so save your work first.
- On a phone-width window, the button at the top left opens the sidebar.
- A GPU install uses the GPU where the model supports it. `multimodal serve --device cpu` uses the processor.
- Only this computer can open the page. [`multimodal serve`](server.md) hosts it too, on another port with `--port`, or not at all with `--no-ui`.
