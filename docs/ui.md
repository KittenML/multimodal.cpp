# Local page

The Playground makes speech, transcripts, images, video and music, and upscales pictures and videos, on your computer. It works offline once a model is downloaded.

![The Speech screen with one finished recording and the player](ui/speech.png)

## Open it

```sh
multimodal ui
```

`multimodal run` with no model does the same.

- If the browser does not open, visit the address that it prints, normally http://127.0.0.1:8000.
- Press Ctrl+C in the terminal to stop the server.
- `multimodal serve` also hosts the page and lets you choose another port.

## Screens

The **Playground** has five screens: **Speech**, **Transcribe**, **Images**, **Video** and **Music**. A new install has no models: the first screen suggests one for speech, transcripts, images and video and says what will not run here. **Models** lists the rest.

| Control | What it does |
| --- | --- |
| Model button, under the text or audio box | Lists the models for the screen. Type a name or a task to find one. If nothing on this screen matches, choose **Show matches across all tasks**. |
| Microphone in a text box | Types what you say using a downloaded speech-to-text model. You can review a suggestion to remove some English hesitation sounds. |
| **i** beside a model | Shows how to run it, with commands to copy |
| **GPU** or **CPU** button in the header | Shows where the model runs. Press it to choose the graphics card or the processor. |
| Globe in the sidebar | Choose English, Español, 简体中文 or العربية. Save your work first: changing the interface language reloads the page. |

## Speech

Pick a model and a voice, type the text and press **Generate**.

- Where a model has many voices, search them by name.
- The page shows when the model is loading, when speech is being made and when it is playing.
- With models that can stream, choose WAV to hear speech while it is made.
- With KittenTTS 2 and Chatterbox Turbo, buttons under the text add a sound, such as a laugh.

### Queue

While a request is running, type the next text and choose **Queue speech**. Requests run in the order you add them. Use **Cancel** beside a waiting request to remove it, or **Stop** to end the current request.

### Several voices and pauses

- Start two or more lines with a voice name, such as `Bella: Hello.`, to read a text with several voices.
- `[pause:2s]` makes a pause, and **Add pause** puts one in the text.
- **Open text file**, or dropping a `.txt` or `.md` file on the screen, puts its paragraphs in the text, one on each line.

### Cloned voices

Models that clone voices copy a recording of one person, from a file or the microphone.

- Press the voice button beside the model. 5 to 30 seconds works best.
- Save the voice to use it again.
- You can rename a saved voice, or export it to a file and add that file on another computer the same way as a recording.

### Design a voice

With Qwen3-TTS VoiceDesign, VoxCPM2, BreezeTTS 2 and OmniVoice, choose **Design a voice** to describe a voice in words and try it. OmniVoice takes only the traits shown. BreezeTTS 2 and OmniVoice are for non-commercial use.

**Keep this voice**, under a result, saves its sound and words as a voice for the models that clone voices.

### Results

- Play, download, edit, repeat or keep each result as a favourite.
- **Command and API request** shows how to make a result without the page. A text with several voices gives one for each voice's part, each in its own file.

### Recording lines

Write at least two spoken lines and choose **Edit line by line** to make one recording.

- Under **Recording lines**, play, redo, edit, move or remove a line.
- **Stop** cancels a redo and keeps the previous recording.
- **Save WAV** downloads the whole recording.

![A saved voice on the Speech screen and a recording made with it](ui/voice.png)

### Settings

- **Run on**, in Settings (under **Advanced settings** on this screen), chooses the graphics card or the processor.
- **Processor threads**, on the **Settings** screen, sets how many CPU threads your requests take.
- Turn off **Play while it is made**, above the text, to hear speech only once all of it is ready.

![The Speech screen with Advanced settings open, showing Precision and Run on](ui/settings.png)

## Transcribe

![The Transcribe screen with a transcript that marks tone, pauses and emphasis](ui/transcribe.png)

Drop sound or video files of up to 250 MB each, or speak into the microphone. Several files are transcribed one after another, and **Stop** ends them all. If a long video is refused, save its sound as MP3.

### Live transcription

- With models that support it, words appear as you speak, or after each pause.
- Nemotron 3 Diarization shows who is speaking. With **Speaker labels**, the speakers are added when you stop.
- On an NVIDIA or AMD graphics card, Whisper and Nemotron 3.5 ASR also show them beside each finished sentence while you speak.
- To hide live words, clear **Show words as they come** in Settings.
- The microphone leaves out silence and noise.

### Save a transcript

| Format | When |
| --- | --- |
| Text or JSON | Always |
| Subtitles (SRT or WebVTT) | With models that give times |
| RTTM, which says who spoke when | A transcript with speakers |

### Tone and emphasis

The KittenASR Enhanced models also show how the words were said:

- the tone, such as Happy,
- pauses,
- sounds such as a chuckle,
- emphasis from 1 (light) to 3 (strong).

Switch between **Emotion-aware** and **Clean text**. You can download the text with these markers or without them.

### Speaker labels

For models that offer **Speaker labels** in Settings, choose a diarization model and download it from **Models** if needed. The labels are included when you copy or export the transcript.

### Playback speed

The player, here and on the Speech screen, has a **Playback speed** from 0.75× to 2×, to read along faster or to check a word slowly. It changes only what you hear, not the saved file.

## Images and video

![The Images screen with a picture changed from another one](ui/images.png)

Describe what you want and press **Generate**. The page shows each step while it works.

- If the model is not on your computer yet, the button downloads it. With a description typed, it downloads and then generates.
- To try a ready example, choose one and press **Use prompt**.
- If a model needs too much memory, choose a smaller **Precision** in the settings. Some image models also have a smaller **Text encoder**.

### Images

- **How many**, on the Images screen, makes up to 10 pictures at once, with seeds that follow each other.
- Add a picture to edit it or to use it as a reference, with models that support this.
- **Things and their places**, in the settings of FLUX.3 Klein, puts each thing you name in a box of the picture. Press **Add a thing**, then move the box and pull its corner with the mouse, a finger or a pen, or type its sides. A drag beside it makes another one.
- A finished picture can start a video with **Make a video from it**.

### Saved settings

- A saved picture keeps its model, prompt, seed and settings.
- To bring them back, add it on the Images screen and press **Use its settings**. Words that are already in the box stay.
- The pictures an edit started from are not kept: add them again.
- To share a picture without its prompt, clear **Keep these settings in the picture** in the settings before you make it.
- Videos and recordings do not keep their settings.

### Video

- **Length** on the Video screen goes up to what the model can make in the chosen **Size**. A larger picture allows a shorter video.
- The model button says whether a video model makes sound or **Video only**.
- A video can start from a first frame, and LTX-2.5 also takes a last frame.
- **Continue from the last frame** sets the first frame of the next clip. Describe it and press **Generate**.
- On an NVIDIA card under Linux, LTX-2.5 can change a part of a video. Drop the video, set **From second** and **To second**, and describe the scene and what happens in a few sentences. This works best when the part runs to the end of the video.

![The Video screen with a finished clip and the picture it continues from](ui/video.png)

## Music

Describe a song under **Description**, write its words under **Lyrics**, with tags such as `[verse]` and `[chorus]`, and press **Generate**. Write `[Instrumental]` for music without singing. Length, language, tempo, key and seed are under **Settings**, and the other [settings of ACE-Step](models/ace-step.md#settings) under **Advanced settings**. **Use its audio codes** makes a finished song again from its codes. [ACE-Step](models/ace-step.md) runs on x86-64 Linux.

## Upscale

On **Images** or **Video**, press **Upscale** under a finished result, or add your own pictures and videos with **Upscale a file**. Then press **Upscale**. Each file gets its own result.

- [Real-ESRGAN](models/real-esrgan.md) explains the models and the settings.
- **File type**, in the settings, chooses the format of a picture. A video comes out as MP4.

## Remove a background

On **Images**, press **Remove background** under a finished picture, or add your own with **Remove a background**. Then press **Generate**. Each picture gets its own result, and **Back to the prompt** returns to the model you had.

- [BiRefNet Lite](models/birefnet.md) is the model that does it.

## Models

![The Models screen with downloaded models, their sizes and licences](ui/models.png)

- Download and delete models, and choose a precision.
- See the memory and disk space they need and the device they run on.
- **How to run** shows the commands for a model.
- **Engine not installed** means that the package on your computer does not include what the model needs: see [Install](install.md).
- **Memory**, at the bottom of the sidebar, shows the main memory that loaded models use. Open it to unload one of them, or all that are idle.
- On a phone-width window, open the sidebar with the button at the top left.

## KittenML Cloud

KittenML Cloud is by invitation. To ask for an invite, choose **Cloud access** on the Speech, Transcribe, Images or Video screen. Asking sends only your email address and, if you fill it in, what you would like to run.

## Good to know

- Press **Go to** (Ctrl+K, ⌘K on a Mac, or the magnifying glass on a phone) to jump to a screen, a model, a voice or saved settings.
- Your results stay in the browser: the last 500, and favourites until you delete them.
- The page is served only to this computer. Turn it off with `multimodal serve --no-ui`.
- A GPU install runs models on the GPU when the model supports it. Start it with `multimodal serve --device cpu` to run them on the processor.
