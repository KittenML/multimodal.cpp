# Local page

The Playground makes speech, transcripts, images and video on your computer. It works offline once a model is downloaded.

![The Speech screen with one finished recording and the player](ui/speech.png)

## Open it

```sh
multimodal run
```

If the browser does not open, visit http://127.0.0.1:8000. If port 8000 is in use, `multimodal run` takes the next free port and prints its address. Press Ctrl+C in the terminal to stop the server. `multimodal serve` also hosts the page and lets you choose another port.

A new install has no models. Each screen offers one to download, and **Models** lists the rest.

Choose English, Español, 简体中文 or العربية beside the globe in the sidebar. Save your work first. Changing the interface language reloads the page.

## Speech

Pick a model and a voice, type the text and press **Generate**. With models that can stream, choose WAV to hear speech while it is made.

While a request is running, type the next text and choose **Queue speech**. Requests run in the order you add them. Use **Cancel** beside a waiting request to remove it, or **Stop** to end the current request.

- Start two or more lines with a voice name, such as `Bella: Hello.`, to read a text with several voices. `[pause:2s]` makes a pause.
- Models that clone voices copy a recording of one person, from a file or the microphone: press the voice button beside the model. 5 to 30 seconds works best. Save the voice to use it again. You can rename a saved voice, or export it to a file and add that file on another computer the same way as a recording.
- Play, download, edit, repeat or keep each result as a favourite. **Command and API request** shows how to make a result without the page. A text with several voices gives one for each voice's part, each in its own file.
- Write at least two spoken lines and choose **Make editable lines** to make one recording. Under **Recording lines**, play, redo, edit, move or remove a line. **Stop** cancels a redo and keeps the previous recording. **Save WAV** downloads the whole recording.

![A saved voice on the Speech screen and a recording made with it](ui/voice.png)

In a model's settings, **Run on** chooses the graphics card or the processor. Turn off **Play while it is made** to hear speech only once all of it is ready.

![A speech model's settings with Run on and Play while it is made](ui/settings.png)

## Transcribe

![The Transcribe screen with a finished transcript, a time beside each line](ui/transcribe.png)

Drop sound or video files of up to 250 MB each, or press **Record** and speak. Several files are transcribed one after another, and **Stop** ends them all. With models that support live transcription, words appear as you speak. To hide live words, clear **Show words as they come** in Settings. Download the result as text, and with models that give times also as subtitles (SRT or WebVTT) or JSON. If a long video is refused, save its sound as MP3 and use that.

For models that offer **Speaker labels** in Settings, choose a diarization model and download it from **Models** if needed. With labels on, words appear when the recording is finished. The labels are included when you copy or export the transcript.

The player, here and on the Speech screen, has a **Playback speed** from 0.75× to 2×, to read along faster or to check a word slowly. It changes only what you hear, not the saved file.

## Images and video

![The Images screen with a picture changed from another one](ui/images.png)

Describe what you want and press **Run**. The page shows each step while it works.

- **How many**, on the Images screen, makes up to 10 pictures at once, with seeds that follow each other.
- Add a picture to edit it or to use it as a reference, with models that support this.
- A finished picture can start a video with **Make a video from it**.
- A saved picture keeps its model, prompt, seed and settings. Drop or choose it on the Images screen, with nothing in the box, to bring them back. With words or a picture already there, it is added as a picture to work from. The pictures an edit started from are not kept: add them again.
- To share a picture without its prompt, clear **Keep these settings in the picture** in the settings before you make it. Videos and recordings do not keep their settings.
- A video can start from a first frame, and LTX-2.5 also takes a last frame. **Continue from the last frame** sets the first frame of the next clip. Describe it and press **Run**.

![The Video screen with a finished clip and the picture it continues from](ui/video.png)

## Models

![The Models screen with downloaded models, their sizes and licences](ui/models.png)

Download and delete models, choose a precision, and see the memory and disk space they need and the device they run on.

**Memory**, at the bottom of the sidebar, shows the main memory that loaded models use. Open it to unload one of them, or all that are idle. On a phone-width window, open the sidebar with the button at the top left.

## KittenML Cloud

With a Cloud address set (below), the model button also offers KittenML Cloud and lists models that run there instead of on your computer: **your input leaves this computer**. Choose **Use KittenML Cloud**, paste your KittenML API key from platform.kittenml.com and press **Save key**. Press **Deploy** if offered. The first week is free, then use is billed to your KittenML account per second of GPU time. The key is saved in your browser, and **Remove key** deletes it. Live words while you speak, speaker labels and saved voices work only on your computer.

Cloud is off until it is live. To offer it, start the server with `MULTIMODAL_CLOUD_URL=https://cloud.kittenml.com`. Opening the page sends nothing there. The page contacts Cloud when you save a key or choose **Use KittenML Cloud** with a saved key.

## Good to know

- Press **Go to** (Ctrl+K, or the magnifying glass on a phone) to jump to a screen, a model, a voice or saved settings.
- Your results stay in the browser: the last 500, and favourites until you delete them.
- The page is served only to this computer. Turn it off with `multimodal serve --no-ui`.
- A GPU install runs models on the GPU when the model supports it. Start it with `multimodal serve --device cpu` to run them on the processor.
