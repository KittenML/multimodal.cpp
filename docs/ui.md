# Local page

`multimodal serve` has a web page for speech, transcription, images and video. It runs on your computer, and works offline once a model is downloaded.

![The Speech screen with one finished recording and the player](ui/speech.png)

## Open it

```sh
multimodal serve
```

Open http://127.0.0.1:8000. A new install has no models: each screen offers one to download, and **Models** lists the rest.

## Speech

Pick a model and a voice, type the text and press the arrow. With models that can stream, speech starts to play while it is made. Turn that off with **Play while it is made** in the settings.

- Start two or more lines with a voice name, such as `Bella: Hello.`, to read a text with several voices. `[pause:2s]` makes a pause.
- Models that clone voices copy a recording of one person, from a file or the microphone. 5 to 30 seconds works best. Save the voice to use it again.
- Play, download, edit, repeat or keep each result as a favourite. **Command and API request** shows how to make a result without the page. A text with several voices gives one for each voice's part, each in its own file.

![A saved voice on the Speech screen and a recording made with it](ui/voice.png)

In a model's settings, **Run on** chooses the graphics card or the processor. Turn off **Play while it is made** to hear speech only once all of it is ready.

![A speech model's settings with Run on and Play while it is made](ui/settings.png)

## Transcribe

![The Transcribe screen with a finished transcript, a time beside each line](ui/transcribe.png)

Drop sound or video files of up to 250 MB each, or press **Record** and speak. Several files are transcribed one after another, and **Stop** ends them all. With models that support live transcription, words appear as you speak. **Show words as they come**, in the settings, turns the live words off. Download the result as text, and with models that give times also as subtitles (SRT or WebVTT) or JSON. If a long video is refused, save its sound as MP3 and use that.

The player, here and on the Speech screen, has a **Playback speed** from 0.75× to 2×, to read along faster or to check a word slowly. It changes only what you hear, not the saved file.

## Images and video

![The Images screen with a picture changed from another one](ui/images.png)

Describe what you want and press the arrow. The page shows each step while it works.

- **How many**, in **Shape** on the Images screen, makes up to 10 pictures at once, with seeds that follow each other.
- Add a picture to edit it or to use it as a reference, with models that support this.
- A finished picture can start a video with **Make a video from it**.
- A saved picture keeps its model, prompt, seed and settings. Drop or choose it on the Images screen, with nothing in the box, to bring them back. With words or a picture already there, it is added as a picture to work from. The pictures an edit started from are not kept: add them again.
- To share a picture without its prompt, clear **Keep these settings in the picture** in the settings before you make it. Videos and recordings do not keep their settings.
- A video can start from a first frame, and LTX-2.5 also takes a last frame. **Continue from the last frame** makes the next clip.

![The Video screen with a finished clip and the one before it](ui/video.png)

## Models

![The Models screen with downloaded models, their sizes and licences](ui/models.png)

Download and delete models, choose a precision, and see the memory and disk space they need and the device they run on.

**Memory** shows the main memory that loaded models use. Open it to unload one of them, or all that are idle. On a phone-width window it is at the bottom of this screen.

## Good to know

- Press the search button to jump to a screen, a model, a voice or saved settings.
- Your results stay in the browser: the last 500, and favourites until you delete them.
- The page is served only to this computer. Turn it off with `multimodal serve --no-ui`.
- A GPU install runs models on the GPU when the model supports it. Start it with `multimodal serve --device cpu` to run them on the processor.
