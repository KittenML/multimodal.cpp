// Which models have a streaming switch, and what it changes in a request (tools/multimodal/ui/stream.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/stream.js", import.meta.url), "utf8");
const {hearsLive, speechOptions, switchShown, textInPieces, transcriptOptions, watching} = await import("data:text/javascript," + encodeURIComponent(source));
const model = id => {
  const m = JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
  return [m, Object.keys(m.precisions)[0]];
};
const kokoro = model("kokoro"), buffered = model("kitten-tts-mini-0.8"), tiny = model("kitten-asr-tiny"), sounds = model("ast-audioset");

assert.ok(switchShown(...kokoro, "wav"));
assert.ok(!switchShown(...kokoro, "mp3")); // only WAV is played while it is made
assert.ok(switchShown(...tiny, "txt")); // its answer does not stream, but its words show while you speak
assert.ok(switchShown(...model("cohere-transcribe-2.0"), "txt")); // and this one takes no live audio, but its answer streams
for (const id of ["moonshine-streaming-tiny", "moonshine-streaming-small", "moonshine-streaming-medium", "nemotron-3-diarization"]) assert.ok(hearsLive(...model(id)), id);
assert.ok(!hearsLive(...model("cohere-transcribe-2.0")) && !hearsLive(...sounds));
assert.ok(!switchShown(...buffered, "wav"));
assert.ok(!switchShown(...sounds, "txt"));

assert.deepEqual(speechOptions(...kokoro, true, "wav"), {stream: true, response_format: "pcm"});
assert.deepEqual(speechOptions(...kokoro, false, "wav"), {response_format: "wav"});
assert.deepEqual(speechOptions(...buffered, true, "wav"), {response_format: "wav"});
assert.deepEqual(transcriptOptions(true, "segment"), {stream: "true"});
assert.deepEqual(transcriptOptions(false, "word"), {response_format: "verbose_json"});
for (const times of [undefined, "none"]) assert.deepEqual(transcriptOptions(false, times), {response_format: "json"});

// A model without a switch works as before, whatever was chosen for another one.
assert.ok(!watching(...tiny, false));
assert.ok(watching(...buffered, false) && watching(...sounds, false));

// A transcript is asked for in pieces only where there is a switch for it.
assert.ok(!textInPieces(...sounds, true));
assert.ok(textInPieces(...tiny, true) && !textInPieces(...tiny, false));
