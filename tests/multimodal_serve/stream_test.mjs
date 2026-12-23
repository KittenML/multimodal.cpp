// Which models have a streaming switch, and what it changes in a request (tools/multimodal/ui/stream.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/stream.js", import.meta.url), "utf8");
const {speechOptions, switchShown, textInPieces, transcriptOptions, watching} = await import("data:text/javascript," + encodeURIComponent(source));
const model = id => {
  const m = JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
  return [m, Object.keys(m.precisions)[0]];
};
const kokoro = model("kokoro"), buffered = model("kitten-tts-mini-0.8"), tiny = model("kitten-asr-tiny"), sounds = model("ast-audioset");

assert.ok(switchShown(...kokoro, "wav"));
assert.ok(!switchShown(...kokoro, "mp3")); // only WAV is played while it is made
assert.ok(switchShown(...tiny, "txt")); // its answer does not stream, but its words show while you speak
assert.ok(switchShown(...model("cohere-transcribe-2.0"), "txt")); // and this one takes no live audio, but its answer streams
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

// Cohere refuses word times in pieces, so the page asks for segments at first, and for words only in one answer.
const cohere = model("cohere-transcribe-2.0"), nemotron = model("nemotron-3.5-asr-streaming");
for (const id of ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"]) assert.equal(model(id)[0].params.timestamps.values[0], "segment");
assert.ok(textInPieces(...cohere, true, "segment") && !textInPieces(...cohere, true, "word"));
assert.ok(textInPieces(...nemotron, true, "word")); // its words come with the pieces
assert.ok(!textInPieces(...sounds, true)); // a model without the switch is asked for one answer: AST refuses pieces
assert.ok(textInPieces(...tiny, true) && !textInPieces(...tiny, false));
