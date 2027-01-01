// Which models have a streaming switch, and what it changes in a request (tools/multimodal/ui/stream.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import vm from "node:vm";
const source = readFileSync(new URL("../../tools/multimodal/ui/stream.js", import.meta.url), "utf8");
const {hearsLive, redoes, speechOptions, switchOn, switchShown, textInPieces, transcriptOptions, watching} = await import("data:text/javascript," + encodeURIComponent(source));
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

// VoxCPM2 redoes a runaway answer only when none of it was sent yet. The page as it opens (nothing kept for the model,
// the kind's switch on) asks it for the whole answer; ticking the switch, or turning retry_badcase off, plays it as made.
const vox = model("voxcpm2");
const sentFor = (retry, own, of) => speechOptions(...vox, switchOn(vox[0], retry, own, of), "wav");
for (const own of [null, undefined, ""]) assert.deepEqual(sentFor(undefined, own, true), {response_format: "wav"});
assert.deepEqual(sentFor(true, null, true), {response_format: "wav"});
assert.deepEqual(sentFor(undefined, "on", false), {stream: true, response_format: "pcm"});
assert.deepEqual(sentFor(false, null, true), {stream: true, response_format: "pcm"});
assert.deepEqual(sentFor(false, "on", false), {response_format: "wav"});
assert.ok(redoes(vox[0]) && !redoes(vox[0], false) && !redoes(kokoro[0]) && !redoes(tiny[0]));
assert.equal(switchOn(kokoro[0], undefined, null, true), true);
assert.equal(switchOn(kokoro[0], undefined, "on", false), false);

// The page itself: its speak() and streamOn from app.js, with the rest of the page stubbed. What goes to the server is read.
const page = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const speak = page.slice(page.indexOf("function speak(replay, borrowed)"));
const code = page.match(/^const streamOn = .*$/m)[0] + "\n" + speak.slice(0, speak.indexOf("\n}\n") + 3);
function sent([m, tag], {kept = {}, set = {}, kind = true} = {}) {
  let body;
  vm.runInNewContext(code + "speak();", {
    redoes, speechOptions, switchOn, watching, store: {get: key => kept[key] ?? null}, value: (_, name) => set[name],
    S: {speech: {model: m.id, stream: kind, job: null}, manifests: {[m.id]: m}}, box: {value: "Good night.", focus() {}},
    micOpen: () => false, note() {}, t: x => x, keyOf: x => x, refRole: () => undefined, names: () => [], cast: () => [],
    formatOf: () => "wav", copyProblem: () => null, drawDock() {}, drawSpeechQueue() {}, grow() {}, keepText() {}, tagOf: () => tag,
    speechTake: () => ({values: {}, set: {}}), withoutReference: (_, x) => x, params: () => ({seed: 6}), sentDevice: () => ({}),
    savedVoices: () => [], captureVoiceTokens: () => [], speechQueueId: 0, speechQueue: [], runSpeech: item => { body = item.body; },
  });
  return {...body.params};
}
assert.deepEqual(sent(vox), {seed: 6, response_format: "wav"}); // the page as it opens
assert.deepEqual(sent(vox, {kept: {"stream-voxcpm2": "on"}}), {seed: 6, stream: true, response_format: "pcm"});
assert.deepEqual(sent(vox, {set: {retry_badcase: false}}), {seed: 6, stream: true, response_format: "pcm"});
assert.deepEqual(sent(kokoro), {seed: 6, stream: true, response_format: "pcm"});
assert.deepEqual(sent(kokoro, {kind: false}), {seed: 6, response_format: "wav"});
assert.ok(page.includes('id="stream" ${streamOn(m) ? "checked" : ""}')); // and the box shows what is sent
