// Several recordings on the Transcribe screen (tools/multimodal/ui/transcribe.js). What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/transcribe.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const S = {transcription: {model: "asr", job: null, on: null, problem: null}, takes: [], values: {}, runOn: {}, files: [], manifests: {asr: {id: "asr", name: "ASR"}}};
const element = {innerHTML: "", textContent: ""};
let saving = () => {}, downloaded = true, sent = [], answer = () => ({text: "words"});
Object.assign(globalThis, {
  S, TONES: 8, $: () => element, $$: () => [], esc: String, icon: () => "", clock: String, listed: () => [], note() {},
  letters: () => 0, keyOf: id => id, params: () => ({}), fields: () => ({}), translates: () => false, ready: () => downloaded,
  select: take => { S.transcription.on = take?.id; }, tick() {}, isCold() {}, drop: take => S.takes.splice(S.takes.indexOf(take), 1), keep: async () => saving(),
  drawBox: () => drawDrop(), manifest: async () => S.manifests.asr, tagOf: () => "f32", textInPieces: () => false, transcriptOptions: () => ({}),
  api: async (_, {body, signal}) => { sent.push(body.get("file")); const reply = await answer(signal); return {json: async () => reply}; },
  // A file whose length the page cannot read is sent as it is.
  Audio: class { set src(_) { queueMicrotask(() => this.onerror()); } },
});
const {useFiles, drawDrop} = await import("data:text/javascript," + encodeURIComponent(source));
const files = ["one.wav", "two.wav", "three.wav"].map(name => new File(["sound"], name));
const reset = () => { S.takes = []; sent = []; };

await useFiles(files);
assert.equal(S.takes.length, 3);
assert.equal(S.transcription.problem, null);

// One that fails does not stop the others, and is named.
reset();
answer = () => { if (sent.length === 2) throw {message: "That sound is broken."}; return {text: "words"}; };
await useFiles(files);
assert.equal(S.takes.length, 2);
assert.deepEqual(S.transcription.problem, {message: "1 of 3 files were not transcribed.", hint: "two.wav: That sound is broken."});

// A transcript opened while the others are worked on stays on the screen.
reset();
answer = () => { if (sent.length === 2) S.transcription.on = S.takes[0].id; return {text: "words"}; };
await useFiles(files);
assert.equal(S.transcription.on, S.takes[0].id);

// Stop ends them all.
reset();
answer = signal => new Promise((_, fail) => { signal.onabort = () => fail(signal.reason); });
const working = useFiles(files);
while (!sent.length) await new Promise(setImmediate);
assert.match(element.innerHTML, /2 more wait their turn/);
S.transcription.job.stop.abort();
await working;
assert.equal(sent.length, 1);
assert.equal(S.takes.length, 0);
assert.doesNotMatch(element.innerHTML, /more wait/);

// Without the model they all wait for its download.
reset();
downloaded = false;
await useFiles(files);
assert.deepEqual(S.files, files);
assert.match(element.innerHTML, /3 files start when the model is here/);

// Stop pressed while a finished transcript is being saved ends the files that wait.
reset();
downloaded = true;
answer = () => ({text: "words"});
saving = () => S.transcription.job?.stop.abort();
await useFiles(files);
assert.equal(sent.length, 1);
saving = () => {};
