// Several recordings on the Transcribe screen (tools/multimodal/ui/transcribe.js). What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/transcribe.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const S = {transcription: {model: "asr", job: null, on: null, problem: null}, takes: [], values: {}, runOn: {}, files: [], manifests: {asr: {id: "asr", name: "ASR"}}};
const element = {innerHTML: "", textContent: ""}, microphone = {innerHTML: "", firstElementChild: null, hidden: false};
// Load the real chooser in this data-URL harness; only the browser environment stands in.
globalThis.document = {addEventListener() {}};
globalThis.localStorage = {getItem() { return null; }};
const microphoneSource = readFileSync(new URL("../../tools/multimodal/ui/microphone.js", import.meta.url), "utf8");
const {getMicrophone, microphoneChoice, microphoneReason} = await import("data:text/javascript," + encodeURIComponent(microphoneSource));
let saving = () => {}, downloaded = true, sent = [], posted, settings = {}, labels, answer = () => ({text: "words"});
Object.assign(globalThis, {
  S, TONES: 8, $: selector => selector === "#transcribe-microphone" ? microphone : element, getMicrophone, microphoneChoice, microphoneReason, $$: () => [], esc: String, icon: () => "", clock: String, listed: () => [], note() {},
  letters: () => 0, keyOf: id => id, params: () => settings, fields: (_, set) => set, translates: () => false, ready: () => downloaded, inCloud: () => false, placed: (m, set) => ({name: m.name, set}),
  speakerProblem: () => labels,
  select: take => { S.transcription.on = take?.id; }, tick() {}, isCold() {}, drop: take => S.takes.splice(S.takes.indexOf(take), 1), keep: async () => saving(),
  drawBox: () => drawDrop(), drawDock() {}, manifest: async () => S.manifests.asr, tagOf: () => "f32", textInPieces: (_, __, on) => on, transcriptOptions: on => on ? {stream: "true"} : {},
  api: async (_, {body, signal}) => { posted = body; sent.push(body.get("file")); const reply = await answer(signal); return {json: async () => reply}; },
  // A file whose length the page cannot read is sent as it is.
  Audio: class { set src(_) { queueMicrotask(() => this.onerror()); } },
});
const {useFiles, drawDrop, FILES, record, openMic, micOpen, transcriptMatches} = await import("data:text/javascript," + encodeURIComponent(source));
// Transcript search counts literal, case-insensitive occurrences at their original offsets.
assert.deepEqual(transcriptMatches(["One [a+b]. [A+B].", "[a+b]"], "[a+b]"), [
  {line: 0, start: 4, end: 9},
  {line: 0, start: 11, end: 16},
  {line: 1, start: 0, end: 5},
]);
assert.deepEqual(transcriptMatches(["🚀 ÉLAN again"], "élan AGAIN"), [{line: 0, start: 3, end: 13}]);
assert.deepEqual(transcriptMatches(["text"], " "), []);
assert.deepEqual(transcriptMatches(["text"], "missing"), []);
// A phrase that a line break cuts in two, or in three, is still found. Chinese and Japanese join without a space.
assert.deepEqual(transcriptMatches(["the quick brown", "fox", "jumps, brown fox"], "Brown fox jumps"), [{line: 0, start: 10, end: 5, endLine: 2}]);
assert.deepEqual(transcriptMatches(["the quick brown", "fox brown"], "brown"), [{line: 0, start: 10, end: 15}, {line: 1, start: 4, end: 9}]);
assert.deepEqual(transcriptMatches(["今日は良い", "天気です"], "良い天気"), [{line: 0, start: 3, end: 2, endLine: 1}]);
assert.deepEqual(transcriptMatches(["コーヒー", "を飲む"], "コーヒーを"), [{line: 0, start: 0, end: 1, endLine: 1}]);
// The join is chosen at each break, and an empty line does not break a phrase.
assert.deepEqual(transcriptMatches(["OK 今日は良い", "天気です"], "良い天気"), [{line: 0, start: 6, end: 2, endLine: 1}]);
assert.deepEqual(transcriptMatches(["fox", "", "jumps"], "fox jumps"), [{line: 0, start: 0, end: 5, endLine: 2}]);
const files = ["one.wav", "two.wav", "three.wav"].map(name => new File(["sound"], name));
const reset = () => { S.takes = []; sent = []; };

await useFiles(files);
assert.match(microphone.innerHTML, /Choose microphone/);
assert.equal(microphone.hidden, false);
S.transcription.job = {doing: "Listening"};
drawDrop();
assert.equal(microphone.hidden, true);
S.transcription.job = null;
drawDrop();
assert.equal(microphone.hidden, false);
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
assert.deepEqual([...S.files], files);
assert.equal(S.files.cloud, false); // dropped for this computer: they stay here wherever the model goes meanwhile
assert.match(element.innerHTML, /3 files start when the model is here/);

// Stop pressed while a finished transcript is being saved ends the files that wait.
reset();
downloaded = true;
answer = () => ({text: "words"});
saving = () => S.transcription.job?.stop.abort();
await useFiles(files);
assert.equal(sent.length, 1);
saving = () => {};

// Speaker labels use the whole recording, even for a model that can stream.
reset();
S.transcription.stream = true;
settings = {diarizer: "nemotron-3-diarization"};
answer = () => ({text: "Hello again. Yes.", segments: [
  {text: "Hello again.", start: 0, end: 1, speaker: "speaker_0"},
  {text: "Yes.", start: 1, end: 2, speaker: "speaker_1"},
], words: [{word: "Hello", start: 0, end: .2}, {word: "again.", start: .2, end: 1}]});
await useFiles(files.slice(0, 1));
assert.equal(posted.get("diarizer"), "nemotron-3-diarization");
assert.equal(posted.get("response_format"), "verbose_json");
assert.equal(posted.has("stream"), false);
const labelled = S.takes[0];
assert.equal(labelled.text, "Hello again. Yes.");
assert.deepEqual(labelled.lines[0].words, [[0, .2, "Hello "], [.2, 1, "again."]]);
assert.equal(FILES.txt(labelled), "speaker_0: Hello again.\nspeaker_1: Yes.\n");
assert.match(FILES.srt(labelled), /00:00:01,000 --> 00:00:02,000\nspeaker_1: Yes\./);
assert.match(FILES.vtt(labelled), /00:00:01.000 --> 00:00:02.000\nspeaker_1: Yes\./);
assert.equal(JSON.parse(FILES.json(labelled)).segments[0].speaker, "speaker_0");

reset();
S.transcription.stream = false;
settings = {};
await useFiles(files.slice(0, 1));
assert.equal(posted.has("diarizer"), false);
assert.equal(FILES.txt(S.takes[0]), "Hello again.\nYes.\n");

// A saved setting that can no longer run is explained before uploading any file.
reset();
labels = {message: "Speaker labels are unavailable on this device."};
await useFiles(files);
assert.equal(sent.length, 0);
assert.equal(S.takes.length, 0);
assert.equal(S.transcription.problem, labels);
labels = undefined;
// Leaving Transcribe while browser permission is pending closes the stream without starting a hidden recording.
let resolveMic, finishModule, stopped = false, closed = false;
Object.defineProperty(globalThis, "navigator", {configurable: true, value: {mediaDevices: {
  getUserMedia: () => new Promise(resolve => { resolveMic = resolve; }),
}}});
Object.assign(globalThis, {
  hush() {},
  AudioContext: class {
    audioWorklet = {addModule: () => new Promise(resolve => { finishModule = resolve; })};
    createMediaStreamSource() { return {connect() {}}; }
    close() { closed = true; }
  },
  AudioWorkletNode: class { port = {}; },
});
S.page = "transcribe"; S.kind = "transcription"; S.transcription.job = null;
// Loading the processor must neither open the microphone early nor ask for it after leaving the page.
const preparing = record();
assert.equal(resolveMic, undefined);
S.page = "create"; S.kind = "speech";
finishModule();
await preparing;
assert.equal(resolveMic, undefined);
assert.ok(closed && !micOpen());
S.page = "transcribe"; S.kind = "transcription"; closed = false;

const switching = record();
S.transcription.model = "other";
finishModule();
await switching;
assert.equal(resolveMic, undefined);
assert.ok(closed && !micOpen());
S.transcription.model = "asr"; closed = false;

const opening = record();
finishModule();
await Promise.resolve();
assert.equal(micOpen(), true);
S.page = "create"; S.kind = "speech";
resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
await opening;
assert.equal(stopped, true);
assert.equal(closed, true);
assert.equal(micOpen(), false);
assert.equal(S.transcription.job, null);

// A speaker model can become unavailable while microphone permission is pending.
stopped = false; closed = false; labels = undefined;
S.page = "transcribe"; S.kind = "transcription"; S.transcription.job = null;
const openingWithLabels = record();
finishModule();
await Promise.resolve();
assert.equal(micOpen(), true);
labels = {message: "Speaker labels are unavailable on this device."};
resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
await openingWithLabels;
assert.equal(stopped, true);
assert.equal(closed, true);
assert.equal(micOpen(), false);
assert.equal(S.transcription.job, null);
assert.equal(S.transcription.problem, labels);

// A browser can refuse a live socket before it creates one. Stop still closes the mic and submits the recording.
reset();
labels = undefined;
stopped = closed = false;
S.transcription.stream = true;
let port;
Object.assign(globalThis, {
  location: {origin: "http://localhost"},
  WebSocket: class { constructor() { throw Error("Live connection blocked"); } },
  AudioWorkletNode: class { port = port = {}; },
  meterOf: () => ({count: 0, heights: []}), measure: (meter, data) => { meter.count += data.length; },
  path: () => "", squeeze: () => [], wavHeader: () => new ArrayBuffer(44),
  eventsOf: async function* () { yield {type: "transcript.text.done", text: "recorded"}; },
});
element.setAttribute = () => {};
const recording = record();
finishModule();
await Promise.resolve();
resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
await new Promise(resolve => setImmediate(resolve));
port.onmessage({data: new Float32Array(1600)});
assert.equal(sent.length, 0);
S.transcription.job.stop.abort();
await recording;
assert.equal(micOpen(), false);
assert.ok(stopped && closed);
assert.equal(sent.length, 1);
assert.equal(sent[0].size, 44 + 3200);
assert.equal(S.takes[0].text, "recorded");
assert.equal(S.transcription.job, null);

// A microphone that requires the browser's rate must still supply tenths of a second at the model rate.
for (const [native, rate] of [[48000, 16000], [44100, 16000], [48000, 24000], [44100, 24000]]) {
  let requests = 0, closes = 0, stops = 0, captured, disconnect = false;
  const track = {stop() { stops++; }};
  navigator.mediaDevices.getUserMedia = async () => { requests++; return {getTracks: () => [track]}; };
  globalThis.AudioContext = class {
    constructor(options) { this.sampleRate = options?.sampleRate ?? native; }
    audioWorklet = {addModule: async () => { if (disconnect && this.sampleRate === native) track.readyState = "ended"; }};
    createMediaStreamSource() {
      if (this.sampleRate !== native) throw new DOMException("Rate mismatch", "NotSupportedError");
      return {connect() {}};
    }
    createBiquadFilter() { return {frequency: {}, Q: {}, connect() {}}; }
    close() { closes++; }
  };
  const close = await openMic(rate, data => { captured = data; }, () => {}, () => true);
  const input = Float32Array.from({length: native / 10}, (_, i) => i / native);
  port.onmessage({data: input});
  assert.equal(captured.length, rate / 10);
  for (let i = 0; i < captured.length; i++) assert.ok(Math.abs(captured[i] - i / rate) < 1e-6);
  close();
  assert.equal(requests, 1);
  assert.equal(closes, 2);
  assert.equal(stops, 1);
  assert.equal(micOpen(), false);

  // Losing the device during the second module load must not start a recording.
  disconnect = true;
  await assert.rejects(openMic(rate, () => {}, () => {}, () => true), error => /disconnected/.test(error.hint));
  assert.equal(stops, 2);
  assert.equal(closes, 4);
  assert.equal(micOpen(), false);
}
