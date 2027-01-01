// Several recordings on the Transcribe screen (tools/multimodal/ui/transcribe.js). What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readdirSync, readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {englishSource} from "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/transcribe.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const S = {transcription: {model: "asr", job: null, on: null, problem: null}, takes: [], values: {}, runOn: {}, files: [], manifests: {asr: {id: "asr", name: "ASR", params: {}, precisions: {f32: {}}, outputs: {stream: true}, features: {live_microphone: "now"}}}};
const streamSource = readFileSync(new URL("../../tools/multimodal/ui/stream.js", import.meta.url), "utf8");
const element = {innerHTML: "", textContent: ""}, waits = {innerHTML: ""}, help = {textContent: ""}, microphone = {innerHTML: "", firstElementChild: null, hidden: false}, clear = {};
// Load the real chooser in this data-URL harness; only the browser environment stands in.
globalThis.document = {addEventListener() {}};
globalThis.localStorage = {getItem() { return null; }};
const microphoneSource = englishSource("microphone");
const {getMicrophone, microphoneChoice, microphoneReason} = await import("data:text/javascript," + encodeURIComponent(microphoneSource));
let saving = () => {}, savedSound, savedInputs, downloaded = true, card = false, sent = [], posted, settings = {}, labels, answer = () => ({text: "words"});
Object.assign(globalThis, await import("data:text/javascript," + encodeURIComponent(streamSource)), {
  File, S, TONES: 8, $: selector => selector === "#transcribe-microphone" ? microphone : selector === "#clear-transcript" ? clear : selector === "#held" ? waits : selector === "#mic-help" ? help : element, getMicrophone, microphoneChoice, microphoneReason, $$: () => [], esc: text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`), icon: () => "", clock: String, listed: () => [], note() {},
  letters: () => 0, keyOf: id => id, params: () => settings, fields: (_, set) => set, translates: () => false, ready: () => downloaded, inCloud: () => false, placed: (m, set) => ({name: m.name, set}),
  settingsProblem: () => labels, onlyTimes: m => Boolean(m?.features?.alignment && !m.features.transcription), onCard: () => card, precisionOf: () => ({available: true}), labelsLive: () => card,
  labelsWhen: () => card ? "Speaker labels appear beside finished sentences." : "Speaker labels appear when the recording is finished.",
  diarizerKey: (m, id, device) => id + {"": ":q8_0", cpu: ":f32"}[device],
  sentDevice: take => take.device === "cpu" ? {device: "cpu"} : {},
  select: take => { S.transcription.on = take?.id; }, tick() {}, isCold() {}, drop: take => S.takes.splice(S.takes.indexOf(take), 1), keep: async (_, sound, reply, inputs) => { savedSound = sound; savedInputs = inputs; return saving(); }, inputsOf: async () => savedInputs, soundOf: async () => savedSound,
  drawBox: () => drawDrop(), drawDock() {}, manifest: async id => S.manifests[id], tagOf: () => "f32",
  api: async (_, {body, signal}) => { posted = body; sent.push(body.get("file")); const reply = await answer(signal); return {json: async () => reply, blob: async () => new Blob([JSON.stringify(reply)])}; },
  // A file whose length the page cannot read is sent as it is.
  Audio: class { set src(_) { queueMicrotask(() => this.onerror()); } },
});
const {useFiles, again, drawDrop, drawRecorder, FILES, saveMenu, unhold, record, cancelOpening, openMic, micOpen, precisionChosen, recordingNow, transcriptMatches, correct, form, hear, markerTools, paperHeading, paperLine, copyText, transcriptCommand, split} =
  await import("data:text/javascript," + encodeURIComponent(source + "\nexport {form, hear, markerTools, paperHeading, paperLine, split};"));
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
assert.equal(clear.disabled, true);
S.transcription.job = null;
drawDrop();
assert.equal(microphone.hidden, false);
assert.equal(clear.disabled, false);
assert.equal(S.takes.length, 3);
assert.equal(S.transcription.problem, null);

// A file dropped while its precision downloads starts once a downloaded precision is chosen (#1170).
{
  sent = [];
  S.files = [];
  downloaded = false;
  await useFiles([new File(["sound"], "late.wav")]);
  assert.deepEqual(S.files.map(file => file.name), ["late.wav"]);
  assert.equal(sent.length, 0);
  downloaded = true;
  precisionChosen();
  for (let wait = 0; wait < 200 && sent.length === 0; wait++) await new Promise(done => setTimeout(done, 5));
  assert.equal(sent.length, 1, "the waiting file did not start");
  assert.equal(S.takes.at(-1).voice, "late.wav");
  assert.deepEqual(S.files, []);
}
// A precision change is refused while a recording runs or opens (#1170): the recording keeps the precision it started with.
{
  assert.equal(recordingNow(), false);
  S.transcription.job = {doing: "Listening"};
  assert.equal(recordingNow(), true);
  S.transcription.job = {doing: "Transcribing"};
  assert.equal(recordingNow(), false, "a file being transcribed blocks the precision list");
  S.transcription.job = null;
  assert.equal(recordingNow(), false);
}

// Rapid corrections debounce per transcript. A deleted transcript must not be saved again.
{
  const timers = new Set(), writes = [], originals = {setTimeout, clearTimeout};
  globalThis.current = () => S.takes.find(t => t.id === S.transcription.on);
  globalThis.amend = (take, fields) => writes.push([take.id, fields.text]);
  globalThis.setTimeout = callback => { timers.add(callback); return callback; };
  globalThis.clearTimeout = callback => timers.delete(callback);
  const edit = (take, textContent) => { select(take); correct({dataset: {line: "0"}, textContent}); };
  const [a, b, c] = S.takes;
  try {
    edit(a, "draft");
    edit(a, "first");
    edit(b, "second");
    edit(c, "discard");
    drop(c);
    for (const save of timers) save();
    assert.deepEqual(writes, [[a.id, "first"], [b.id, "second"]]);
  } finally { Object.assign(globalThis, originals); }
}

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
assert.equal(posted.get("diarizer"), "nemotron-3-diarization:q8_0"); // the precision that is downloaded
assert.equal(posted.get("response_format"), "verbose_json");
assert.equal(posted.has("stream"), false);
// Only an explicit word selection uses per-word speakers in the live draft.
{
  const take = {model: "asr", set: {diarizer: "nemotron-3-diarization"}};
  const event = {type: "transcript.text.segment", text: " Yes, go.", speaker: "speaker_0", words: [
    {word: "Yes,", start: 0, end: .3, speaker: "speaker_0"},
    {word: "go.", start: .4, end: .7, speaker: "speaker_1"},
  ]};
  for (const mode of ["segment", "word"]) {
    take.set.timestamps = mode;
    S.transcription.job = {named: [], heard: "Yes, go. Still speaking"};
    hear(take, event);
    assert.equal(take.text, mode === "word"
      ? "speaker_0: Yes,\nspeaker_1: go.\nStill speaking"
      : "speaker_0: Yes, go.\nStill speaking");
  }
  S.transcription.job = {named: []};
  hear(take, {...event, words: [{...event.words[0], word: "Maybe"}, event.words[1]]});
  assert.equal(take.text, "Yes, go.");
  for (const text of ["orphan Yes, go.", "Yes, go. orphan"]) {
    S.transcription.job = {named: []};
    hear(take, {...event, text});
    assert.equal(take.text, text);
  }
  for (const [words, expected] of [
    [undefined, "speaker_0: Yes, go."],
    [[], "speaker_0: Yes, go."],
    [[{...event.words[0], start: undefined}, event.words[1]], "Yes, go."],
    [[event.words[0], {...event.words[1], end: .1}], "Yes, go."],
  ]) {
    S.transcription.job = {named: []};
    hear(take, {...event, words});
    assert.equal(take.text, expected);
  }
  S.transcription.job = {named: []};
  hear(take, {...event, text: "  (Yes,  go.) ", words: [{...event.words[0], word: "Yes,"}, event.words[1]]});
  assert.equal(take.text, "speaker_0: (Yes,\nspeaker_1: go.)");
  S.transcription.job = null;
}
// A device that has gone since: the commands name the precision that Automatic takes.
for (const [device, tag] of [["cpu", "f32"], ["cuda:7", "q8_0"], [undefined, "q8_0"]])
  assert.deepEqual(form({}, {device, set: settings}), [["diarizer", "nemotron-3-diarization:" + tag]]);
const labelled = S.takes[0];
assert.equal(labelled.text, "Hello again. Yes.");
assert.deepEqual(labelled.lines[0].words, [[0, .2, "Hello "], [.2, 1, "again."]]);
assert.equal(FILES.txt(labelled), "speaker_0: Hello again.\nspeaker_1: Yes.\n");
assert.equal(FILES.txt({lines: [{text: "First."}, {text: "Second.", para: true}]}), "First.\n\nSecond.\n");
assert.equal(FILES.txt({byWord: true, text: "First, then second.", lines: [{text: "First"}, {text: "second"}]}), "First, then second.\n");
{
  const take = {model: "asr", set: {}, lines: []};
  const segments = ["First.", "\nSecond.", "\n\nThird."].map((text, i) => ({text, start: i, end: i + 1}));
  const text = segments.map(segment => segment.text).join("");
  hear(take, {type: "transcript.text.done", text, segments});
  assert.deepEqual(take.lines.map(line => Boolean(line.para)), [false, false, true]);
  assert.match(paperLine(take.lines[1], 1, true, false), /^<li class="line-break"><button[^>]*data-at="1"/);
  assert.match(paperLine(take.lines[2], 2, true, false), /^<li class="para">/);
  const style = readFileSync(new URL("../../tools/multimodal/ui/style.css", import.meta.url), "utf8");
  assert.match(style, /#paper \.paragraphs\.reading li\.line-break::before,#paper \.paragraphs\.reading li\.para::before\{content:"";display:block\}/);
  assert.match(style, /#paper \.paragraphs\.reading li\.para::before\{margin-top:\.9em\}/);
  assert.equal(FILES.txt(take), text + "\n");
  const exported = JSON.parse(FILES.json(take));
  assert.equal(exported.text, text);
  assert.deepEqual(exported.segments, segments.map(segment => ({...segment, text: segment.text.trim()})));
}
assert.match(FILES.srt(labelled), /00:00:01,000 --> 00:00:02,000\nspeaker_1: Yes\./);
assert.match(FILES.vtt(labelled), /00:00:01.000 --> 00:00:02.000\nspeaker_1: Yes\./);
assert.equal(JSON.parse(FILES.json(labelled)).segments[0].speaker, "speaker_0");
// Who spoke when, as multimodal run writes it. The recording's name is one word in it.
assert.match(saveMenu(), /data-save="rttm"/);
assert.equal(FILES.rttm(labelled), "SPEAKER one 1 0.000 1.000 <NA> <NA> speaker_0 <NA> <NA>\nSPEAKER one 1 1.000 1.000 <NA> <NA> speaker_1 <NA> <NA>\n");
{
  const turns = {model: "nemotron-3-diarization", voice: "team meeting 2.wav", lines: [{start: .32, end: 4.8, text: "speaker_0"}, {start: 5, end: 6.25, text: "Ann Lee"}]};
  assert.equal(FILES.rttm(turns), "SPEAKER team_meeting_2 1 0.320 4.480 <NA> <NA> speaker_0 <NA> <NA>\nSPEAKER team_meeting_2 1 5.000 1.250 <NA> <NA> Ann_Lee <NA> <NA>\n");
  assert.match(FILES.rttm({...turns, mic: true}), /^SPEAKER recording 1 /);
}
// A recording where nobody speaks gets the same command as one with speakers: a diarization cannot be written as text.
{
  Object.assign(globalThis, {quote: text => text, said: (text, options) => [text, ...options], curl: () => "curl", location: {origin: ""}});
  const quiet = {key: "asr", model: "nemotron-3-diarization", voice: "one.wav", set: {}, lines: []}, turns = {params: {}, outputs: {default: "srt"}};
  for (const lines of [[], [{start: 0, end: 1, text: "speaker_0"}]]) {
    assert.match(transcriptCommand({...quiet, lines}, turns, "Command"), /-o transcript\.srt$/);
    assert.match(transcriptCommand({...quiet, lines}, turns, "API"), /-F response_format=verbose_json$/);
  }
  const words = {params: {}, outputs: {default: "txt"}};
  assert.match(transcriptCommand({...quiet, set: {diarization: true}}, words, "Command"), /-o transcript\.srt$/);
  assert.match(transcriptCommand({...quiet, set: {timestamps: "segment"}}, words, "Command"), /-o transcript\.srt$/);
  assert.match(transcriptCommand({...quiet, set: {timestamps: "none"}}, words, "Command"), /-o transcript\.txt$/);
  assert.match(transcriptCommand(quiet, words, "Command"), /-o transcript\.txt$/);
}
// Save offers what a model's catalog entry lists, for every model: `multimodal run` and the API give the same.
{
  const folder = new URL("../../models/catalog/", import.meta.url), one = globalThis.current;
  for (const file of readdirSync(folder)) {
    const m = JSON.parse(readFileSync(new URL(file, folder), "utf8")), {formats} = m.outputs;
    if (m.kind !== "transcription") continue;
    const take = {model: m.id, voice: "one.wav", format: "wav", set: {}, text: "a", lines: [{text: "a", ...formats.includes("srt") && {start: 0, end: 1}}]};
    S.manifests[m.id] = m;
    globalThis.current = () => take;
    const offered = [...saveMenu().matchAll(/data-save="(\w+)"/g)].map(([, kind]) => kind);
    assert.deepEqual(offered.sort(), [...new Set(formats.map(format => format.replace("verbose_", ""))), "sound"].sort(), m.id);
  }
  // Without times the JSON has the words and their language. Labels of sounds have scores, which only the reply has.
  const written = async (id, reply) => {
    reset();
    S.transcription.model = id;
    answer = () => reply;
    await useFiles([files[0]]);
    return [posted.get("response_format"), S.takes[0].whole, S.takes[0].lines, FILES.json(S.takes[0])];
  };
  const before = [settings, answer];
  settings = {};
  S.transcription.stream = false;
  assert.deepEqual(await written("qwen3-asr", {text: "Hallo.", effective: {detected_language: "de"}}),
    ["json", undefined, [{text: "Hallo."}], '{\n "text": "Hallo.",\n "language": "de"\n}\n']);
  const sounds = {text: "Speech (0.7)", segments: [{start: 0, end: 10, text: "Speech (0.7)", labels: [{label: "Speech", score: .7}]}]};
  assert.deepEqual((await written("ast-audioset", sounds)).slice(0, 3), ["verbose_json", true, [{text: "Speech (0.7)"}]]);
  [settings, answer] = before;
  S.transcription.model = "asr";
  globalThis.current = one;
}
// The words of a text that is given are timed one by one: the model refuses to time whole segments of it.
{
  Object.assign(globalThis, {quote: text => text, said: (text, options) => [text, ...options]});
  const take = {key: "asr", voice: "one.wav", set: {timestamps: "word", align_text: "Hello again."}, lines: [{start: 0, end: 1, text: "Hello again."}]};
  assert.equal(transcriptCommand(take, {params: {}}, "Command"), "multimodal run asr one.wav --set timestamps=word --set align_text=Hello again. -o transcript.verbose_json");
  assert.match(transcriptCommand({...take, set: {timestamps: "word"}}, {params: {}}, "Command"), /--set timestamps=segment -o transcript\.srt$/);
}

// A model that only times a given text: each word is a line with its own time and subtitle, and Text keeps the text.
{
  S.manifests.times = {id: "times", features: {alignment: "now"}, params: {}, outputs: {formats: ["json", "srt"]}};
  const take = {model: "times", set: {align_text: "Hello, again."}, lines: []};
  const words = [{word: "Hello", start: 0.32, end: 0.8}, {word: "again", start: 0.8, end: 0.8}];
  hear(take, {type: "transcript.text.done", text: "Hello, again.", words, segments: [{start: 0.32, end: 0.8, text: "Hello, again."}]});
  assert.equal(FILES.srt(take), "1\n00:00:00,320 --> 00:00:00,800\nHello\n\n2\n00:00:00,800 --> 00:00:01,000\nagain\n");
  assert.equal(FILES.txt(take), "Hello, again.\n");
  delete S.manifests.times;
}

reset();
S.transcription.stream = false;
settings = {};
await useFiles(files.slice(0, 1));
assert.equal(posted.has("diarizer"), false);
assert.equal(FILES.txt(S.takes[0]), "Hello again.\nYes.\n");
assert.doesNotMatch(saveMenu(), /rttm/);

// Recordings to compare go in one request, in the order chosen. One alone is not sent: it waits for the next.
{
  reset();
  settings = {similarity: true};
  drawDrop();
  assert.match(element.innerHTML, /Drop two or more recordings to compare/);
  answer = () => ({transcripts: [{file: "a", text: "[1]"}, {file: "b", text: "[1]", similarity: .74371}, {file: "c", text: "[1]", similarity: .5}]});
  await useFiles([files[0]]);
  assert.equal(sent.length, 0);
  assert.equal(S.transcription.problem, null);
  assert.match(element.innerHTML, /Choose a recording to compare with one\.wav/);
  Object.assign(globalThis, {meterOf: () => ({heights: [], count: 0}), measure() {}, squeeze: () => [], wavHeader: () => new Uint8Array(44), quote: text => text, said() {}, curl: () => "curl", location: {origin: ""}});
  await useFiles([files[1], files[2]]);
  assert.equal(S.transcription.problem, null);
  assert.equal(sent.length, 1);
  assert.deepEqual(posted.getAll("file").map(file => file.name), ["one.wav", "two.wav", "three.wav"]);
  assert.equal(posted.get("response_format"), "json");
  const [take] = S.takes;
  assert.equal(FILES.txt(take), "one.wav · two.wav: 0.744\none.wav · three.wav: 0.500\n");
  // The browser cannot decode these fixtures. Retry still sends each original file, not the empty preview.
  assert.equal(savedSound.size, 44);
  assert.equal(savedInputs.length, 3);
  await again(take);
  assert.deepEqual(posted.getAll("file").map(file => file.name), ["one.wav", "two.wav", "three.wav"]);
  assert.deepEqual(await Promise.all(posted.getAll("file").map(file => file.text())), ["sound", "sound", "sound"]);
  const old = split({compared: [{name: "old.wav", length: 1}]}, new Blob([new Uint8Array(46)]));
  assert.equal(old[0].name, "old.wav");
  assert.equal(old[0].size, 46);
  assert.match(paperHeading(take, false, false), /Speaker comparison/);
  assert.doesNotMatch(paperHeading(take, false, false), /1 speaker/);
  // The diarizer has eight names, and more voices than that share them.
  const talk = count => ({set: {diarizer: "nemotron-3-diarization"}, voice: "talk", done: true, lines: Array.from({length: count}, (_, i) => ({speaker: `speaker_${i}`, text: "Yes."}))});
  assert.match(paperHeading(talk(7), false, false), /<small>7 speakers<\/small>/);
  assert.match(paperHeading(talk(8), false, false), /8 speakers, the most that can be told apart\. Any other voice gets one of these names\./);
  const entry = {id: "wespeaker", params: {}};
  assert.equal(transcriptCommand(take, entry, "Command"),
    "multimodal run asr --in audio=one.wav --in audio=two.wav --in audio=three.wav --set similarity=true -o scores.json");
  assert.match(transcriptCommand(take, entry, "API"), /-F file=@one\.wav -F file=@two\.wav -F file=@three\.wav .*-F response_format=json$/);
  // After an error all of them wait. A wrong one is taken away, one more joins, and two or more are a new comparison.
  const names = () => [...waits.innerHTML.matchAll(/<span>(.*?)<\/span>/g)].map(([, name]) => name);
  assert.deepEqual([names(), waits.hidden], [[], true]);
  answer = () => { throw {message: "no speech in two.wav", hint: "Check the value of 'file'.", param: "file"}; };
  await useFiles(files);
  assert.deepEqual(S.transcription.problem, {message: "no speech in two.wav", hint: ""});
  assert.deepEqual([names(), waits.hidden], [["one.wav", "two.wav", "three.wav"], false]);
  assert.match(waits.innerHTML, /data-act="compare">Retry/);
  await useFiles([]);
  assert.equal(names().length, 3);
  unhold(1);
  assert.deepEqual([names(), S.transcription.problem], [["one.wav", "three.wav"], null]);
  answer = () => ({transcripts: [{file: "a", text: "[1]"}, {file: "b", text: "[1]", similarity: .5}]});
  const compared = async chosen => { sent = []; await useFiles(chosen); assert.equal(sent.length, 1); return posted.getAll("file").map(file => file.name); };
  assert.deepEqual(await compared([]), ["one.wav", "three.wav"]);
  assert.deepEqual(names(), []);
  const failed = async () => { const right = answer; answer = () => { throw {message: "no"}; }; await useFiles(files.slice(0, 2)); answer = right; };
  await failed();
  assert.deepEqual(await compared([files[2]]), ["one.wav", "two.wav", "three.wav"]);
  await failed();
  assert.deepEqual(await compared([files[2], files[0]]), ["three.wav", "one.wav"]);
  await useFiles([files[1]]);
  assert.deepEqual([names(), /data-act/.test(waits.innerHTML)], [["two.wav"], false]);
  unhold(0);
  assert.match(element.innerHTML, /Drop two or more recordings to compare/);
  // The waiting one was used up, and a model or a setting that does not compare sends each file by itself.
  settings = {};
  answer = () => ({text: "words"});
  reset();
  await useFiles(files.slice(0, 2));
  assert.equal(sent.length, 2);
}

// KittenASR Enhanced puts the markers on each segment, including in the last event of a stream.
reset();
{
  const text = "We can, we will!", enrich_text = "[Happy][Calm]We can, [Pause_long] we ((will))![/Calm][/Happy] [Chuckle]";
  const spoken = (word, emphasis = 0) => ({word, emotion: "Happy", delivery: "Calm", emphasis, "nv-event": null});
  const word_level_annotations = [spoken("We"), spoken("can"), {word: null, "nv-event": "pause_long"}, spoken("we"), spoken("will", 2), {word: null, "nv-event": "chuckle"}];
  const annotated = {text, start: 0, end: 3, enrich_text, word_level_annotations, accent: "american-english", reference_transcript: "request only"};
  answer = () => ({text, segments: [annotated]});
  await useFiles([files[0]]);
  const take = S.takes[0], line = take.lines[0], html = paperLine(line, 0, true, false);
  assert.deepEqual(line.word_level_annotations, word_level_annotations);
  assert.match(markerTools(), /Emotion-aware.*\n.*Clean text/);
  assert.match(paperHeading(take, true, false), />Accent · American English</);
  assert.equal(html.match(/Happy · Calm/g).length, 1); // the same tone continues past the pause
  assert.match(html, /aria-label="Long pause"/);
  assert.equal(html.match(/asr-styled/g).length, 2); // one underline on each side of the pause, not one for each word
  assert.match(html, /aria-label="Chuckle"/);
  assert.match(html, /<strong>will<\/strong><sup .*data-level="2"/);
  for (const tip of [/tone of the words/, /breaks in speech/, /sounds heard/, /emphasis from 1/]) assert.match(html, new RegExp(`data-tip="[^"]*${tip.source}`));
  assert.doesNotMatch(html, /tabindex/); // a long transcript has hundreds of markers
  assert.match(markerTools(), /tone of the words.*sounds heard.*breaks in speech.*emphasis from 1/);
  const named = paperLine({text: "a", word_level_annotations: [{word: null, "nv-event": '<b>"'}, {word: "a", emotion: '<i>"'}]}, 0, false, false);
  assert.match(named, /aria-label="&#60;b&#62;&#34;".*aria-label="&#60;i&#62;&#34;"/); // a name from the model stays text
  assert.match(paperHeading(take, true, false), /tabindex="0" data-tip="The accent heard/);
  assert.equal(html.split("<p ")[1].replace(/^[^>]*>/, "").replace(/<[^>]*>/g, ""), text);
  assert.doesNotMatch(paperLine(line, 0, true, true), /asr-mark/);
  assert.match(saveMenu(), /Text with emotion markers/);
  assert.match(saveMenu(), /Everything, with times and markers/);
  assert.equal(FILES.txt(take), text + "\n");
  assert.equal(FILES.markers(take), enrich_text + "\n");
  assert.equal(copyText(take), enrich_text); // the emotion-aware view is shown first
  assert.match(FILES.srt(take), /We can, we will!/);
  assert.doesNotMatch(FILES.vtt(take), /Happy|Calm|Chuckle/);
  assert.deepEqual(JSON.parse(FILES.json(take)).segments[0].word_level_annotations, word_level_annotations);
  assert.doesNotMatch(FILES.json(take), /reference_transcript|request only/);
  const streamed = {set: {}};
  assert.ok(hear(streamed, {type: "transcript.text.done", ...answer()}));
  assert.deepEqual(streamed.lines, take.lines);
  // A stale partial snapshot cannot replace the transcript or put a label on the wrong words.
  const mismatch = paperLine({...line, text: "Other words."}, 0, true, false);
  assert.match(mismatch, /Other words\./);
  assert.doesNotMatch(mismatch, /asr-mark/);
  correct({dataset: {line: "0"}, textContent: "Changed."});
  assert.deepEqual(line, {start: 0, end: 3, text: "Changed.", accent: "american-english"});
  assert.doesNotMatch(saveMenu(), /emotion markers/);
  assert.equal(FILES.markers(take), "Changed.\n");
  assert.equal(copyText(take), "Changed.");
}

// A file that is not sound is explained without the name of a request field.
reset();
{
  await useFiles([new File([], "empty.wav")]);
  assert.equal(sent.length, 0);
  assert.equal(S.transcription.problem.message, "This file is empty.");
  // Another kind of file is refused at once, alone or beside a recording, which goes on.
  const letter = new File(["Dear Ann"], "letter.txt", {type: "text/plain"});
  await useFiles([letter]);
  assert.equal(sent.length, 0);
  assert.equal(S.transcription.problem.message, "This is not an audio or video file.");
  answer = () => ({text: "words"});
  await useFiles([letter, files[0], new File([], "empty.wav")]);
  assert.equal(sent.length, 1);
  assert.deepEqual(S.transcription.problem, {message: "2 of 3 files were not transcribed.", hint: "letter.txt: This is not an audio or video file.\nempty.wav: This file is empty."});
  sent.length = 0;
  answer = () => { throw {code: "invalid_audio", message: "Not audio", hint: "Check the value of 'file'."}; };
  const before = S.takes.at(-1) ?? {id: 1};
  S.transcription.on = before.id;
  await useFiles([files[0]]);
  assert.equal(S.transcription.on, undefined); // the older transcript is not shown beside the error
  assert.deepEqual([S.transcription.problem.message, S.transcription.problem.hint], ["Not audio", "Choose an audio or video file."]);
  answer = () => ({text: "words"});
  S.transcription.problem = null;
}

// A saved setting that can no longer run is explained before uploading any file.
reset();
labels = {message: "Speaker labels are unavailable on this device."};
await useFiles(files);
assert.equal(sent.length, 0);
assert.equal(S.takes.length, 0);
assert.equal(S.transcription.problem, labels);
labels = undefined;
// Leaving Transcribe while browser permission is pending closes the stream without starting a hidden recording.
let resolveMic, rejectMic, finishModule, rejectModule, stopped = false, closed = false;
Object.defineProperty(globalThis, "navigator", {configurable: true, value: {mediaDevices: {
  getUserMedia: () => new Promise((resolve, reject) => { resolveMic = resolve; rejectMic = reject; }),
}}});
Object.assign(globalThis, {
  hush() {},
  location: {origin: "http://localhost", hash: "#transcribe"},
  AudioContext: class {
    audioWorklet = {addModule: () => new Promise((resolve, reject) => { finishModule = resolve; rejectModule = reject; })};
    createMediaStreamSource() { return {connect() {}}; }
    close() { closed = true; }
  },
  AudioWorkletNode: class { port = {}; },
});
S.page = "transcribe"; S.kind = "transcription"; S.transcription.job = null;
// A hung module needs neither a grant nor a timeout to release its context and the global lock.
{
  const stalled = record(), lateModule = finishModule;
  element.removeAttribute = () => {};
  drawRecorder(S.manifests.asr, false);
  assert.match(element.innerHTML, /data-act="cancel-record"[^>]*>Cancel/);
  assert.ok(micOpen() && microphone.hidden && clear.disabled);
  cancelOpening();
  assert.ok(closed && !micOpen());
  await stalled;
  const next = record(), lateFailure = rejectModule;
  lateModule();
  await new Promise(setImmediate);
  assert.equal(resolveMic, undefined);
  assert.ok(micOpen());
  cancelOpening();
  await next;
  lateFailure(Error("late worklet error"));
  await new Promise(setImmediate);
  assert.equal(S.transcription.problem, null);
  assert.equal(S.takes.length, 0);
  closed = false;
}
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

// A grant can arrive in the same turn as navigation, before the hashchange handler runs.
const navigating = record();
finishModule();
await Promise.resolve();
location.hash = "#create";
resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
await navigating;
assert.ok(stopped && closed && !micOpen());
assert.equal(S.transcription.job, null);
location.hash = "#transcribe";
stopped = closed = false;

// A new ASR choice cancels the pending permission before its manifest arrives.
{
  const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
  const start = app.indexOf("async function choose("), end = app.indexOf("\n}", start);
  assert.ok(start >= 0 && end > start);
  let finishManifest;
  const choose = runInNewContext(app.slice(start, end + 2) + "\nchoose", {
    S: {...S, models: new Map([["other", {kind: "transcription"}]])}, cancelOpening, drawBox,
    otherDevice() {}, manifest: () => new Promise(resolve => { finishManifest = resolve; }),
    findVoices() {}, PICTURES: {}, store: {set() {}},
  });
  const waiting = record();
  finishModule();
  await Promise.resolve();
  const picking = choose("other");
  assert.ok(finishManifest && closed && !micOpen());
  assert.equal(S.transcription.model, "asr");
  resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
  await waiting;
  await new Promise(setImmediate);
  assert.ok(stopped && !S.transcription.job);
  finishManifest({});
  await picking;
  assert.equal(S.transcription.model, "other");
  S.transcription.model = "asr";
  stopped = closed = false;

  // Ctrl+K waits for a model or saved device before it changes the page.
  const useStart = app.indexOf("const pageOf ="), useEnd = app.indexOf("let places =", useStart);
  const restoreStart = app.indexOf("async function restore("), restoreEnd = app.indexOf("\n}", restoreStart);
  assert.ok(useStart >= 0 && useEnd > useStart && restoreStart >= 0 && restoreEnd > restoreStart);
  let finish;
  const delay = () => new Promise(resolve => { finish = resolve; });
  const {use, restore} = runInNewContext(app.slice(useStart, useEnd) + app.slice(restoreStart, restoreEnd + 2) + "\n({use, restore})", {
    S: {...S, models: new Map([["voice", {kind: "speech"}], ["picture", {kind: "image"}]]), picked: {}, values: {}},
    PAGES: {create: ["Speech", "speech"]}, location: {}, drawBox, cancelOpening, micOpen,
    where() {}, choose() {}, pickModel: delay, useDevice: delay,
  });
  for (const navigate of [() => use("voice"), () => restore({model: "picture", kind: "image", key: "picture:f32", values: {}}, true)]) {
    finish = undefined;
    const pending = record();
    finishModule();
    await Promise.resolve();
    const moving = navigate();
    assert.ok(finish && closed && !micOpen());
    resolveMic({getTracks: () => [{stop() { stopped = true; }}]});
    await pending;
    await new Promise(setImmediate);
    assert.ok(stopped && !S.transcription.job);
    finish();
    await moving;
    stopped = closed = false;
  }
}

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

// Cancel pending permission twice. Neither a late grant nor a late rejection may touch the next start.
S.page = "transcribe"; S.kind = "transcription";
const granting = record();
finishModule();
await Promise.resolve();
const lateGrant = resolveMic;
cancelOpening();
await granting;
const denying = record();
finishModule();
await Promise.resolve();
const lateDenial = rejectMic;
cancelOpening();
await denying;
closed = false;
const replacement = record();
let lateStops = 0;
lateGrant({getTracks: () => [{stop() { lateStops++; }}]});
lateDenial(new DOMException("late denial", "NotAllowedError"));
await new Promise(setImmediate);
assert.equal(lateStops, 1);
assert.ok(micOpen() && !closed && S.transcription.opening);
assert.equal(S.transcription.job, null);
assert.equal(S.transcription.problem, null);
cancelOpening();
await replacement;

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
assert.equal(S.transcription.job.afterStop, true);
S.transcription.job.stop.abort();
await recording;
assert.equal(micOpen(), false);
assert.ok(stopped && closed);
assert.equal(sent.length, 1);
assert.equal(sent[0].size, 44 + 3200);
assert.equal(S.takes[0].text, "recorded");
assert.equal(S.transcription.job, null);

// A live session leaves out silence, as `multimodal listen` does, and so does the command of its result. A person who
// turned that off, or a model without the setting, keeps what was chosen, and so does one who set the threshold only.
// Words to align need the whole recording: the server refuses them together with this.
const found = {vad: {}, vad_threshold: {}};
for (const [params, values, vad, limit] of [[found, {}, true], [found, {asr: {vad: false, vad_threshold: "0.3"}}, false],
  [found, {asr: {vad_threshold: "0.3"}}, true, 0.3], [found, {asr: {vad_threshold: ""}}, true], [found, {asr: {align_text: ""}}, true],
  [found, {asr: {align_text: "Hello."}}, undefined], [{}, {}, undefined]]) {
  let opened;
  S.manifests.asr.params = params;
  S.values = values;
  reset();
  globalThis.WebSocket = class {
    constructor() { opened = this; this.readyState = 1; this.sent = []; setImmediate(() => this.onopen()); }
    send(piece) {
      this.sent.push(piece);
      if (String(piece).includes("input_audio.done")) this.onmessage({data: JSON.stringify({type: "transcript.text.done", text: ""})});
    }
    close() {}
  };
  navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [{stop() {}}]});
  const live = record();
  for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
  const {session} = JSON.parse(opened.sent[0]);
  assert.deepEqual([session.vad, session.vad_threshold], [vad, limit]);
  S.transcription.job.stop.abort();
  await live;
  assert.equal(S.takes[0].set.vad, vad);
  assert.deepEqual([S.takes[0].text, S.takes[0].mic, S.takes[0].format], ["", true, "wav"]);
}
// With paragraph breaks the whole recording is sent after Stop, without the `vad` that only the page added.
for (const [on, values, vad] of [[true, {}, undefined], [true, {asr: {vad: true}}, "true"], [false, {}, undefined]]) {
  let opened;
  S.manifests.asr.params = found;
  S.values = values;
  settings = on ? {paragraphs: true} : {};
  posted = undefined;
  reset();
  globalThis.WebSocket = class {
    constructor() { opened = this; this.readyState = 1; this.sent = []; setImmediate(() => this.onopen()); }
    send(piece) {
      this.sent.push(piece);
      if (String(piece).includes("input_audio.done")) this.onmessage({data: JSON.stringify({type: "transcript.text.done", text: "live words"})});
    }
    close() {}
  };
  const live = record();
  for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
  assert.equal(JSON.parse(opened.sent[0]).session.vad, true);
  S.transcription.job.stop.abort();
  await live;
  assert.equal(S.takes[0].text, on ? "recorded" : "live words");
  assert.equal(posted?.get("paragraphs"), on ? "true" : undefined);
  assert.equal(posted?.get("vad") ?? undefined, vad);
}
settings = {};
S.manifests.asr.params = {};
S.values = {};

const tellsOf = m => { drawRecorder(m, false); return help.textContent; }; // what the page says beside the microphone
// The page promises what the catalog says of a model: words while a person speaks, or after each pause. Without pauses,
// the second kind has nothing to show before the end.
{
  const tells = (live, vad) => {
    S.manifests.asr.features = {live_microphone: live};
    S.values = vad === undefined ? {} : {asr: {vad}};
    return tellsOf(S.manifests.asr);
  };
  S.transcription.stream = true;
  assert.match(tells("now"), /as you speak/);
  assert.match(tells("now", false), /as you speak/);
  assert.match(tells("partial"), /after each pause/);
  assert.match(tells("partial", false), /starts when you stop/);
  assert.match(tells(undefined), /starts when you stop/);
  settings = {diarizer: "nemotron-3-diarization"};
  assert.equal(tells("partial"), "Click the mic to see words after each pause, or every 10 to 20 seconds without one. Speaker labels appear when the recording is finished.");
  settings = {};
  S.transcription.job = {doing: "Listening"};
  assert.match(tells("partial"), /after each pause, or every 10 to 20 seconds without one\. Click Stop/);
  assert.equal(tells("now"), "Click Stop to finish.");
  S.transcription.job = null;
  S.manifests.asr.features = {live_microphone: "now"};
  S.values = {};
}
// A diarizer shows who speaks while the microphone is on, and nothing is uploaded after Stop. Its turns come in the
// order in which they end.
{
  const id = "nemotron-3-diarization", model = S.transcription.model;
  S.manifests[id] = JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
  S.transcription.model = id;
  settings = {frame_probabilities: true};
  let opened, drafts = [];
  globalThis.WebSocket = class {
    constructor() { opened = this; this.readyState = 1; this.sent = []; setImmediate(() => this.onopen()); }
    say(type, more) { this.onmessage({data: JSON.stringify({type: "transcript.text." + type, ...more})}); drafts.push(S.takes[0].text); }
    send(piece) {
      this.sent.push(piece);
      if (String(piece).includes("input_audio.done")) this.say("done", {text: "speaker_1 speaker_0", effective: {audio_duration_s: 4}, segments: [
        {start: 2, end: 2.5, text: "speaker_1", speaker: "speaker_1"}, {start: 0, end: 4, text: "speaker_0", speaker: "speaker_0"}], frame_probabilities: [[0, 1], [0, 1]]});
    }
    close() {}
  };
  reset();
  assert.equal(tellsOf(S.manifests[id]), "Click the mic to see who is speaking.");
  const live = record();
  for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
  const {session} = JSON.parse(opened.sent[0]);
  assert.deepEqual([session.vad, session.timestamp_granularities], [undefined, ["segment"]]);
  opened.say("segment.partial", {start: 0, end: 1, speaker: "speaker_0"});
  opened.say("segment.partial", {start: 0, end: 2.2, speaker: "speaker_0"});
  opened.say("segment", {start: 2, end: 2.5, speaker: "speaker_1", text: "speaker_1"});
  S.transcription.job.stop.abort();
  await live;
  assert.deepEqual(drafts.slice(0, 3), ["0 – 1  speaker_0", "0 – 2.2  speaker_0", "0 – 2.2  speaker_0\n2 – 2.5  speaker_1"]);
  assert.equal(sent.length, 0);
  const [take] = S.takes;
  assert.deepEqual(take.lines.map(({start, text}) => [start, text]), [[0, "speaker_0"], [2, "speaker_1"]]);
  assert.deepEqual([take.voice, take.whole, take.numbers], ["Recording", true, {chances: [2, 2000]}]);
  assert.match(FILES.rttm(take), /^SPEAKER recording 1 0\.000 4\.000 <NA> <NA> speaker_0 <NA> <NA>\n/);
  assert.match(saveMenu(), /Everything the model returned/);
  // A graphics card is quick enough to hear the whole recording once more after Stop. Those turns are the better ones.
  reset();
  card = true;
  answer = () => ({text: "speaker_1", duration: 1, segments: [{start: 0, end: 1, text: "speaker_1", speaker: "speaker_1"}]});
  const again = record();
  for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
  opened.say("segment.partial", {start: 0, end: 1, speaker: "speaker_0"});
  S.transcription.job.stop.abort();
  await again;
  card = false;
  assert.ok(!opened.sent.some(piece => String(piece).includes("input_audio.done")));
  assert.deepEqual([sent.length, posted.get("response_format"), posted.get("frame_probabilities")], [1, "verbose_json", "true"]);
  assert.deepEqual([S.takes[0].text, S.takes[0].whole, S.takes[0].lines.map(line => line.text)], ["speaker_1", true, ["speaker_1"]]);
  // A file still goes whole, with the reply that has all of the model's numbers.
  reset();
  answer = () => ({text: "speaker_0", duration: 1, segments: [{start: 0, end: 1, text: "speaker_0", speaker: "speaker_0"}]});
  await useFiles([files[0]]);
  assert.deepEqual([posted.get("response_format"), posted.has("stream")], ["verbose_json", false]);
  S.transcription.model = model;
  settings = {};
  answer = () => ({text: "words"});
}

// With speaker labels the words come as they are spoken, and the whole recording is sent after Stop for its speakers.
{
  let opened, draft, closed = 0;
  globalThis.WebSocket = class {
    constructor() { opened = this; this.readyState = 1; this.sent = []; setImmediate(() => this.onopen()); }
    send(piece) {
      this.sent.push(piece);
      if (piece === '{"type":"input_audio.done"}') this.onmessage({data: JSON.stringify({type: "transcript.text.done", text: "Hello. Yes. And now.", segments: [{text: "Hello. Yes. And now.", start: 0, end: 3}]})});
    }
    close() { closed++; this.onclose(); }
  };
  settings = {diarizer: "nemotron-3-diarization"};
  answer = () => ({text: "Hello. Yes.", segments: [{text: "Hello.", start: 0, end: 1, speaker: "speaker_0"}, {text: "Yes.", start: 1, end: 2, speaker: "speaker_1"}]});
  reset();
  assert.equal(tellsOf(S.manifests.asr), "Click the mic to see words as you speak. Speaker labels appear when the recording is finished.");
  const live = record();
  for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
  assert.equal(JSON.parse(opened.sent[0]).session.diarizer, undefined); // a live session cannot take it
  opened.onmessage({data: JSON.stringify({type: "transcript.text.delta", delta: "Hello. Yes."})});
  opened.onmessage({data: JSON.stringify({type: "transcript.text.segment", text: "Hello.", start: 0, end: 1})}); // no line of its own
  draft = S.takes[0].text;
  S.transcription.job.stop.abort();
  await live;
  assert.deepEqual([draft, closed, sent.length, posted.get("diarizer")], ["Hello. Yes.", 1, 1, "nemotron-3-diarization:q8_0"]);
  assert.equal(FILES.txt(S.takes[0]), "speaker_0: Hello.\nspeaker_1: Yes.\n");

  // On a graphics card a finished sentence gets its speaker during the talk. The words after it have none yet.
  card = true;
  const whole = answer, notes = [];
  globalThis.note = text => notes.push(text);
  for (const [unavailable, full] of [[false], [true], [true, true]]) {
    reset();
    answer = full ? () => { throw {message: "could not load"}; } : whole;
    assert.equal(tellsOf(S.manifests.asr), "Click the mic to see words as you speak. Speaker labels appear beside finished sentences.");
    const named = record(), says = (type, more) => opened.onmessage({data: JSON.stringify({type: `transcript.text.${type}`, ...more})});
    for (let i = 0; i < 5; i++) { await new Promise(resolve => setImmediate(resolve)); finishModule(); }
    assert.equal(JSON.parse(opened.sent[0]).session.diarizer, "nemotron-3-diarization:q8_0");
    // Others use the model: the page says so until the session goes on.
    opened.onmessage({data: JSON.stringify({type: "session.waiting", message: "The model is busy."})});
    assert.equal(tellsOf({...S.manifests.asr, features: {live_microphone: "partial"}}), "The model is busy. Your words appear as soon as it is free. Click Stop to finish.");
    opened.onmessage({data: JSON.stringify({type: "session.updated"})});
    if (unavailable) opened.onmessage({data: JSON.stringify({type: "speakers.unavailable", error: {message: "not enough free memory for x beside y"}})});
    const why = unavailable ? "Not enough memory to show speakers live, so they appear when the recording is finished. " : "";
    assert.equal(tellsOf(S.manifests.asr), why + "Click Stop to finish.");
    assert.equal(tellsOf({...S.manifests.asr, features: {live_microphone: "partial"}}), why + "Words appear after each pause, or every 10 to 20 seconds without one. Click Stop to finish.");
    says("delta", {delta: " Hello."});
    says("delta", {delta: " Yes. And"});
    const before = S.takes[0].text;
    says("segment", {text: "Hello.", start: 0, end: 1, ...!unavailable && {speaker: "speaker_0"}});
    const [first, name] = [S.takes[0].text, unavailable ? "" : "speaker_0: "];
    says("segment", {text: " Yes. ", start: 1, end: 2, ...!unavailable && {speaker: "speaker_1"}});
    says("delta", {delta: " now"});
    assert.deepEqual([before, first, S.takes[0].text], ["Hello. Yes. And", `${name}Hello.\nYes. And`, `${name}Hello.\n${name.replace("0", "1")}Yes.\nAnd now`]);
    if (!unavailable) for (let i = 2; i < 8; i++) {
      assert.equal(tellsOf(S.manifests.asr), "Click Stop to finish.");
      says("segment", {text: "Yes.", start: i, end: i + 1, speaker: `speaker_${i}`});
    }
    assert.equal(tellsOf(S.manifests.asr), (why || "8 speakers, the most that can be told apart. Any other voice gets one of these names. ") + "Click Stop to finish.");
    S.transcription.job.stop.abort();
    await named;
    // The whole recording has the last word. If there is still no memory for its speakers, the words stay.
    assert.deepEqual([sent.length, posted.get("diarizer"), S.takes[0].failed], [1, "nemotron-3-diarization:q8_0", undefined]);
    assert.equal(FILES.txt(S.takes[0]), full ? "Hello. Yes. And now.\n" : "speaker_0: Hello.\nspeaker_1: Yes.\n");
    assert.deepEqual(notes, full ? ["Speaker labels are unavailable on this device."] : []);
  }
  card = false;
  settings = {};
  answer = () => ({text: "words"});
}

// Speaker embeddings come with the turns, on each speaker's first one: the turns stay. A reply with an embedding and no
// speaker is the numbers alone.
{
  const id = "pyannote-community-1", model = S.transcription.model;
  S.manifests[id] = JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
  S.transcription.model = id;
  settings = {speaker_embeddings: true};
  const turn = (start, end, speaker, embedding) => ({start, end, text: speaker, speaker, ...embedding && {embedding}});
  reset();
  answer = () => ({text: "speaker_0 speaker_1 speaker_0", duration: 3,
    segments: [turn(0, 1, "speaker_0", [1, 0]), turn(1, 2, "speaker_1", [0, 1]), turn(2, 3, "speaker_0")]});
  await useFiles([files[0]]);
  assert.equal(posted.get("response_format"), "verbose_json");
  const [turns] = S.takes;
  assert.equal(turns.numbers, undefined);
  assert.deepEqual(turns.lines.map(line => line.text), ["speaker_0", "speaker_1", "speaker_0"]);
  assert.equal(FILES.rttm(turns).split("\n").length, 4);
  reset();
  answer = () => ({text: "[1,0]", duration: 3, segments: [{start: 0, end: 3, text: "[1,0]", embedding: [1, 0]}]});
  await useFiles([files[0]]);
  assert.deepEqual([S.takes[0].numbers, S.takes[0].lines, S.takes[0].text], [{embedding: 2}, [], ""]);
  S.transcription.model = model;
  settings = {};
  answer = () => ({text: "words"});
}

// A microphone that requires the browser's rate must still supply tenths of a second at the model rate.
for (const [native, rate] of [[48000, 16000], [44100, 16000], [48000, 24000], [44100, 24000]]) {
  let requests = 0, closes = 0, stops = 0, captured, disconnect = false, stall = false, finishNative;
  const track = {stop() { stops++; }};
  navigator.mediaDevices.getUserMedia = async () => { requests++; return {getTracks: () => [track]}; };
  globalThis.AudioContext = class {
    constructor(options) { this.sampleRate = options?.sampleRate ?? native; }
    audioWorklet = {addModule: async () => {
      if (this.sampleRate !== native) return;
      if (disconnect) track.readyState = "ended";
      if (stall) await new Promise(resolve => { finishNative = resolve; });
    }};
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

  // Cancel while Firefox's second worklet is still loading with a granted microphone.
  if (rate === 16000) {
    track.readyState = "live";
    disconnect = false;
    stall = true;
    const starting = record();
    await new Promise(setImmediate);
    assert.ok(finishNative && micOpen());
    cancelOpening();
    assert.ok(!micOpen());
    assert.equal(stops, 3);
    assert.equal(closes, 6);
    await starting;
    finishNative();
    await new Promise(setImmediate);
    assert.equal(stops, 3);
    assert.equal(closes, 6);
    assert.equal(S.transcription.job, null);
  }
}
