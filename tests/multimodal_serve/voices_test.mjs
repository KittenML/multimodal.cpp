// Rename, export and import of a saved voice (tools/multimodal/ui/voices.js), against a stand-in for the server's routes.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync} from "node:fs";
import {englishSource} from "./english_test.mjs";

const ui = new URL("../../tools/multimodal/ui/", import.meta.url);
const source = readFileSync(new URL("voices.js", ui), "utf8").replace(/^import .*$/gm, "");
const app = readFileSync(new URL("app.js", ui), "utf8");

const sound = Uint8Array.from([82, 73, 70, 70, 0, 255, 128, 7]), words = "First line.\nZwei: „über“.";
const saved = new Map(), calls = [], downloads = [], notes = [];
let breaks = "";
async function api(path, options = {}) {
  const method = options.body ? "POST" : options.method ?? "GET", [, name, audio] = /^\/v1\/audio\/voices(?:\/([^/?]+))?(\/audio)?/.exec(path);
  calls.push(method);
  if (method === breaks) throw {message: `${method} failed`, hint: ""};
  if (method === "POST") {
    const next = options.body.get("name");
    if (saved.has(next)) throw {message: `a voice named '${next}' exists`, hint: "choose another name, or delete it first"};
    saved.set(next, {text: await options.body.get("text").text(), bytes: new Uint8Array(await options.body.get("audio_sample").arrayBuffer())});
  } else if (method === "DELETE") saved.delete(decodeURIComponent(name));
  else if (audio) return {blob: async () => new Blob([saved.get(decodeURIComponent(name)).bytes])};
  return {json: async () => name ? {text: saved.get(decodeURIComponent(name)).text} : {voices: [...saved.keys()].map(id => ({id, saved: true}))}};
}

const presets = [{values: {voice: "Anna"}}, {values: {voice: "Bea"}}], store = {set: (_, text) => presets.splice(0, 9, ...JSON.parse(text))};
const S = {values: {}, saved: ["Anna"], ref: null, refText: "", takes: [], page: "create", speech: {model: "qwen"}, manifests: {qwen: {id: "qwen", params: {}, inputs: {}}}, transcription: {model: "asr"}};
// The browser's stored results: what renameVoice reads and writes, with another tab's changes in it.
const db = new Map(), plain = name => name.normalize().trim().toLowerCase(); // as cast.js compares names
const records = async (mode, work) => {
  work({getAll: () => { const request = {}; queueMicrotask(() => request.onsuccess({target: {result: structuredClone([...db.values()])}})); return request; },
    put: take => db.set(take.id, structuredClone(take))});
  await new Promise(setImmediate);
};
const amend = (take, fields) => db.has(take.id) && db.set(take.id, {...db.get(take.id), ...structuredClone(fields)});
const renameVoice = new Function("S", "store", "presets", "records", "amend", "drawTake", "select", "plain", app.slice(app.search(/(async )?function renameVoice/), app.indexOf("const LABEL")) + "return renameVoice")(
  S, store, () => structuredClone(presets), records, amend, () => {}, () => {}, plain);
const field = {value: "", focus() {}, select() {}, scrollIntoView() {}};
globalThis.Audio = class { paused = true; pause() {} };
globalThis.document = {getElementById: () => null};
Object.assign(globalThis, {
  S, TONES: 8, WORDLESS: [], api, renameVoice, problem: () => "", $: () => field, esc: String, icon: () => "", glyph: () => "", letters: () => 0, keyOf: id => id, isRefText: () => false, copyTags: m => m.inputs.ref_audio?.precisions, voices: () => [], builtIn: (m, name) => !!m.params.voice?.values.includes(name),
  refRole: () => "ref_audio", refRequired: () => true, drawBox() {}, note: text => notes.push(text), micOpen: () => false, microphoneChoice: () => "", ready: () => false, list: () => [],
  base64: bytes => Buffer.from(bytes).toString("base64"), download: (blob, name, type) => downloads.push({blob, name: `${name}.${type}`}),
  decode: async file => { if (!(await file.arrayBuffer()).byteLength) throw Error("empty"); return {seconds: 6}; },
});
const {drawCopy, useRecording, useVoices, stopMic} = await import("data:text/javascript," + encodeURIComponent(source));
const m = S.manifests.qwen, act = name => useVoices(name, m), turn = () => new Promise(setImmediate);
const reset = () => { saved.clear(); saved.set("Anna", {text: words, bytes: sound}); S.saved = ["Anna"]; S.values = {qwen: {voice: "Anna"}}; S.speech.problem = null; calls.length = 0; breaks = ""; };

// A recording held for a model that copies voices does not name the voice of one that has its own.
const label = new Function("S", "refRole", "copied", "value", "voiceName", "refRequired", app.match(/^const voiceLabel = .*$/m)[0] + " return voiceLabel;")(
  {ref: {name: "me.wav"}}, m => m.copies ? "ref_audio" : undefined, () => "", () => "af_heart", () => ["Heart"], () => false);
assert.equal(label({copies: true}), "Your recording");
assert.equal(label({copies: false}), "Heart");

// 0.1.7 kept Kokoro's language beside the voice, as it was typed. It becomes the first voice that speaks it.
const between = (from, to) => app.slice(app.indexOf(from), app.indexOf(to, app.indexOf(from))), kept = {values: {}, models: new Map()};
const kokoro = JSON.parse(readFileSync(new URL("../../models/catalog/kokoro.json", import.meta.url), "utf8"));
const tidied = (values, tag = "f32", m = kokoro) => {
  kept.values = structuredClone({[m.id]: values});
  new Function("S", "refRole", "tagOf", "inCloud", between("function tidy(", "// Settings saved under a name") + between("const REGION = ", "const label = ")
    + between("const partsOf = ", "// Settings that have one possible value")
    + between("const onDevice = ", "const usesSetting = ") + between("const JAPANESE = ", '// "partial"') + "return tidy;")(kept, () => undefined, () => tag, () => false)(m);
  return kept.values[m.id];
};
assert.deepEqual(tidied(JSON.parse('{"kokoro":{"language":"es"}}').kokoro), {voice: "ef_dora"});
for (const [voice, language, now, tag] of [
  ["af_heart", "fr-fr", "ff_siwis"], ["af_heart", " PT-BR ", "pf_dora"], ["af_heart", "pt", "pf_dora"], ["af_heart", "I", "if_sara"], ["em_alex", "es", "em_alex"],
  ["bf_emma", "en", "bf_emma"], ["ef_dora", "en", "af_heart"], ["af_heart", "en-GB", "bf_alice"], ["bf_emma", "en-us", "af_heart"],
  ["af_heart", "ja", "af_heart"], ["af_heart", "ja", "jf_alpha", "f32-multilingual"], ["am_adam", "de", "am_adam"], // 0.1.7 refused German
]) assert.deepEqual(tidied({voice, language, speed: 1.2}, tag), {voice: now, speed: 1.2}, `${voice} with ${language}`);
assert.deepEqual(tidied({speed: 1.2}), {speed: 1.2});
assert.deepEqual(tidied({language: "es"}, "f32", {id: "omnivoice", params: {language: {type: "string"}}}), {language: "es"}); // a setting of its own

// The chosen voice offers all three.
reset();
for (const action of ["ask-name", "export", "download"]) assert.match(drawCopy(m), new RegExp(`data-voices="${action}"`));

// Export, then import on a computer without the voice: the name, the words and the recording come back unchanged.
await act("export");
assert.equal(downloads[0].name, "Anna.voice.json");
const file = new File([await downloads[0].blob.text()], "anna.voice.json");
saved.clear(); S.saved = []; S.values = {};
await useRecording(file);
assert.equal(S.ref.title, "Anna");
assert.equal(S.refText, words);
assert.equal(S.ref.listening, undefined, "the words are not guessed again");
act("save");
while (!notes.includes("Anna is saved.")) await turn();
assert.deepEqual(saved.get("Anna"), {text: words, bytes: sound});

// Importing over a voice of that name replaces nothing, and the recording stays to be saved under another name.
saved.set("Anna", {text: "mine", bytes: sound});
await useRecording(file);
act("save");
while (!S.speech.problem) await turn();
assert.equal(saved.get("Anna").text, "mine");
assert.equal(S.ref.saving, false);

// Where one precision copies voices, a voice to copy chooses it, for as long as it is chosen, and a built-in voice goes back.
{
  const {cast, plain} = await import("data:text/javascript," + encodeURIComponent(englishSource("cast")));
  const kitten = {id: "kitten", params: {voice: {values: ["Bruno"]}}, inputs: {ref_audio: {precisions: ["q8_0"], max_seconds: 30}}, precisions: {q8_0: {voices: ["Bruno", "Claire"]}, ternary: {voices: ["Bruno", "Claire"]}}};
  const page = {kind: "speech", model: "kitten", ref: null, saved: ["Anna"], values: {kitten: {}}, picked: {}, manifests: {kitten},
    models: new Map([["kitten", {default_precision: "ternary", pulled_precisions: ["ternary"], precisions: ["q8_0", "ternary"].map(id => ({id, available: true}))}]])};
  const text = {value: ""}, copies = m => page.ref ? "" : page.saved.find(name => name === page.values[m.id].voice) ?? "";
  const {tagOf, copyKey} = new Function("S", "refRole", "copied", "cast", "plain", "box", app.slice(app.indexOf("const has ="), app.indexOf("// The hardware: what the server chose")) + "return {tagOf, copyKey}")(
    page, () => "ref_audio", copies, cast, plain, text);
  assert.equal(tagOf("kitten"), "ternary");
  page.values.kitten.voice = "Anna";
  assert.equal(tagOf("kitten"), "q8_0", "a saved voice");
  page.values.kitten.voice = "Claire";
  assert.equal(tagOf("kitten"), "ternary", "a built-in voice");
  text.value = "Bruno: Hello.\nAnna: Good morning.";
  assert.equal(tagOf("kitten"), "q8_0", "a line of the text names a saved voice");
  text.value = "";
  page.ref = {name: "me.wav"}; page.picked.kitten = "ternary";
  assert.equal(tagOf("kitten"), "q8_0", "a recording");
  assert.equal(copyKey(kitten, "kitten:ternary"), "kitten:q8_0", "one line of an older result");
  assert.equal(copyKey({...kitten, inputs: {ref_audio: {}}}, "kitten:ternary"), "kitten:ternary");
}
// A recording longer than the model takes is refused before it is sent.
{
  const longest = new Function("refRole", source.match(/^const longest = .*$/m)[0] + "\nreturn longest")(() => "ref_audio");
  assert.equal(longest({inputs: {ref_audio: {max_seconds: 30}}}), 30);
  assert.equal(longest({inputs: {ref_audio: {}}}), 60);
}

// Files that are not an exported voice are refused.
const good = JSON.parse(await file.text());
for (const bad of ["", "{", "null", "[]", JSON.stringify({...good, format: "other"}), JSON.stringify({...good, text: 1}), JSON.stringify({...good, audio: "%"}), JSON.stringify({...good, audio: ""})]) {
  S.ref = null; S.speech.problem = null;
  await useRecording(new File([bad], "x.json"));
  assert.ok(S.speech.problem, bad);
  assert.equal(S.ref, null, bad);
}
S.ref = null; S.refText = "";

// Rename: the copy is made before the old one is deleted, and the settings follow.
reset();
field.value = " Grandma ";
await act("rename");
assert.deepEqual([...saved], [["Grandma", {text: words, bytes: sound}]]);
assert.deepEqual(calls.filter(method => method !== "GET"), ["POST", "DELETE"]);
assert.equal(S.values.qwen.voice, "Grandma");
assert.deepEqual(presets.map(p => p.values.voice), ["Grandma", "Bea"]);

// A name that is taken, or a failed request before the copy is made, leaves the voice as it was.
for (const [wrong, to] of [["", "Bea"], ["POST", "Cleo"], ["GET", "Cleo"]]) {
  reset(); saved.set("Bea", {text: "b", bytes: sound}); breaks = wrong; field.value = to;
  await act("rename");
  assert.equal(saved.get("Anna").text, words);
  assert.ok(!calls.includes("DELETE"));
  assert.equal(S.speech.problem.hint, "Anna is unchanged.");
  assert.equal(S.values.qwen.voice, "Anna");
}

// When the old name cannot be deleted, both stay.
reset(); breaks = "DELETE"; field.value = "Cleo";
await act("rename");
assert.deepEqual([...saved.keys()], ["Anna", "Cleo"]);
assert.match(S.speech.problem.message, /could not be deleted/);
// A voice that cannot be exported or downloaded says so in the voice sheet: a note at the foot of the page lies behind it.
for (const action of ["export", "download"]) {
  reset(); breaks = "GET";
  await act(action);
  assert.equal(S.speech.problem?.message, "GET failed", action);
}

// The results made with a voice follow it to its new name, so that they can still be edited and made again.
reset();
const made = (id, extra) => ({id, kind: "speech", done: true, voice: "Anna", values: {voice: "Anna"}, set: {voice: "Anna"}, text: "Anna: kept as it was written.", ...extra});
S.takes = [made(1), made(2, {voice: "Anna, Bea", values: {voice: "Bea"}, set: {}, text: "[pause:1s] anna : Hi.\nBea: Hello, Anna: you.\nAnna：Bye.",
  cast: [{voice: "Anna", text: "Hi."}, {voice: "Bea", text: "Hello, Anna: you."}, {voice: "Anna", text: "Bye."}]}),
  {id: 3, kind: "transcription", done: true, voice: "Anna", values: {}, set: {}}];
db.clear();
for (const take of S.takes) db.set(take.id, structuredClone(take));
S.takes.push(made(5, {done: false})); // still being made, so not stored yet
field.value = "Grandma";
await act("rename");
const [one, play, heard] = S.takes;
assert.deepEqual([one.voice, one.values.voice, one.set.voice, one.text], ["Grandma", "Grandma", "Grandma", "Anna: kept as it was written."]);
assert.deepEqual([play.voice, play.values.voice, play.cast.map(line => line.voice)], ["Grandma, Bea", "Bea", ["Grandma", "Bea", "Grandma"]]);
assert.equal(play.text, "[pause:1s] Grandma : Hi.\nBea: Hello, Anna: you.\nGrandma：Bye.");
assert.equal(heard.voice, "Anna", "a transcript of a file of that name is not a voice");
assert.deepEqual([db.get(1).voice, db.get(2).text, db.get(3).voice], ["Grandma", play.text, "Anna"], "they are kept in the browser");
assert.equal(S.takes[3].values.voice, "Grandma");
assert.equal(db.has(5), false);

// A line redone in another tab stays: the stored result is renamed, not replaced by this tab's older copy.
reset();
const line = (revision, text) => made(4, {cast: [{voice: "Anna", text}], text: `Anna: ${text}`, lineEdit: {revision, params: {voice: "Anna"}, defaultVoice: "Anna"}});
S.takes = [line(0, "Old.")];
db.clear(); db.set(4, line(1, "Redone."));
field.value = "Grandma";
await act("rename");
assert.deepEqual([db.get(4).cast, db.get(4).text], [[{voice: "Grandma", text: "Redone."}], "Grandma: Redone."]);
assert.equal(db.get(4).lineEdit.revision, 2, "a tab that still has the old name is told to reload");
assert.deepEqual(S.takes[0], db.get(4), "this tab shows what is stored");

// Closing the voice sheet can happen while the worklet loads or while permission is pending.
let wanted, finishOpening, closed = false;
Object.assign(globalThis, {
  hush() {}, meterOf: () => ({}),
  openMic: (rate, heard, lost, active) => new Promise(resolve => { wanted = active; finishOpening = resolve; }),
});
S.kind = "speech"; S.page = "create"; S.speech.model = "qwen";
act("record");
assert.ok(wanted());
stopMic();
assert.ok(!wanted());
finishOpening(() => { closed = true; });
await turn();
assert.ok(closed);
act("record");
assert.ok(wanted());
S.speech.model = "other";
assert.ok(!wanted());
finishOpening();
await turn();
console.log("PASS export, import with its checks, and rename that keeps the voice when a step fails, and closing pending voice recordings");
