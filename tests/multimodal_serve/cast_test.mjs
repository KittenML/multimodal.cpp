// Which lines of a text are read by which voice, and the pauses between them (tools/multimodal/ui/cast.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {englishSource} from "./english_test.mjs";
const source = englishSource("cast");
const {assembleLines, cast, clipPCM, editLine, editableLines, joined, lineWav, placeEmotion, plain, strangers, wavHeader} = await import("data:text/javascript," + encodeURIComponent(source));
const voices = new Map([["bella", "af_bella"], ["af_bella", "af_bella"], ["uncle fu", "uncle_fu"]]);
const read = text => cast(text, voices).map(({voice, text}) => [voice, text]);

assert.deepEqual(read("Bella: Hello.\nUncle Fu: Hi: you."), [["af_bella", "Hello."], ["uncle_fu", "Hi: you."]]);
// Names in any case, a voice's full name, and the wide colon. Other lines stay with the voice before them.
assert.deepEqual(read("It was late.\n\n BELLA : Hello.\nAre you there?\naf_bella\uff1aNo."), [["", "It was late."], ["af_bella", "Hello.\nAre you there?"], ["af_bella", "No."]]);
// A text with a colon, one named line, or names that are no voices is not a play.
for (const text of ["", "Note: this is one text.", "Bella: a name in a list", "Anna: Hello.\nTom: Hi.", "See http://example.com\nNow: 5:30"]) assert.deepEqual(read(text), []);
// In a dialogue, the names that no voice has are told. A text with a colon in it is no dialogue.
for (const [text, names] of [
  ["Bella: Hello.\nBob: Hi.\nBob: Bye.", ["Bob"]],
  ["Anna: Hello.\n\n[pause:1s] Tom\uff1aHi.", ["Anna", "Tom"]],
  ["It was late.\nOld Tom: Hi.\nAnna: Hello.\nOld Tom: Bye.", ["Old Tom", "Anna"]],
  ["Bella: Hello.\nUncle Fu: Hi.", []],
  ["", []], ["Note: this is one text.", []], ["We need a few things.\nMilk: two.\nBread: one.", []],
  ["Bella: a list\nhttps://example.com\n5:30", []], ["See http://example.com\nNow: 5:30", []],
]) assert.deepEqual(strangers(text, voices), names, text);
// A name with nothing to say is left out.
for (const nothing of ["", " ---", " \u{1F44D}"]) assert.deepEqual(read(`Bella:${nothing}\nUncle Fu: Hi.`), [["uncle_fu", "Hi."]]);
// An accent can be typed as a letter of its own.
assert.deepEqual(cast("Jose\u0301: 1\nJos\u00e9: 2", new Map([["jos\u00e9", "x"]])).map(({voice}) => voice), ["x", "x"]);
const began = performance.now();
read(" ".repeat(1e5) + "x\n" + "Bella: a\n".repeat(2000));
assert.ok(performance.now() - began < 1000, "a long text is slow");

// The pauses around a line go between the lines. The server makes those inside a line and after the last one.
const paused = text => cast(text, voices).map(({text, pause}) => [pause, text]);
assert.deepEqual(paused("[pause:1s]Bella: Well [pause:3s] now.\n[pause:2s]\nUncle Fu: [PAUSE: 500ms ] Hi.[pause:0.25]\nBella: [pause:1s]\nBella: Bye. [pause:4s]"),
  [[1, "Well [pause:3s] now."], [2.5, "Hi."], [1.25, "Bye. [pause:4s]"]]);
assert.deepEqual(paused("Bella: A.\nBella: --- [pause:1s]\nBella: B."), [[0, "A."], [1, "B."]]);
assert.deepEqual(paused("Bella: [pause:1s]\nBella: [pause:2s]"), []);
assert.deepEqual(paused("Bella: A.\nBella: B. [pause:100ms]\n[pause:200ms]"), [[0, "A."], [0, "B. [pause:0.3s]"]]);
assert.deepEqual(paused("Bella: A.\n[pause:999s]\nBella: B [pause] C."), [[0, "A."], [60, "B [pause] C."]]);

// At 100 samples a second, 40 of silence and 5 of the next line's own go between two lines, however a line arrives.
const sound = (quiet, speech, after) => Int16Array.from([...Array(quiet).fill(1), ...Array(speech).fill(1000), ...Array(after).fill(2)]);
const join = lines => { const out = [], play = joined(100, pcm => out.push(...pcm)); for (const line of lines) { play.line(line.pause); line.forEach(play.hear); } play.end(); return out.map(Math.abs).map(s => s === 1000 ? "x" : ".").join(""); };
const dots = n => ".".repeat(n), said = n => "x".repeat(n);
assert.equal(join([[sound(80, 3, 60)], [sound(90, 4, 7)]]), dots(5) + said(3) + dots(45) + said(4) + dots(7)); // long silences are cut
assert.equal(join([[sound(0, 3, 0)], [sound(0, 4, 0)]]), said(3) + dots(40) + said(4)); // and missing ones added
assert.equal(join([[sound(2, 3, 9), sound(9, 0, 0), sound(9, 1, 30), sound(30, 0, 0)], [sound(50, 0, 0), sound(50, 2, 0)]]), dots(2) + said(3) + dots(27) + said(1) + dots(45) + said(2)); // pauses inside a line stay
assert.equal(join([[sound(3, 1, 0)], [sound(20, 0, 0)], [sound(0, 1, 0)]]), dots(3) + said(1) + dots(40) + said(1)); // a line without sound leaves no pause of its own
const late = Object.assign([sound(9, 1, 0)], {pause: 2});
assert.equal(join([[sound(0, 1, 3)], late, [sound(0, 1, 0)]]), said(1) + dots(245) + said(1) + dots(40) + said(1)); // a pause that was asked for comes on top
assert.equal(join([late]), dots(205) + said(1)); // also before the first line

const script = Array.from({length: 10}, (_, i) => `${i === 2 ? "" : i % 2 ? "Uncle Fu: " : "Bella: "}Line ${i + 1}.`);
script[3] = `[pause:1s]\n${script[3]}`;
const {lines, tail} = editableLines(`${script.join("\r\n")}\n[pause:200ms]`, voices);
assert.equal(lines.length, 10);
assert.equal(lines[2].voice, "uncle_fu");
assert.equal(lines[3].pause, 1);
assert.equal(tail, .2);
assert.deepEqual(editableLines("Bella: a name in a list\nThe second line", voices).lines.map(line => [line.voice, line.text]),
  [["", "Bella: a name in a list"], ["", "The second line"]]);
assert.equal(clipPCM(Int16Array.from([1, 2, 3]), 100).size, 6); // quiet audio is still a clip

const clips = new Map(lines.map(line => [line.id, clipPCM(Int16Array.from([0, line.id + 200, line.id + 300, 0]), 100)]));
const firstTake = assembleLines(100, lines, tail, null, clips);
const calls = [];
const redoClip = clipPCM(Int16Array.from([700, 701, 702, 703, 704]), 100);
const make = async line => {
  calls.push(line.id);
  return redoClip;
};
const changed = await editLine(100, firstTake.lines, tail, firstTake.sound, 4, "redo", make);
assert.deepEqual(calls, [4]);
assert.ok(changed.lines[4].start > firstTake.lines[4].start);
const lineData = (take, line) => lineWav(take.sound, line, 100).slice(44).arrayBuffer();
for (const [i, line] of firstTake.lines.entries()) {
  const before = await lineData(firstTake, line), after = await lineData(changed, changed.lines[i]);
  if (line.id === 4) assert.notDeepEqual(after, before);
  else assert.deepEqual(after, before);
}
const gaps = take => take.lines.map((line, i) => take.sound.slice(44 + (i ? take.lines[i - 1].start + take.lines[i - 1].frames : 0) * 2, 44 + line.start * 2).arrayBuffer());
assert.deepEqual(await Promise.all(gaps(changed)), await Promise.all(gaps(firstTake)));
const header = new DataView(await changed.sound.slice(0, 44).arrayBuffer());
assert.equal(header.getUint32(4, true), changed.sound.size - 8);
assert.equal(header.getUint32(40, true), changed.frames * 2);

const moved = await editLine(100, changed.lines, tail, changed.sound, 4, "up", make);
assert.deepEqual(moved.lines.map(line => line.id), [1, 2, 4, 3, 5, 6, 7, 8, 9, 10]);
const removed = await editLine(100, moved.lines, tail, moved.sound, 4, "remove", make);
assert.deepEqual(removed.lines.map(line => line.id), [1, 2, 3, 5, 6, 7, 8, 9, 10]);
for (const line of removed.lines) assert.deepEqual(await lineData(removed, line), await lineData(firstTake, firstTake.lines[line.id - 1]));
assert.deepEqual(calls, [4]);
await assert.rejects(editLine(100, changed.lines, tail, changed.sound, 4, "redo", () => Promise.reject(Error("cancelled"))), /cancelled/);
assert.deepEqual(await lineData(changed, changed.lines[3]), await redoClip.arrayBuffer());

const correction = "A corrected fourth line.";
const corrected = await editLine(100, changed.lines, tail, changed.sound, 4, "redo", async line => {
  assert.equal(line.text, correction);
  assert.equal(line.voice, changed.lines[3].voice);
  assert.equal(line.pause, changed.lines[3].pause);
  return clipPCM(Int16Array.from([444, 445]), 100);
}, correction);
assert.equal(corrected.lines[3].text, correction);
assert.equal(changed.lines[3].text, "Line 4.");
assert.notDeepEqual(await lineData(corrected, corrected.lines[3]), await redoClip.arrayBuffer());
for (const [i, line] of changed.lines.entries()) {
  if (line.id !== 4) assert.deepEqual(await lineData(corrected, corrected.lines[i]), await lineData(changed, line));
}
await assert.rejects(editLine(100, corrected.lines, tail, corrected.sound, 4, "redo", () => Promise.reject(Error("failed")), "This draft failed."), /failed/);
assert.equal(corrected.lines[3].text, correction);

// WebKit can persist every slice of an IndexedDB file as the entire file. Edit across waveform read boundaries.
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const between = (a, b) => app.slice(app.indexOf(a), app.indexOf(b, app.indexOf(a)));
const take = {id: 1, rate: 100, lineEdit: {revision: 0, tail}};
const large = await editLine(100, corrected.lines, tail, corrected.sound, 4, "redo",
  async () => new Blob([new Int16Array(300000).fill(512)]));
let saved;
const records = async (_, work) => {
  const request = {};
  work({get: () => request, put() {}}, {put(sound) {
    saved = sound === large.sound ? firstTake.sound : sound;
  }});
  request.onsuccess({target: {result: take}});
};
const store = new Function("wavHeader", "records", "take", `
  const S = {takes: [take]}, unsaved = new Map(), now = {};
  const current = () => null, drawTake = () => {}, speechLineVoice = (_, line) => line.voice;
  ${between("const meterOf =", "const voiceOf =")}
  ${between("async function lineTakeFields(", "async function speakEditable(")}
  ${between("function editedScript(", "function openLineEditor(")}
  return storeLineEdit;
`)(wavHeader, records, take);
const signal = new AbortController().signal;
await store(take, large, signal);
assert.equal(saved.type, "audio/wav");
assert.equal(saved.size, large.sound.size);
assert.deepEqual(await saved.arrayBuffer(), await large.sound.arrayBuffer());
const shortRead = {size: large.sound.size, slice: () => new Blob([new Int16Array(1)])};
await assert.rejects(store(take, {...large, sound: shortRead}, signal), /whole recording/);
assert.equal(take.lineEdit.revision, 1);

// The page names the tags that a model does not know, not a mark, a citation or a comparison.
const unknownTags = new Function(app.match(/^const unknownTags = .*$/m)[0] + " return unknownTags;")();
assert.deepEqual(unknownTags(["[joyful]", "<laugh>"], "[Joyful] Hi <laugh> [pause:1s] x < 5 [3]"), []);
assert.deepEqual(unknownTags(["[joyful]", "<laugh>"], "[happy] Hi [speaking softly] <cry> [happy]"), ["[happy]", "[speaking softly]", "<cry>"]);

// The menu of these tags, with the text box of a browser: each button makes one change that Undo can take back.
const box = {
  value: "", selectionStart: 0, selectionEnd: 0, focus() {},
  setSelectionRange(from, to) { this.selectionStart = from; this.selectionEnd = to; },
  type(words) { const {selectionStart: from} = this; this.value = this.value.slice(0, from) + words + this.value.slice(this.selectionEnd); this.setSelectionRange(from + words.length, from + words.length); },
};
let undo = [];
const page = {}, element = name => page[name] ??= {dataset: {}, on: {}, addEventListener(event, act) { this.on[event] = act; }};
const kitten = JSON.parse(readFileSync(new URL("../../models/catalog/kitten-tts-2-gguf.json", import.meta.url), "utf8"));
const drawTags = new Function("$", "S", "box", "document", "t", "esc", "inCloud", "names", "grow", "plain", "placeEmotion", "strangers",
  between("const EMPHASIS =", '$("#script-clear")') + between("function insert(", "function grow()") + "return drawTags;")(
  (query, root) => element(root ? "chips" : query), {kind: "speech", model: "kitten", manifests: {kitten}}, box,
  {execCommand(name, ui, words) { assert.equal(name, "insertText"); undo.push(box.value); box.type(words); return true; }},
  (text, ...values) => text.replace(/\{(\d)\}/g, (_, i) => values[i]), text => text, () => false, () => voices, () => {}, plain, placeEmotion, strangers);
drawTags(kitten);
assert.deepEqual([...page.chips.innerHTML.matchAll(/data-tag="([^"]+)"/g)].map(([, tag]) => tag), kitten.text_tags);
assert.equal(page["#tags"].hidden, false);
box.value = "Bella: [happy] Hello.\nBob: Hi.";
drawTags(kitten);
assert.equal(page["#unknown-tags"].textContent, `${kitten.name} has no tag [happy] and may read it aloud. ${kitten.name} has no voice named Bob. The name is read aloud.`);
box.value = "Bella: Hello.";
drawTags(kitten);
assert.equal(page["#unknown-tags"].hidden, true);
box.value = "";
drawTags({id: "kokoro", name: "Kokoro"});
assert.equal(page["#tags"].hidden, true);
// "|" is the cursor, two of them a selection.
function press(tag, text) {
  const [head, middle = "", tail] = text.split("|");
  box.value = head + (tail === undefined ? middle : middle + tail);
  box.setSelectionRange(head.length, head.length + (tail === undefined ? 0 : middle.length));
  const was = box.value;
  undo = [];
  page["#tags"].on.click({target: {closest: () => ({dataset: {tag}})}});
  assert.deepEqual(undo, box.value === was ? [] : [was], "one step for Undo");
  const {value, selectionStart: from, selectionEnd: to} = box;
  return value.slice(0, from) + "|" + (from === to ? "" : value.slice(from, to) + "|") + value.slice(to);
}
for (const [tag, text, result] of [
  // An emotion goes in front of the line, after the name of a voice, and takes the place of the one before.
  ["[joyful]", "|", "[joyful] |"],
  ["[joyful]", "We won the grant!|", "[joyful] We won the grant!|"],
  ["[sad]", "[joyful] We won| the grant!", "[sad] We won| the grant!"],
  ["[sad]", "[Joyful][tender]|", "[sad] |"],
  ["[sad]", "We won.\nWe |lost|.\nBye.", "We won.\n[sad] We lost|.\nBye."],
  ["[sad]", "\n|Bye.", "\n[sad] |Bye."],
  ["[sad]", "Bella: Hello there.|", "Bella: [sad] Hello there.|"],
  ["[joyful]", "Uncle Fu: Hi.\nBella: [sad] Hello| there.", "Uncle Fu: Hi.\nBella: [joyful] Hello| there."],
  ["[sad]", "[pause:1s] Bella:Hello.|", "[pause:1s] Bella: [sad] Hello.|"],
  ["[sad]", "Anna: Hello.|", "[sad] Anna: Hello.|"],
  ["[sad]", "[happy] Hello.|", "[sad] [happy] Hello.|"],
  // It counts up to the next pause or voice, so it goes after the last one before the cursor.
  ["[sad]", "We won. [pause:1s] We lost.|", "We won. [pause:1s] [sad] We lost.|"],
  ["[sad]", "We| won. [pause:1s] We lost.", "[sad] We| won. [pause:1s] We lost."],
  ["[sad]", "|[voice:af_bella] Hello.", "[voice:af_bella] [sad] |Hello."],
  // A sound goes to the cursor, after the words that are chosen.
  ["<laugh>", "We won| the grant!", "We won <laugh>| the grant!"],
  ["<laugh>", "|We won|", "We won <laugh> |"],
  // Emphasis goes around the chosen words, or waits for them.
  ["(((word)))", "I can| hardly |believe it.", "I can (((hardly)))| believe it."],
  ["(((word)))", "I can |", "I can (((|))) "],
  ["(((word)))", "(((|hardly|)))", "(((|hardly|)))"],
  ["(((word)))", "(((|)))", "(((|)))"],
  ["(((word)))", "|One.\nTwo.|", "One.\nTwo. (((|))) "],
]) assert.equal(press(tag, text), result, `${tag} in ${text}`);
box.setSelectionRange(0, 0);
page["#script-pause"].on.click();
assert.equal(box.value, "[pause:1s] One.\nTwo. ((())) ");
assert.equal(undo.length, 2);
// Chatterbox Turbo writes its sounds in brackets: they go to the cursor, and none takes another's place.
const turbo = JSON.parse(readFileSync(new URL("../../models/catalog/chatterbox-turbo.json", import.meta.url), "utf8"));
assert.deepEqual(JSON.parse(readFileSync(new URL("../../models/catalog/chatterbox-turbo-clone.json", import.meta.url), "utf8")).text_tags, turbo.text_tags);
page["#tags"].dataset.model = "";
kitten.text_tags = turbo.text_tags; // the model on screen
assert.equal(press("[laugh]", "We won| the grant!"), "We won [laugh]| the grant!");
assert.equal(press("[clear throat]", "[laugh] Well.|"), "[laugh] Well. [clear throat] |");
