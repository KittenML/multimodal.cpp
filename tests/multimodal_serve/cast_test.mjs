// Which lines of a text are read by which voice, and the pauses between them (tools/multimodal/ui/cast.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/cast.js", import.meta.url), "utf8");
const {assembleLines, cast, clipPCM, editLine, editableLines, joined, lineWav, wavHeader} = await import("data:text/javascript," + encodeURIComponent(source));
const voices = new Map([["bella", "af_bella"], ["af_bella", "af_bella"], ["uncle fu", "uncle_fu"]]);
const read = text => cast(text, voices).map(({voice, text}) => [voice, text]);

assert.deepEqual(read("Bella: Hello.\nUncle Fu: Hi: you."), [["af_bella", "Hello."], ["uncle_fu", "Hi: you."]]);
// Names in any case, a voice's full name, and the wide colon. Other lines stay with the voice before them.
assert.deepEqual(read("It was late.\n\n BELLA : Hello.\nAre you there?\naf_bella\uff1aNo."), [["", "It was late."], ["af_bella", "Hello.\nAre you there?"], ["af_bella", "No."]]);
// A text with a colon, one named line, or names that are no voices is not a play.
for (const text of ["", "Note: this is one text.", "Bella: a name in a list", "Anna: Hello.\nTom: Hi.", "See http://example.com\nNow: 5:30"]) assert.deepEqual(read(text), []);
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
