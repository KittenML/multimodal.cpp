// Changing a stored result (amend in tools/multimodal/ui/app.js), against a store that does with pictures what WebKit's does.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import "./english_test.mjs";

const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");

// A picture read from a record lives in that record's file: writing the record again takes the file away, and a
// picture that was written back as it was read is then lost in the store too.
const fileOf = blob => ({type: blob.type, gone: false, async arrayBuffer() {
  if (this.gone || blob.gone) throw new DOMException("Missing picture", "NotFoundError");
  return blob.arrayBuffer();
}});
const pictures = record => [record?.thumb, ...Object.values(record?.refs ?? {}).flat().map(ref => ref.blob), ...record?.comparisonInputs ?? []].filter(Boolean);
const stored = (record, change) => ({...record, ...record.thumb && {thumb: change(record.thumb)},
  ...record.refs && {refs: Object.fromEntries(Object.entries(record.refs).map(([role, list]) => [role, list.map(ref => ({...ref, blob: change(ref.blob)}))]))},
  ...record.comparisonInputs && {comparisonInputs: record.comparisonInputs.map(change)}});
const db = new Map(), notes = [];
const takes = {
  get(id) {
    const request = {};
    queueMicrotask(() => { request.result = db.has(id) ? stored(db.get(id), blob => blob) : undefined; request.onsuccess?.({target: request}); });
    return request;
  },
  put(record) {
    if (pictures(record).some(blob => blob.gone)) throw Error("UnknownError"); // refused, as WebKit refuses it
    const next = stored(record, fileOf);
    for (const file of pictures(db.get(record.id))) file.gone = true;
    db.set(record.id, next);
  },
};
const records = async (mode, work) => { const request = work(takes); await new Promise(setImmediate); return request?.result; };
const source = app.slice(app.indexOf("async function erase("), app.indexOf("async function keep("));
const {amend, loadPictures} = new Function("records", "note", source + "return {amend, loadPictures}")(records, text => notes.push(text));

const bytes = async blob => (await blob.arrayBuffer()).byteLength;
db.set(1, stored({id: 1, star: false, thumb: new Blob(["thumb"], {type: "image/webp"}), refs: {image: [{name: "a.png", blob: new Blob(["reference"])}]}}, fileOf));
const take = stored(db.get(1), blob => blob), other = stored(db.get(1), blob => blob); // what two tabs hold after a visit
const again = {refs: take.refs}; // "Again" makes a result that shares them

// "Change the prompt" puts the pictures into the form; then favourite, and not, before the first is written.
await loadPictures(take);
const form = take.refs.image.map(ref => ({...ref}));
amend(take, {star: true});
await amend(take, {star: false});
await amend(other, {star: true}); // the other tab's handles are gone by now
assert.deepEqual(notes, []);
assert.equal(db.get(1).star, true);
for (const record of [take, other, db.get(1)]) assert.deepEqual(await Promise.all(pictures(record).map(bytes)), [5, 9]);
for (const held of [form[0], again.refs.image[0]]) assert.equal(await bytes(held.blob), 9);
assert.equal(take.thumb.type, "image/webp");

db.set(6, stored({id: 6, comparisonInputs: [new Blob(["original"])]}, fileOf));
await amend({id: 6}, {star: true});
assert.equal(await bytes(db.get(6).comparisonInputs[0]), 8);

// A picture that is already lost does not stop the change, or the other pictures from being kept.
db.set(4, stored({id: 4, thumb: new Blob(["thumb"]), refs: {image: [{name: "a.png", blob: new Blob(["reference"])}]}}, fileOf));
db.get(4).refs.image[0].blob.gone = true;
await amend({id: 4}, {star: true});
assert.deepEqual(notes, []);
assert.equal(db.get(4).star, true);
assert.deepEqual(db.get(4).refs, {});
assert.equal(await bytes(db.get(4).thumb), 5);

// A temporary read failure must not remove a picture from the stored result.
for (const target of ["thumb", "reference"]) {
  const row = stored({id: 5, thumb: new Blob(["thumb"]), refs: {image: [{blob: new Blob(["reference"])}]}}, fileOf);
  db.set(5, row);
  const file = target === "thumb" ? row.thumb : row.refs.image[0].blob;
  const read = file.arrayBuffer;
  file.arrayBuffer = async () => { throw new DOMException("Cannot read picture", "NotReadableError"); };
  await amend({id: 5}, {star: true});
  assert.equal(db.get(5), row);
  assert.deepEqual(notes.splice(0), ["The browser could not keep this change."]);
  file.arrayBuffer = read;
  await amend({id: 5}, {star: true});
  assert.equal(db.get(5).star, true);
  assert.deepEqual(await Promise.all(pictures(db.get(5)).map(bytes)), [5, 9]);
}

// A result with no pictures, and one that is gone.
db.set(2, {id: 2, text: "old"});
await amend({id: 2}, {text: "new"});
assert.deepEqual(db.get(2), {id: 2, text: "new"});
await amend({id: 3}, {star: true});
assert.deepEqual(notes, ["This result is no longer stored in the browser."]);
console.log("PASS a changed result keeps its pictures, in the store and on screen");

// Private WebKit refuses Blob writes. If another request went first, the next transaction can hang.
{
  const S = {takes: [], speech: {}}, unsaved = new Map(), first = [], warnings = [];
  const unavailable = async (mode, work) => {
    const requests = [];
    work({put: () => requests.push("take"), get: () => { requests.push("read"); return {}; }},
      {put: () => requests.push("sound")});
    first.push(requests[0]);
    throw new DOMException("Cannot store Blob", "UnknownError");
  };
  const forgetUnsaved = new Function("unsaved", app.slice(app.indexOf("function forgetUnsaved("), app.indexOf("async function records(")) + "return forgetUnsaved;")(unsaved);
  const keep = new Function("records", "S", "unsaved", "note", "row", "KEEP", "forgetUnsaved",
    app.slice(app.indexOf("async function erase("), app.indexOf("const soundOf =")) + "return keep;")(
    unavailable, S, unsaved, text => warnings.push(text), () => null, 1, forgetUnsaved);
  for (const id of [1, 2]) {
    const result = {id, done: true}, sound = new Blob([String(id)]);
    S.takes.push(result);
    await keep(result, sound, new Blob(["reply"]), [new Blob(["original"])]);
    assert.equal(unsaved.get(id), sound);
  }
  assert.equal(unsaved.has(1), false);
  assert.equal(unsaved.has(-1), false);
  assert.equal(unsaved.has("inputs:1"), false); // retention removes all failed-save data
  const takeAway = new Function("S", "unsaved", "forgetUnsaved", "now", "live", "row", "current", "drawEmpty", "drawVoices",
    app.slice(app.indexOf("function takeAway("), app.indexOf('document.addEventListener("click", async event => {', app.indexOf("function takeAway("))) + "return takeAway;")(
    S, unsaved, forgetUnsaved, {}, {}, () => null, () => null, () => {}, () => {});
  const stop = new AbortController(), take = S.takes[0];
  S.music = {job: {take, stop}};
  takeAway([take]); // both Delete and Clear history use this path
  assert.equal(stop.signal.aborted, true);
  assert.equal(unsaved.size, 0); // no spurious language-change warning remains
  assert.deepEqual(first, ["sound", "sound"]); // including when the oldest take needs to be removed
  assert.equal(warnings.length, 2);
}
console.log("PASS a refused recording stays usable without blocking the next save");

// The original files live in the take, so an older tab's existing delete removes them with the result. The original
// model reply remains under its own key and the preview remains an ordinary downloadable Blob.
{
  const rows = new Map(), sounds = new Map(), S = {takes: []}, unsaved = new Map();
  const takeStore = {put: value => rows.set(value.id, structuredClone(value)), get: id => {
    const request = {}; queueMicrotask(() => request.onsuccess?.({target: {result: rows.get(id)}})); return request;
  }, delete: id => rows.delete(id)};
  const soundStore = {put: (value, id) => sounds.set(id, value), delete: id => sounds.delete(id)};
  const records = async (_, work) => { work(takeStore, soundStore); await new Promise(setImmediate); };
  const forgetUnsaved = new Function("unsaved", app.slice(app.indexOf("function forgetUnsaved("), app.indexOf("async function records(")) + "return forgetUnsaved;")(unsaved);
  const keep = new Function("records", "S", "unsaved", "note", "row", "KEEP", "forgetUnsaved", "tabs",
    app.slice(app.indexOf("async function erase("), app.indexOf("const soundOf =")) + "return keep;")(
    records, S, unsaved, () => {}, () => null, 10, forgetUnsaved, null);
  const take = {id: 42, done: true}, preview = new Blob(["preview"]), reply = new Blob(["original reply"]), input = new Blob(["recording"]);
  S.takes.push(take);
  await keep(take, preview, reply, [input]);
  assert.equal(await rows.get(42).comparisonInputs[0].text(), "recording");
  assert.equal(await sounds.get(42).text(), "preview");
  assert.equal(await sounds.get(-42).text(), "original reply");
  assert.deepEqual([...sounds.keys()], [42, -42]);
  takeStore.delete(42); soundStore.delete(42); soundStore.delete(-42); // baseline tab's deletion
  assert.equal(rows.has(42), false);
  assert.equal(sounds.size, 0);
}
console.log("PASS older-tab deletion removes the originals with their take");

// Restoring a legacy take leaves its visible fields intact; a comparison's private inputs do not enter history state.
{
  const visible = new Function(app.slice(app.indexOf("const withoutInputs ="), app.indexOf("const restored =")) + "return withoutInputs;")();
  const old = {id: 7, done: true, text: "old result", star: true};
  assert.deepEqual(visible(old), old);
  assert.deepEqual(visible({...old, comparisonInputs: [new Blob(["original"])]}), old);
}
console.log("PASS history restores legacy takes without exposing comparison inputs");

// A synchronous clone error on the second put must roll back the first put.
{
  const committed = {takes: [], sounds: []};
  const disk = {transaction() {
    const pending = [];
    let aborted = false;
    queueMicrotask(() => { if (!aborted) for (const [store, value] of pending) committed[store].push(value); });
    return {
      objectStore: store => ({put: value => pending.push([store, structuredClone(value)])}),
      abort() { aborted = true; },
    };
  }};
  const write = new Function("disk", app.slice(app.indexOf("async function records("),
    app.indexOf("async function erase(")) + "return records;")(disk);
  await assert.rejects(write("readwrite", (takes, sounds) => {
    sounds.put(new Blob(["audio"]), 1);
    takes.put({id: 1, callback() {}});
  }), {name: "DataCloneError"});
  assert.deepEqual(committed, {takes: [], sounds: []});
}
console.log("PASS a synchronous metadata failure leaves neither a result nor a recording");
