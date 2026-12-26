// The Images and Video screens (tools/multimodal/ui/pictures.js): sizes and the queue. What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/pictures.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const manifest = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
const distilled = manifest("ltx-2.5-distilled");
const wan = manifest("wan2.2-ti2v-5b");
const S = {values: {}, before: {}, manifests: {[distilled.id]: distilled, [wan.id]: wan}, models: new Map([[distilled.id, distilled], [wan.id, wan]])};
const choose = async id => { S.video.model = id; };
Object.assign(globalThis, {S, choose, drawBox() {}, value: (m, name) => S.values[m.id]?.[name] ?? m.params[name].default});
// Enough of a page to queue a result: the elements take anything, and a model that is asked for never arrives.
const listeners = {}, element = {value: "a kite", textContent: "", prepend() {}, scrollIntoView() {}, focus() {}, contains: () => false};
Object.assign(globalThis, {
  $: query => query === "img" ? null : element, document: {getElementById: () => null, createElement: () => ({}), querySelectorAll: () => []}, matchMedia: () => ({matches: false}),
  addEventListener: (type, listener) => listeners[type] = listener, setInterval: () => 0,
  grow() {}, drawEmpty() {}, select() {}, isCold() {}, manifest: () => new Promise(() => {}), params: () => ({}), letters: () => 0, keyOf: id => id,
  esc: String, icon: () => "", star: () => "", TONES: 8,
});
const {addRefs, cancelAll, create, drawRefs, drawStage, pickModel, pickSize, unref, usePicture} = await import("data:text/javascript," + encodeURIComponent(source));
const reload = () => { let asked = false; listeners.beforeunload({preventDefault: () => asked = true}); return asked; };

// Every size the page offers is one the model takes: this one wants multiples of 64.
for (const area of [768 * 448, 1536 * 896]) for (const shape of [1, 4 / 3, 3 / 4, 16 / 9, 9 / 16]) {
  S.values = {[distilled.id]: {width: area / 448, height: 448}};
  pickSize(distilled, {shape});
  const {width, height} = S.values[distilled.id];
  assert.ok(width % 64 === 0 && height % 64 === 0, `${width} x ${height} for ${shape}`);
}

// A model picked with a tall first frame attached stays tall; without one it keeps its own shape.
for (const [refs, tall] of [[{image: [{url: "blob:frame"}]}, true], [{}, false]]) {
  S.values = {[distilled.id]: {width: 448, height: 768}, [wan.id]: {width: 768, height: 448}};
  S.video = {model: distilled.id, refs};
  await pickModel(wan.id);
  assert.equal(S.values[wan.id].height > S.values[wan.id].width, tall);
}

// Video editing takes a video, which the page cannot attach: it shows none of those settings, and sends none.
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const fixed = new Function(app.slice(app.indexOf("const fixed = "), app.indexOf("const isRefText")) + "return fixed")();
const retake = Object.entries(distilled.params).filter(([name]) => name.startsWith("retake_"));
assert.equal(retake.length, 5);
for (const [name, param] of retake) assert.ok(fixed(param), `${name} is on the page`);
assert.ok(!fixed(distilled.params.seed) && !fixed(distilled.params.fps));

// A very wide picture leaves no trace: the size from before is back when it goes, also when a reload takes it.
const klein = manifest("flux-3-image-klein"); // sides up to 1024, 512 x 512 by itself
S.manifests[klein.id] = klein;
globalThis.createImageBitmap = async () => ({width: 1600, height: 100});
const attach = async () => {
  Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: klein.id, refs: {}}});
  await addRefs([new File(["x"], "wide.png", {type: "image/png"})], "image");
  drawRefs(klein);
  assert.deepEqual(S.values[klein.id], {width: 1024, height: 64});
};
for (const goes of [() => unref("image", "image", 0), () => { S.image.refs = {}; Object.assign(S, JSON.parse(JSON.stringify({values: S.values, before: S.before}))); }]) {
  await attach();
  goes();
  drawRefs(klein);
  assert.deepEqual(S.values[klein.id], {});
}
// A shape chosen while it is attached has the whole area, and stays when the picture goes.
await attach();
pickSize(klein, {shape: 1});
assert.deepEqual(S.values[klein.id], {width: 512, height: 512});
unref("image", "image", 0);
drawRefs(klein);
assert.deepEqual(S.values[klein.id], {width: 512, height: 512});

// A second picture takes the place of the first: a mask is only what was put in the mask's place.
const zimage = manifest("z-image-turbo");
S.manifests[zimage.id] = zimage;
Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: zimage.id, refs: {}}});
for (const name of ["first.png", "second.png"]) await addRefs([new File(["x"], name, {type: "image/png"})]);
assert.deepEqual(Object.keys(S.image.refs), ["image"]);
assert.deepEqual(S.image.refs.image.map(ref => ref.name), ["second.png"]);
for (const role of ["image", "mask"]) if (S.image.refs[role]) unref("image", role, 0);

// A page with work to do asks before it is left.
assert.ok(!reload());
Object.assign(S, {kind: "video", takes: [], runOn: {}});
S.video.refs = {};
await create();
assert.ok(reload());

// A picture behind a video says what it waits for; the video screen is not the one on show.
const stage = {contains: () => false};
Object.assign(globalThis, {current: () => S.takes.at(-1), $: query => query === "img" ? null : query === "#stage" ? stage : element});
Object.assign(S, {kind: "image", image: {model: "flux", refs: {}}});
S.manifests.flux = manifest("flux-3-image-klein");
element.value = "a kite";
await create();
await drawStage();
assert.match(stage.innerHTML, /Waiting for the video to finish/);

// "Cancel all" ends the pictures that wait and leaves the video that runs: it belongs to the other screen.
globalThis.drop = take => { S.takes = S.takes.filter(t => t !== take); };
const back = [];
globalThis.giveBack = (_, text) => back.push(text);
element.value = "a boat";
await create();
assert.equal(element.textContent, "Cancel all 2");
assert.equal(element.hidden, false);
cancelAll();
assert.equal(back[0], "a boat");
assert.deepEqual(S.takes.map(t => t.kind), ["video"]);
assert.equal(element.hidden, true);

// "Edit" on a result made from a very wide picture: the size still goes back when that picture is removed.
globalThis.OffscreenCanvas = class {
  getContext() { return {drawImage() {}}; }
  async convertToBlob() { return new Blob(["x"], {type: "image/png"}); }
};
S.models.set(klein.id, klein);
S.takes = [];
await attach();
Object.assign(S, {picked: {}, runOn: {}});
Object.assign(globalThis, {params: () => ({width: S.values[klein.id].width, height: S.values[klein.id].height}), useDevice: async () => {}, has: () => true, note() {}});
element.value = "a tall tree";
await create();
const made = S.takes.at(-1);
assert.deepEqual([made.set.width, made.set.height], [1024, 64]);
unref("image", "image", 0); // the next work starts clean
drawRefs(klein);
usePicture(made, "edit");
await new Promise(setImmediate);
assert.deepEqual(S.values[klein.id], {width: 1024, height: 64});
unref("image", "image", 0);
drawRefs(klein);
assert.deepEqual(S.values[klein.id], {});
