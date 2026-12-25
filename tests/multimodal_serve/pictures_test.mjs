// The Images and Video screens (tools/multimodal/ui/pictures.js): sizes and the queue. What the file imports stands in as globals.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/pictures.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const manifest = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
const distilled = manifest("ltx-2.5-distilled");
const wan = manifest("wan2.2-ti2v-5b");
const S = {values: {}, manifests: {[distilled.id]: distilled, [wan.id]: wan}, models: new Map([[distilled.id, distilled], [wan.id, wan]])};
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
const {create, drawStage, pickModel, pickSize} = await import("data:text/javascript," + encodeURIComponent(source));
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
