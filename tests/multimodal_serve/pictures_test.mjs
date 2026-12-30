// The Images and Video screens (tools/multimodal/ui/pictures.js): sizes and the queue. What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync} from "node:fs";
import "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/pictures.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const manifest = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
const distilled = manifest("ltx-2.5-distilled");
const wan = manifest("wan2.2-ti2v-5b");
const S = {values: {}, before: {}, manifests: {[distilled.id]: distilled, [wan.id]: wan}, models: new Map([[distilled.id, distilled], [wan.id, wan]])};
const choose = async id => { S.video.model = id; };
Object.assign(globalThis, {S, choose, drawBox() {}, drawDock() {}, value: (m, name) => S.values[m.id]?.[name] ?? m.params[name].default ?? ""});
// Enough of a page to queue a result: the elements take anything, and a model that is asked for never arrives.
const notes = [], listeners = {}, element = {value: "a kite", textContent: "", prepend() {}, scrollIntoView() {}, focus() {}, contains: () => false};
Object.assign(globalThis, {
  $: query => query === "img" || query === "#stage canvas" ? null : element, document: {getElementById: () => null, createElement: () => ({}), querySelectorAll: () => []}, matchMedia: () => ({matches: false}),
  addEventListener: (type, listener) => listeners[type] = listener, setInterval: () => 0,
  grow() {}, note: text => notes.push(text), drawEmpty() {}, select() {}, isCold() {}, isLoading() {}, manifest: () => new Promise(() => {}), params: () => ({}), placed: (m, set) => ({name: m.name, set}), where() {}, moveToCloud() {}, inCloud: () => false, letters: () => 0, keyOf: id => id, sentDevice: () => ({}),
  esc: String, icon: () => "", star: () => "", TONES: 8,
});
const {addRefs, cancelAll, create, drawRefs, drawShapes, drawStage, paintPreview, pickModel, pickSize, resetPreview, sameDraftAfterDownload, setPreview, takeFiles, unref, usePicture} = await import("data:text/javascript," + encodeURIComponent(source));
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

// A picture's job says "Loading the model" until the live list has the model loaded, and not until its first step.
{
  const isLoading = new Function(app.slice(app.indexOf("function isLoading("), app.indexOf("const base64 = ")) + "return isLoading")();
  const model = {device: "metal", precisions: [{id: "q8_0", device: "cuda:0"}]}, take = {model: "kite", key: "kite:q8_0"};
  S.models.set("kite", model);
  const listed = (state, device = "cuda:0") => { S.loaded = {models: [{id: take.key, device, state}]}; return isLoading({take, cold: true}); };
  assert.deepEqual([listed("loading"), listed("busy"), listed("idle")], [true, false, false]);
  assert.ok(listed("busy", "cpu"), "the model is loaded elsewhere");
  S.loaded = null;
  assert.deepEqual([isLoading({take, cold: true}), isLoading({take, cold: false}), isLoading({take: {...take, cloud: true}, cold: true})], [true, false, false]);
  S.models.delete("kite");
}
assert.ok(!fixed(distilled.params.seed) && !fixed(distilled.params.fps));

// A very wide picture leaves no trace: the size from before is back when it goes, also when a reload takes it.
const klein = manifest("flux-3-image-klein"); // sides up to 1024, 512 x 512 by itself
S.manifests[klein.id] = klein;
S.kind = "image";
S.image = {model: klein.id, refs: {}};
S.values[klein.id] = {};
setPreview(false);
assert.match(drawShapes(klein), /type="checkbox" id="image-preview"/);
assert.match(drawShapes(klein), /id="s-Wide"[^>]*aria-label="Wide"[^]*?>16:9<\/b>/);
assert.doesNotMatch(drawShapes(klein), /data-param="preview"/);
assert.doesNotMatch(drawShapes(klein), /id="image-preview" checked/);
setPreview(true);
assert.match(drawShapes(klein), /id="image-preview" checked/);
assert.equal(S.values[klein.id].preview, undefined);
resetPreview();
assert.doesNotMatch(drawShapes(klein), /id="image-preview" checked/);
const baseQuery = globalThis.$;
for (const getContext of [() => null, () => { throw Error("canvas unavailable"); }]) {
  globalThis.$ = query => query === "#stage canvas" ? {width: 100, height: 100, getContext} : baseQuery(query);
  setPreview(true);
  resetPreview();
  assert.doesNotMatch(drawShapes(klein), /id="image-preview" checked/);
}
globalThis.$ = baseQuery;

// A decoded frame that finishes after cancellation cannot paint into the reused stage canvas.
let finishBitmap, closed = 0, draws = 0, stillCurrent = true;
globalThis.createImageBitmap = () => new Promise(resolve => { finishBitmap = resolve; });
const previewCanvas = {isConnected: true, width: 100, height: 100, getContext: () => ({
  clearRect() {}, drawImage() { draws++; },
})};
const controller = new AbortController();
const stalePreview = paintPreview(previewCanvas, "AA==", controller.signal, () => stillCurrent);
await Promise.resolve();
stillCurrent = false;
controller.abort();
finishBitmap({width: 20, height: 10, close() { closed++; }});
assert.equal(await stalePreview, false);
assert.equal(draws, 0);
assert.equal(closed, 1);
globalThis.createImageBitmap = async () => ({width: 20, height: 10, close() { closed++; }});
assert.equal(await paintPreview(previewCanvas, "AA==", new AbortController().signal, () => true), true);
assert.equal(draws, 1);
assert.equal(closed, 2);

// Cancelling while the preview bitmap decodes fences the final event in that same stream read.
let finishCancelledBitmap, acceptedFinal = false, kept = 0, sent;
globalThis.createImageBitmap = () => new Promise(resolve => { finishCancelledBitmap = resolve; });
globalThis.$ = query => query === "#stage canvas" ? previewCanvas : query === "img" ? null : element;
globalThis.manifest = async () => klein;
globalThis.params = () => ({seed: 1, width: 512, height: 512});
globalThis.api = async (_path, options) => { sent = options.body; return {}; };
globalThis.eventsOf = async function* () {
  yield {step: 1, steps: 2, preview_b64: "AA=="};
  acceptedFinal = true;
  yield {b64_json: "AA=="};
};
globalThis.keep = async () => { kept++; };
globalThis.drop = take => { S.takes = S.takes.filter(item => item !== take); };
globalThis.giveBack = () => {};
Object.assign(S, {kind: "image", takes: [], runOn: {}, image: {model: klein.id, refs: {}, on: null}});
S.values[klein.id] = {};
setPreview(true);
element.value = "canceled preview";
await create();
await new Promise(setImmediate);
assert.equal(sent.preview, true);
const canceledTake = S.takes[0];
assert.ok(canceledTake && !Object.hasOwn(canceledTake, "preview"));
usePicture(canceledTake, "cancel");
finishCancelledBitmap({width: 20, height: 10, close() { closed++; }});
await new Promise(setImmediate);
assert.equal(acceptedFinal, false);
assert.equal(kept, 0);
assert.equal(S.takes.length, 0);
assert.equal(S.values[klein.id].preview, undefined);
assert.doesNotMatch(drawShapes(klein), /id="image-preview" checked/);

// A missing or broken canvas context cannot fail a generation's valid final image.
globalThis.current = () => S.takes.find(take => take.id === S.image.on);
globalThis.select = take => { S.image.on = take?.id; };
for (const getContext of [() => null, () => { throw Error("canvas unavailable"); }]) {
  let finalSeen = false;
  const unavailableCanvas = {isConnected: true, width: 100, height: 100, getContext};
  globalThis.$ = query => query === "#stage canvas" ? unavailableCanvas : query === "img" ? null : element;
  globalThis.createImageBitmap = async () => ({width: 20, height: 10, close() { closed++; }});
  globalThis.eventsOf = async function* () {
    yield {step: 1, steps: 2, preview_b64: "AA=="};
    finalSeen = true;
    yield {b64_json: "AA=="};
  };
  Object.assign(S, {kind: "image", takes: [], runOn: {}, image: {model: klein.id, refs: {}, on: null}});
  setPreview(true);
  element.value = "keep final despite preview canvas";
  const beforeKeep = kept;
  await create();
  await new Promise(setImmediate);
  assert.equal(finalSeen, true);
  assert.equal(kept, beforeKeep + 1);
  assert.equal(S.takes.at(-1).done, true);
}

globalThis.$ = query => query === "#stage canvas" || query === "img" ? null : element;
globalThis.manifest = () => new Promise(() => {});
globalThis.createImageBitmap = async () => ({width: 1600, height: 100});
const attach = async () => {
  Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: klein.id, refs: {}}});
  setPreview(true);
  await addRefs([new File(["x"], "wide.png", {type: "image/png"})], "image");
  assert.doesNotMatch(drawShapes(klein), /id="image-preview"/);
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

// A model with no size of its own keeps taking it from a picture, and a shape picked for it has one megapixel.
const unsized = manifest("flux-2-klein-4b");
S.manifests[unsized.id] = unsized;
Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: unsized.id, refs: {}}});
assert.match(drawShapes(unsized), /id="image-preview"/);
assert.doesNotMatch(drawShapes(unsized), /id="image-preview" checked/);
globalThis.inCloud = () => true;
assert.doesNotMatch(drawShapes(unsized), /id="image-preview"/);
globalThis.inCloud = () => false;
await addRefs([new File(["x"], "mask.png", {type: "image/png"})], "mask");
assert.doesNotMatch(drawShapes(unsized), /id="image-preview"/);
unref("image", "mask", 0);
await addRefs([new File(["x"], "wide.png", {type: "image/png"})], "image");
assert.doesNotMatch(drawShapes(unsized), /id="image-preview"/);
drawRefs(unsized);
assert.equal(S.values[unsized.id]?.width, undefined);
pickSize(unsized, {shape: 1});
assert.deepEqual(S.values[unsized.id], {width: 1024, height: 1024});
// Only a width was typed: a picture still does not shrink to the smallest side.
Object.assign(S, {values: {[unsized.id]: {width: 512}}, before: {}, image: {model: unsized.id, refs: {}}});
await addRefs([new File(["x"], "wide.png", {type: "image/png"})], "image");
drawRefs(unsized);
assert.ok(S.values[unsized.id].height > 64);

// A second picture takes the place of the first: a mask is only what was put in the mask's place.
const zimage = manifest("z-image-turbo");
S.manifests[zimage.id] = zimage;
Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: zimage.id, refs: {}}});
assert.match(drawShapes(zimage), /id="image-preview"/);
assert.doesNotMatch(drawShapes(zimage), /id="image-preview" checked/);
globalThis.inCloud = () => true;
assert.doesNotMatch(drawShapes(zimage), /id="image-preview"/);
globalThis.inCloud = () => false;
for (const name of ["first.png", "second.png"]) await addRefs([new File(["x"], name, {type: "image/png"})]);
assert.doesNotMatch(drawShapes(zimage), /id="image-preview"/);
assert.deepEqual(Object.keys(S.image.refs), ["image"]);
assert.deepEqual(S.image.refs.image.map(ref => ref.name), ["second.png"]);
for (const role of ["image", "mask"]) if (S.image.refs[role]) unref("image", role, 0);
assert.match(drawShapes(zimage), /id="image-preview"/);

// A download only starts generation for the same draft. A file choice counts even while decoding.
S.runOn = {};
element.value = "a boat";
const beforeText = sameDraftAfterDownload();
assert.ok(beforeText());
element.value = "another boat";
assert.ok(!beforeText());
const beforeSize = sameDraftAfterDownload();
pickSize(zimage, {count: 2});
assert.ok(!beforeSize());
const beforeDevice = sameDraftAfterDownload();
S.runOn[zimage.id] = "cpu";
assert.ok(!beforeDevice());
delete S.runOn[zimage.id];

// A slow first picture cannot replace the newer choice or come back after that choice is removed.
for (const remove of [false, true]) {
  const decode = globalThis.createImageBitmap;
  const first = new File(["a"], "first.png", {type: "image/png"});
  let finishFirst;
  globalThis.createImageBitmap = file => file === first ? new Promise(resolve => { finishFirst = resolve; }) : decode(file);
  const beforeFile = sameDraftAfterDownload();
  const pending = addRefs([first], "image");
  assert.ok(!beforeFile());
  await addRefs([new File(["b"], "second.png", {type: "image/png"})], "image");
  assert.deepEqual(S.image.refs.image.map(ref => ref.name), ["second.png"]);
  const withFile = sameDraftAfterDownload();
  if (remove) unref("image", "image", 0);
  assert.equal(withFile(), !remove);
  finishFirst({width: 100, height: 1600, close() {}});
  await pending;
  globalThis.createImageBitmap = decode;
  assert.deepEqual((S.image.refs.image ?? []).map(ref => ref.name), remove ? [] : ["second.png"]);
  if (!remove) unref("image", "image", 0);
}

// A model that takes its size from the picture is not given one.
const edits = manifest("flux-2-klein-4b");
S.manifests[edits.id] = edits;
Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: edits.id, refs: {}}});
await addRefs([new File(["x"], "wide.png", {type: "image/png"})]);
assert.deepEqual(S.values[edits.id] ?? {}, {});
unref("image", "image", 0);

// A picture made here, added to be worked from while its own seed is still set: that seed would give the picture back.
const madeWith = seed => {
  const data = Buffer.concat([Buffer.from("multimodal\0\0\0\0\0"), Buffer.from(JSON.stringify({model: klein.id, prompt: "a kite", settings: {seed}}))]), head = Buffer.alloc(8);
  head.writeUInt32BE(data.length);
  head.write("iTXt", 4);
  return new File([Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), head, data, Buffer.alloc(4)], "made.png", {type: "image/png"});
};
// A saved picture can finish reading its settings after a newer picture restored its own.
S.models.set(klein.id, klein);
Object.assign(S, {kind: "image", image: {model: klein.id, refs: {}}, values: {}});
element.value = "";
let finishRead;
const older = takeFiles([{arrayBuffer: () => new Promise(resolve => { finishRead = resolve; })}]);
await takeFiles([madeWith(37)]);
assert.equal(S.values[klein.id].seed, 37);
finishRead(await madeWith(28).arrayBuffer());
await older;
assert.equal(S.values[klein.id].seed, 37);

// The first picture may also be an ordinary input to a single-file slot.
for (const decodeFirst of [true, false]) {
  S.image = {model: zimage.id, refs: {}};
  S.values = {};
  element.value = "";
  const decode = globalThis.createImageBitmap;
  let finish;
  globalThis.createImageBitmap = () => new Promise(resolve => { finish = resolve; });
  const files = [new File(["x"], "first.png", {type: "image/png"})];
  if (!decodeFirst) files.push(new File(["y"], "other.png", {type: "image/png"}));
  const first = addRefs(files, "image");
  globalThis.createImageBitmap = decode;
  const second = takeFiles([madeWith(43)], "image");
  if (!decodeFirst) await second;
  finish({width: 200, height: 100});
  await Promise.all([first, second]);
  assert.equal(S.values[klein.id]?.seed, 43);
  assert.equal(S.image.refs.image?.length ?? 0, 0);
}

// A typed seed is text, a restored one a number; the page says when it clears one.
for (const [kind, seed, left] of [["image", 7, undefined], ["image", "7", undefined], ["image", 8, 8], ["image", "", ""], ["video", 7, 7]]) {
  const m = kind === "image" ? klein : wan;
  Object.assign(S, {kind, values: {[m.id]: {seed}}, before: {}, [kind]: {model: m.id, refs: {}}});
  notes.length = 0;
  await addRefs([madeWith(seed === "" ? 0 : 7)], "image");
  assert.equal(S.values[m.id].seed, left, `${kind} with seed ${seed}`);
  assert.equal(notes.length, left === undefined ? 1 : 0, `${kind} with seed ${seed}`);
  unref(kind, "image", 0);
}

// A page with work to do asks before it is left.
assert.ok(!reload());
Object.assign(S, {kind: "video", takes: [], runOn: {}});
S.video.refs = {};
element.value = "a kite";
await create();
assert.ok(reload());

// A picture behind a video says what it waits for; the video screen is not the one on show.
const stage = {contains: () => false};
Object.assign(globalThis, {current: () => S.takes.at(-1), $: query => query === "img" || query === "#stage canvas" ? null : query === "#stage" ? stage : element});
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
// A last frame added while preparing the first belongs to the next video.
S.video = {model: distilled.id, refs: {image: [{name: "first.png", blob: new Blob(["a"])}]}};
Object.assign(S, {kind: "video", takes: []});
element.value = "first frame only";
const preparing = create();
S.video.refs.end_image = [{name: "next.png", blob: new Blob(["b"])}];
await preparing;
assert.deepEqual(Object.keys(S.takes.at(-1).refs), ["image"]);

S.models.set(klein.id, klein);
S.takes = [];
await attach();
Object.assign(S, {picked: {}, runOn: {}});
Object.assign(globalThis, {params: () => ({width: S.values[klein.id].width, height: S.values[klein.id].height}), useDevice: async () => {}, has: () => true, loadPictures: async () => {}});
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

// A confirmed failure gets one retry of the same request. A fresh copy of the page: the queue above never ends.
const page = await import("data:text/javascript," + encodeURIComponent(source + "\n// a second page"));
let active, tileTop = 0, loaded, scrolled = 0;
const node = () => ({focus() { active = this; }, scrollIntoView() { scrolled++; }, getBoundingClientRect: () => ({top: tileTop, bottom: tileTop + 100})});
const prompt = node(), message = node(), pick = node(), stop = node(), retry = node();
let drawnAtFocus; // what the stage showed when a focus that may scroll reached the tile
pick.focus = options => { active = pick; if (!options?.preventScroll) drawnAtFocus = panel.innerHTML; };
const view = {getBoundingClientRect: () => ({top: 0, bottom: 700})};
const panel = {innerHTML: "", contains: x => [message, stop, retry].includes(x)};
const inPanel = query => query === "img" ? panel.innerHTML.includes("<img") ? {addEventListener: (_, listener) => loaded = listener} : null
  : query.includes("#picture-failure") && panel.innerHTML.includes('id="picture-failure"') ? message
  : panel.innerHTML.includes('data-tool="retry"') ? retry : panel.innerHTML.includes('data-tool="cancel"') ? stop : null;
const row = {contains: x => x === pick, replaceWith() {}};
const bodies = [], answers = [];
Object.assign(globalThis, {
  $: (query, root) => root === panel ? inPanel(query) : root ? query === "img" ? null : pick : query === "#stage" ? panel : query === "#text" ? prompt
    : query === "#picture-failure" ? message : query.startsWith("#t-") ? pick : query === "#create" || query === "#results" ? view : element,
  document: {getElementById: () => row, createElement: () => ({setAttribute() {}}), querySelectorAll: () => [], get activeElement() { return active; }},
  requestAnimationFrame: draw => draw(), current: () => S.takes.find(t => t.id === S.on), select: take => { S[S.kind].on = take?.id; page.drawStage(); },
  manifest: async () => zimage, base64: bytes => Buffer.from(bytes).toString("base64"), keep: async () => {}, soundOf: async () => new Blob(["x"]), clock: () => "0 s",
  params: () => ({width: 512, height: 512}), api: async (_, {body}) => { bodies.push(JSON.stringify(body)); return answers.shift()(); },
  eventsOf: async function* (events) { yield* events; },
});
Object.defineProperty(S, "on", {get: () => S[S.kind].on});
Object.assign(S, {kind: "image", takes: [], runOn: {}, values: {}, before: {}, image: {model: zimage.id, refs: {image: [{name: "a.png", blob: new Blob(["x"])}]}}});
const settle = () => new Promise(done => setTimeout(done, 20));
const failure = () => [{type: "error", error: {code: "media_generation_failed", message: "Out of memory."}}];
const make = async answer => { answers.push(answer); prompt.value = "a cliff"; await page.create(); await settle(); return S.takes.at(-1); };

// Focus on Cancel when it fails goes to the error, so an Enter meant to cancel does not retry.
const take = await make(() => { active = stop; return failure(); });
assert.equal(active, message);
assert.match(panel.innerHTML, /Out of memory[^]*data-tool="retry"[^]*data-tool="dismiss-failure"/);
answers.push(failure);
page.usePicture(take, "retry");
assert.ok(page.picturesBusy());
page.usePicture(take, "retry"); // a second press is ignored
await settle();
assert.ok(!page.picturesBusy());
assert.equal(bodies.length, 2);
assert.equal(bodies[1], bodies[0]);
assert.ok(!S.takes.includes(take), "a failed retry is not offered again");

const unwanted = await make(failure);
active = retry;
page.usePicture(unwanted, "dismiss-failure");
assert.ok(!S.takes.includes(unwanted));
assert.equal(active, prompt);
assert.equal(bodies.length, 3);

// The focused tile is brought back after its picture loads, only if some of it was still in view when the retry ended.
// Firefox does not scroll a partly visible element on focus(), so a clipped tile needs the reveal too.
for (const [top, reveals] of [[500, 1], [650, 1], [800, 0]]) {
  const again = await make(failure);
  answers.push(() => { tileTop = top; return [{b64_json: "eA=="}]; });
  [active, loaded, scrolled] = [retry, null, 0];
  page.usePicture(again, "retry");
  await settle();
  assert.ok(again.done);
  assert.match(drawnAtFocus, /data-tool="cancel"/, "the running stage pushes the tile down, so it is focused after");
  loaded?.();
  assert.equal(scrolled, reveals, `tile at ${top}`);
}

// A failed local clip keeps its prepared frame and seed even after the form changes.
const imageMocks = {manifest: globalThis.manifest, params: globalThis.params, placed: globalThis.placed};
Object.assign(S, {kind: "video", takes: [], video: {model: wan.id, refs: {image: [{name: "kite.png", blob: new Blob(["x"])}]}}});
Object.assign(globalThis, {
  manifest: async () => wan, params: () => ({width: 768, height: 448, frames: 49, seed: 42}),
  placed: (m, set) => ({name: m.name, set, device: "cuda:0"}),
});
const failedClip = await make(failure);
assert.match(panel.innerHTML, /Out of memory[^]*data-tool="retry"/);
const original = bodies.at(-1);
assert.equal(JSON.parse(original).params.seed, 42);
assert.ok(JSON.parse(original).inputs.image);
prompt.value = "a different clip";
S.video.refs = {};
globalThis.params = () => ({seed: 99});
answers.push(failure);
const beforeRetry = bodies.length;
page.usePicture(failedClip, "retry");
page.usePicture(failedClip, "retry");
await settle();
assert.equal(bodies.length, beforeRetry + 1);
assert.equal(bodies.at(-1), original);
assert.ok(!S.takes.includes(failedClip));
assert.equal(prompt.value, "a different clip");
await make(() => [{step: 1, steps: 2}]);
assert.equal(S.takes.length, 0, "a lost connection never offers a retry");
S.kind = "image";
Object.assign(globalThis, imageMocks);

// "Unknown" is only for an answer that had started.
for (const [answer, said] of [
  [() => { throw {message: "The server is not answering."}; }, "The server is not answering."],
  [() => [{step: 1, steps: 2}], "The picture outcome is unknown."],
]) {
  await make(answer);
  assert.equal(S.image.problem.message, said);
}

// Qwen previews are opt-in for one local text-to-image request.
const success = () => [{b64_json: "eA=="}];
for (const id of ["qwen-image-2.1", "qwen-image-2.1-turbo"]) {
  const m = manifest(id);
  S.manifests[id] = m;
  globalThis.manifest = async () => m;
  S.image = {model: id, refs: {}};
  assert.match(page.drawShapes(m), /id="image-preview"/);
  assert.doesNotMatch(page.drawShapes(m), /id="image-preview" checked/);
  page.setPreview(true);
  await make(success);
  const body = JSON.parse(bodies.at(-1));
  assert.equal(body.model, id);
  assert.equal(body.preview, true);
  assert.equal(body.params.stream, true);
  await make(success);
  assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);
  globalThis.inCloud = () => true;
  assert.doesNotMatch(page.drawShapes(m), /id="image-preview"/);
  globalThis.inCloud = () => false;
  page.setPreview(true);
  S.image.refs.image = [{name: "kite.png", blob: new Blob(["x"])}];
  assert.doesNotMatch(page.drawShapes(m), /id="image-preview"/);
  await make(success);
  assert.ok(JSON.parse(bodies.at(-1)).inputs.image);
  assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);
}

// FLUX.2 uses a square preview at automatic size. A retry or a repeat needs no preview.
S.models.set(unsized.id, unsized);
S.image = {model: unsized.id, refs: {}};
globalThis.manifest = async () => unsized;
globalThis.params = () => ({});
page.setPreview(true);
let running;
const failedPreview = await make(() => { running = panel.innerHTML; return failure(); });
assert.match(running, /canvas width="1024" height="1024"/);
assert.equal(JSON.parse(bodies.at(-1)).preview, true);
assert.doesNotMatch(page.drawShapes(unsized), /id="image-preview" checked/);
answers.push(success);
page.usePicture(failedPreview, "retry");
await settle();
assert.equal(failedPreview.done, true);
assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);
answers.push(success);
page.usePicture(failedPreview, "again");
await settle();
assert.notEqual(S.takes.at(-1), failedPreview);
assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);

// The Images and Video screens have separate opt-ins. Only supported local text-to-video models offer a still.
page.setPreview(true);
Object.assign(S, {kind: "video", video: {model: wan.id, refs: {}}});
assert.match(page.drawShapes(wan), /id="video-preview"/);
assert.doesNotMatch(page.drawShapes(wan), /id="video-preview" checked/);
assert.match(page.drawShapes(distilled), /id="video-preview"/);
assert.match(page.drawShapes(manifest("ltx-2.5-dev")), /id="video-preview"/);
assert.doesNotMatch(page.drawShapes({...distilled, id: "other"}), /id="video-preview"/);
globalThis.inCloud = () => true;
assert.doesNotMatch(page.drawShapes(distilled), /id="video-preview"/);
assert.doesNotMatch(page.drawShapes(wan), /id="video-preview"/);
globalThis.inCloud = () => false;
page.setPreview(true);
await page.addRefs([new File(["x"], "frame.png", {type: "image/png"})], "image");
assert.doesNotMatch(page.drawShapes(wan), /id="video-preview"/);
globalThis.manifest = async () => wan;
globalThis.params = () => ({width: 768, height: 448});
await make(success);
assert.ok(JSON.parse(bodies.at(-1)).inputs.image);
assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);
page.unref("video", "image", 0);
page.drawRefs(wan);
assert.doesNotMatch(page.drawShapes(wan), /id="video-preview" checked/);
S.kind = "image";
assert.match(page.drawShapes(unsized), /id="image-preview" checked/);
S.kind = "video";

// Paint a progress PNG into the selected clip's canvas, then keep only the MP4.
const stageQuery = globalThis.$, saved = [], beforePreview = draws;
globalThis.$ = (query, root) => query === "#stage canvas" ? previewCanvas : stageQuery(query, root);
globalThis.keep = async (_, file) => saved.push(file.type);
page.setPreview(true);
const clip = await make(() => {
  running = panel.innerHTML;
  return [{step: 1, steps: 2, preview_b64: "AA=="}, ...success()];
});
assert.match(running, /canvas width="768" height="448"/);
assert.match(panel.innerHTML, /<video /);
assert.equal(draws, beforePreview + 1);
assert.deepEqual(saved, ["video/mp4"]);
assert.equal(JSON.parse(bodies.at(-1)).preview, true);
assert.equal(JSON.parse(bodies.at(-1)).params.stream, true);
assert.ok(clip.done && !Object.hasOwn(clip, "preview"));
assert.doesNotMatch(page.drawShapes(wan), /id="video-preview" checked/);
answers.push(success);
page.usePicture(clip, "again");
await settle();
assert.notEqual(S.takes.at(-1), clip);
assert.equal(JSON.parse(bodies.at(-1)).preview, undefined);

// Only a large video on WebKitGTK needs a copy for playback. A late read must not replace another result.
const gtk = {platform: "Linux x86_64", vendor: "Apple Computer, Inc."};
const film = {paused: true, playbackRate: 1, addEventListener() {}, after(bar) { this.bar = bar; }};
Object.assign(globalThis, {
  Option: class {}, cancelAnimationFrame() {},
  document: {...document, createElement: () => ({children: [], add() {}, setAttribute() {}, append(...items) { this.children.push(...items); }})},
});
Object.defineProperty(globalThis, "navigator", {value: gtk, configurable: true});
let selected = {kind: "video", done: true}, read;
Object.assign(globalThis, {
  current: () => selected, $: query => query === "#stage" ? stage : query === "video" ? film : null,
  FileReader: class { readAsDataURL() { read = this; } },
});
const limit = 2 * 1024 * 1024;
for (const [size, vendor, platform, copy] of [
  [limit, "Apple Computer, Inc.", "Linux x86_64", false],
  [limit + 1, "Google Inc.", "Linux x86_64", false],
  [limit + 1, "Apple Computer, Inc.", "MacIntel", false],
  [limit + 1, "Apple Computer, Inc.", "Linux x86_64", true],
]) {
  Object.assign(gtk, {vendor, platform});
  globalThis.soundOf = async () => new Blob([new Uint8Array(size)], {type: "video/mp4"});
  const drawing = drawStage();
  await new Promise(setImmediate);
  assert.equal(Boolean(read), copy);
  if (copy) { read.result = "data:video/mp4;base64,AQ=="; read.onloadend(); }
  await drawing;
  assert.ok(film.controls && film.bar.hidden, "native playback stays available before metadata arrives");
  assert.match(film.src, copy ? /^data:video\/mp4/ : /^blob:/);
}
const stale = drawStage();
await new Promise(setImmediate);
selected = null;
read.result = "data:video/mp4;base64,Ag==";
read.onloadend();
await stale;
assert.equal(film.src, "data:video/mp4;base64,AQ==");

// The result keeps the sound setting used for generation, independent of the current model.
const mute = () => film.bar.children.find(child => child.title === "Mute");
globalThis.soundOf = async () => new Blob(["video"], {type: "video/mp4"});
assert.equal(clip.silent, true);
for (const [take, silent] of [
  [clip, true],
  [{model: wan.id, set: {}}, true],
  [{model: distilled.id, set: {}}, false],
  [{model: distilled.id, set: {audio: false}}, true],
  [{model: distilled.id, set: {audio: true}}, false],
]) {
  selected = {kind: "video", done: true, ...take};
  await drawStage();
  assert.equal(page.pictureFacts(selected).includes("No audio"), silent);
  assert.equal(Boolean(mute()), !silent);
  if (!silent) {
    mute().onclick();
    assert.equal(film.muted, true);
    mute().onclick();
    assert.equal(film.muted, false);
  }
}
selected = null;

// Trying several examples can restore the original prompt and selection. Typing starts a new draft.
{
  const use = {}, undo = {}, other = {dataset: {example: "1"}, focus() {}};
  const input = {
    value: "my draft", selectionStart: 2, selectionEnd: 5, selectionDirection: "backward",
    setRangeText(text) { this.value = text; }, setSelectionRange(...range) { this.range = range; },
    addEventListener(_, listener) { this.sync = listener; }, dispatchEvent() { this.sync(); }, focus() {},
  };
  S.kind = "image";
  const count = S.takes.length;
  stage.querySelectorAll = () => [other];
  globalThis.$ = query => query === "#stage" ? stage : query === "#text" ? input : query.endsWith("[data-undo-prompt]") ? undo
    : query.endsWith("[data-use-prompt]") ? use : other;
  await drawStage();
  assert.match(stage.innerHTML, /src="\/ui\/examples\/lake\.webp"/);
  assert.ok(undo.hidden);
  use.onclick();
  assert.match(input.value, /sailboat/);
  assert.ok(use.hidden && !undo.hidden);
  other.onclick();
  use.onclick();
  assert.match(input.value, /wooden sign that says HELLO/);
  undo.onclick();
  assert.equal(input.value, "my draft");
  assert.deepEqual(input.range, [2, 5, "backward"]);
  use.onclick();
  input.value = "a new idea";
  input.sync();
  assert.ok(undo.hidden && !use.hidden);

  S.kind = "video";
  const clips = [], query = globalThis.$;
  globalThis.$ = name => name === "video" ? film : query(name);
  globalThis.fetch = path => { clips.push(path); return new Promise(() => {}); };
  film.pause = () => {};
  await drawStage();
  assert.match(stage.innerHTML, /Silent example/);
  assert.ok(!mute());
  use.onclick();
  assert.match(input.value, /red paper kite/);
  other.onclick();
  assert.ok(!mute());
  use.onclick();
  assert.match(input.value, /apple blossoms/);
  assert.deepEqual(clips, ["/ui/examples/flight.webm", "/ui/examples/orchard.webm"]);
  assert.equal(S.takes.length, count);
}
