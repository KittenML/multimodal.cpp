// The Images and Video screens (tools/multimodal/ui/pictures.js): sizes and the queue. What the file imports stands in as globals.
import assert from "node:assert/strict";
import {File} from "node:buffer"; // not a global before Node 20
import {readFileSync, readdirSync} from "node:fs";
import "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/pictures.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const manifest = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
const distilled = manifest("ltx-2.5-distilled");
const wan = manifest("wan2.2-ti2v-5b");
const S = {values: {}, before: {}, manifests: {[distilled.id]: distilled, [wan.id]: wan}, models: new Map([[distilled.id, distilled], [wan.id, wan]])};
const choose = async id => { S.video.model = id; };
Object.defineProperty(S, "screen", {get: () => S.kind});
Object.assign(globalThis, {screenOf: take => take.kind, openHash() {}, hashOf: () => "", S, choose, drawBox() {}, drawDock() {}, value: (m, name) => S.values[m.id]?.[name] ?? m.params[name].default ?? ""});
// Enough of a page to queue a result: the elements take anything, and a model that is asked for never arrives.
const notes = [], listeners = {}, element = {value: "a kite", textContent: "", prepend() {}, scrollIntoView() {}, focus() {}, contains: () => false, closest: () => null, parentNode: {insertAdjacentHTML() {}}, style: {}, firstChild: {}};
Object.assign(globalThis, {
  $: query => query === "img" || query === "#stage canvas" ? null : element, document: {getElementById: () => null, createElement: () => ({}), querySelectorAll: () => []}, matchMedia: () => ({matches: false}),
  addEventListener: (type, listener) => listeners[type] = listener, setInterval: () => 0,
  grow() {}, keepText() {}, holds: () => element.value, note: text => notes.push(text), drawEmpty() {}, select() {}, isCold() {}, isLoading: () => false, onDevice: (m, p) => p, problem: error => error.message, manifest: () => new Promise(() => {}), params: () => ({}), placed: (m, set) => ({name: m.name, set}), where() {}, moveToCloud() {}, inCloud: () => false, precisionOf: () => ({}), letters: () => 0, keyOf: id => id, sentDevice: () => ({}),
  esc: String, icon: () => "", star: () => "", TONES: 8,
});
const {addRefs, cancelAll, create, drawRefs, drawShapes, drawStage, fromVideo, needs, paintPreview, pickModel, pickSize, pictureCommand, pictureFacts, pictureTools, resetPreview, sameDraftAfterDownload, setPreview, unref, usePicture, useSettings} = await import("data:text/javascript," + encodeURIComponent(source));
const reload = () => { let asked = false; listeners.beforeunload({preventDefault: () => asked = true}); return asked; };

// Every size the page offers is one the model takes: this one wants multiples of 64.
for (const area of [768 * 448, 1536 * 896]) for (const shape of [1, 4 / 3, 3 / 4, 16 / 9, 9 / 16]) {
  S.values = {[distilled.id]: {width: area / 448, height: 448}};
  pickSize(distilled, {shape});
  const {width, height} = S.values[distilled.id];
  assert.ok(width % 64 === 0 && height % 64 === 0, `${width} x ${height} for ${shape}`);
}

// Nor is one larger than a picture of an H.264 video, 36,864 blocks of 16x16 pixels, and a kept one loses height.
for (const m of [distilled, wan]) {
  Object.assign(S, {kind: "video", video: {model: m.id, refs: {}}, values: {[m.id]: {width: 4096, height: 4096}}});
  drawShapes(m);
  assert.deepEqual(S.values[m.id], {width: 4096, height: 2304, ...S.values[m.id].frames && {frames: S.values[m.id].frames}});
  for (const shape of [1, 4 / 3, 3 / 4, 16 / 9, 9 / 16]) {
    pickSize(m, {shape});
    const {width, height} = S.values[m.id];
    assert.ok(width * height <= 36864 * 256 && width * height > 36864 * 256 * .9, `${width} x ${height} for ${shape}`);
    S.values[m.id] = {width: 4096, height: 2304};
  }
}

// A model picked with a tall first frame attached stays tall; without one it keeps its own shape.
for (const [refs, tall] of [[{image: [{url: "blob:frame"}]}, true], [{}, false]]) {
  S.values = {[distilled.id]: {width: 448, height: 768}, [wan.id]: {width: 768, height: 448}};
  S.video = {model: distilled.id, refs};
  await pickModel(wan.id);
  assert.equal(S.values[wan.id].height > S.values[wan.id].width, tall);
}

// The times of a video to change stand beside that video, not among the settings.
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

// The tables of an MP4, as far as the page reads them. `shown` is how much a trimmed one plays, in seconds.
const numbers = (...all) => { const bytes = Buffer.alloc(4 * all.length); all.forEach((n, i) => bytes.writeUInt32BE(n, 4 * i)); return bytes; };
const boxed = (name, ...parts) => { const body = Buffer.concat(parts); return Buffer.concat([numbers(body.length + 8), Buffer.from(name), body]); };
const mp4 = ({width = 512, height = 320, frames = 49, fps = 24, shown = frames / fps, codec = "avc1", curve = 1} = {}) => Buffer.concat([boxed("ftyp", Buffer.from("isom")),
  boxed("moov", boxed("mvhd", numbers(0, 0, 0, 1000, 1000 * shown)),
    boxed("trak", boxed("tkhd", numbers(0, 0, 0, 1, 0, 1000 * shown, ...Array(13).fill(0), width << 16 >>> 0, height << 16 >>> 0)), boxed("mdia", boxed("mdhd", numbers(0, 0, 0, 512 * fps, 512 * frames)),
      boxed("minf", boxed("vmhd", numbers(0)), boxed("stbl", boxed("stsd", numbers(0, 1, 105), Buffer.from(codec), Buffer.alloc(78), boxed("colr", Buffer.from("nclx"), Buffer.from([0, 1, 0, curve, 0, 1, 0]))), boxed("stsz", numbers(0, 0, frames)))))),
    boxed("trak", boxed("mdia", boxed("mdhd", numbers(0, 0, 0, 48000, 480000)), boxed("minf", boxed("smhd", numbers(0)))))),
  boxed("mdat", Buffer.alloc(64))]);

// A dropped video is the one to change: used alone, sent as it is, with the part to change. Never for its sound alone.
{
  const places = () => { drawRefs(distilled); return [...element.innerHTML.matchAll(/data-ref="(\w+)"/g)].map(([, role]) => role); };
  const film = (bytes, name = "my clip.mp4") => new File([bytes], name, {type: "video/mp4"}), clip = film(mp4()), refs = {};
  Object.assign(S, {kind: "video", takes: [], runOn: {}, values: {}, video: {model: distilled.id, refs}});
  assert.deepEqual(places(), ["image", "end_image", "audio"]);
  await addRefs([clip]);
  assert.match(S.video.problem.message, /NVIDIA/);
  assert.deepEqual(Object.values(refs).flat(), []);
  globalThis.precisionOf = () => ({changes_video: true});
  assert.deepEqual(places(), ["image", "end_image", "audio", "video"]);
  await addRefs([Object.defineProperty(new File([], "long.mp4", {type: "video/mp4"}), "size", {value: 18 * 2 ** 20 + 1})]);
  assert.match(S.video.problem.message, /too large/);
  assert.equal(S.video.refs.video, undefined);
  globalThis.createImageBitmap = async () => ({width: 768, height: 448});
  // The browser opens the video, or says why not. Its length here is also that of the sound.
  let opens = 0;
  const {OffscreenCanvas, document: page} = globalThis;
  globalThis.OffscreenCanvas = class { getContext() { return {drawImage() {}}; } async convertToBlob() { return new Blob(["x"], {type: "image/webp"}); } };
  globalThis.document = {...page, createElement: () => ({videoWidth: 512, videoHeight: 320, duration: 10, error: {code: opens}, set onloadeddata(done) { opens || setImmediate(done); }, set onerror(fail) { opens && setImmediate(fail); }})};
  // What the engine would refuse once the model is loaded is refused here: other files, damaged ones, and more pixels in
  // all frames than it takes. The frames that a trimmed video does not show do not count.
  const add = async file => { S.video.refs = {}; await addRefs([file]); return S.video.problem?.message; };
  for (const bytes of ["RIFF....AVI LIST", mp4().subarray(0, -1), boxed("ftyp", Buffer.from("isom")), ""]) assert.match(await add(film(bytes)), /could not be read as a video/);
  assert.match(await add(film(mp4({width: 1920, height: 1080, frames: 90, fps: 30}))), /too long for its size/);
  assert.match(S.video.problem.hint, /last 2.4 seconds/);
  assert.match(await add(film(mp4({frames: 700, fps: 60}))), /too long/);
  assert.equal(await add(film(mp4({width: 1080, height: 1920, frames: 73, fps: 30}))), undefined);
  assert.equal(await add(film(mp4({width: 1920, height: 1080, frames: 100, fps: 30, shown: 2.4}))), undefined);
  for (const kind of [{codec: "av01"}, {codec: "apch"}, {codec: "hvc1", curve: 16}, {codec: "hvc1", curve: 18}]) assert.match(await add(film(mp4(kind))), /cannot read this kind of video/);
  // 3: it could not decode it, 4: it does not know the format. H.265 may be good all the same.
  opens = 3;
  assert.match(await add(clip), /could not be read as a video/);
  assert.equal(await add(film(mp4({codec: "hvc1"}))), undefined);
  assert.match(drawShapes(distilled), /id="f-retake_end_time"[^>]* max="2.04" value="2.04"/);
  opens = 4;
  assert.equal(await add(clip), undefined);
  // Of a video that nobody here can read, the part goes up to the end.
  const unknown = film(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]), "day.mkv");
  assert.equal(await add(unknown), undefined);
  assert.match(drawShapes(distilled), /id="f-retake_end_time"[^>]* max="3600" value="" placeholder="End"/);
  opens = 0;
  S.video.refs = refs;
  await addRefs([clip]);
  assert.equal(S.video.problem, null);
  assert.deepEqual(places(), []);
  assert.match(element.innerHTML, /<img src="blob:[^"]*" alt="my clip.mp4">/);
  assert.match(drawShapes(distilled), /id="f-retake_start_time"[^>]* max="2.04" value="0">[^]*id="f-retake_end_time"[^>]* max="2.04" value="2.04" placeholder="End">/);
  assert.ok(fromVideo(distilled, "fps") && !fromVideo(distilled, "seed"));
  await addRefs([new File(["x"], "day.png", {type: "image/png"})]);
  assert.match(S.video.problem.message, /without other files/);
  // A part that ends before it starts is not sent.
  Object.assign(S.values[distilled.id] = {}, {retake_start_time: "1.5", retake_end_time: "0.7"});
  element.value = "a kite";
  await create();
  assert.match(S.video.problem.message, /must end after/);
  assert.equal(S.takes.length, 0);
  Object.assign(S.values[distilled.id], {retake_start_time: "0.7", retake_end_time: "9"});
  globalThis.params = () => ({seed: 5, width: 768, height: 448, frames: 49, fps: 24, strength: .75, audio: true});
  // Where only the processor runs the model, the video stays in sight and nothing goes out without it. Back again, or
  // on the other LTX-2.5, it is the one to change as before.
  globalThis.precisionOf = () => ({});
  assert.deepEqual(places(), ["image", "end_image", "audio"]);
  assert.match(element.innerHTML, /class="shot off">[^]*data-unref="video 0"[^]*With these settings, my clip.mp4 cannot be used/);
  await create();
  assert.match(S.video.problem.message, /my clip.mp4 cannot be used/);
  assert.deepEqual([S.takes.length, element.value], [0, "a kite"]);
  globalThis.precisionOf = () => ({changes_video: true});
  assert.deepEqual(places(), []);
  const dev = S.manifests["ltx-2.5-dev"] = manifest("ltx-2.5-dev"), times = m => ["retake_start_time", "retake_end_time"].map(name => S.values[m.id][name]);
  drawRefs(dev);
  assert.deepEqual(times(dev), ["0.7", "9"]);
  delete S.values[dev.id].retake_end_time;
  drawRefs(wan); // attached there too, but unused
  drawRefs(distilled);
  assert.deepEqual(times(distilled), ["0.7", undefined]);
  S.values[distilled.id].retake_end_time = "9";
  let sent;
  const {manifest: load} = globalThis;
  Object.assign(globalThis, {manifest: async () => distilled, base64: bytes => Buffer.from(bytes).toString(), api: async (_, {body}) => { sent = body; return {}; }, quote: text => `'${text}'`, jsonText: JSON.stringify, said: (text, options) => [text, ...options],
    eventsOf: async function* () { yield {b64_json: "AA==", effective: {retake: {}, fps: 30, audio: false}}; }, keep: async () => {}, drop() {}, giveBack() {}, drawPlayer() {}, amend() {}});
  await create();
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual(sent.params, {seed: 5, retake_start_time: .7, retake_end_time: 2.04, stream: true});
  assert.deepEqual(sent.inputs, {video: mp4().toString()});
  const [made] = S.takes;
  assert.deepEqual([made.width, made.height, made.fps, made.silent], [512, 320, 30, true]);
  assert.match(pictureCommand(made, distilled, "Command"), /--seed '5' --set retake_start_time='0.7' --set retake_end_time='2.04' --in video='my clip.mp4' -o/);
  // The engine's own words for a video that only it can measure name settings that the page does not show.
  globalThis.eventsOf = async function* () { yield {error: {message: "the clip is too large: choose a smaller size or fewer frames"}}; };
  element.value = "a kite";
  await create();
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual(S.video.problem, {message: "This video is too long for its size.", hint: "Make it shorter or smaller, then add it again."});
  opens = 4;
  await add(unknown);
  element.value = "a kite";
  await create();
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual([sent.params.retake_start_time, sent.params.retake_end_time], [0, 3600]);
  S.video.refs = refs;
  // Only the picture or only the sound, and the whole clip: what is unticked goes out as false. Not nothing at all.
  assert.match(drawShapes(distilled), /id="f-retake_video" data-param="retake_video" checked>[^]*id="f-retake_audio" data-param="retake_audio" checked>[^]*id="f-retake_keep_source" data-param="retake_keep_source" checked>/);
  Object.assign(S.values[distilled.id] ??= {}, {retake_audio: false, retake_keep_source: false, retake_video: true});
  assert.match(drawShapes(distilled), /data-param="retake_video" checked>[^]*data-param="retake_audio" >[^]*data-param="retake_keep_source" >/);
  element.value = "a kite";
  await create();
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual([sent.params.retake_video, sent.params.retake_audio, sent.params.retake_keep_source], [undefined, false, false]);
  assert.match(pictureCommand(S.takes.at(-1) ?? made, distilled, "Command"), /--set retake_audio='false' --set retake_keep_source='false'/);
  S.values[distilled.id].retake_video = false;
  const before = S.takes.length;
  element.value = "a kite";
  await create();
  assert.match(S.video.problem.message, /Nothing is chosen/);
  assert.equal(S.takes.length, before);
  // Its times and these go with it, and the other places are back.
  unref("video", "video", 0);
  assert.deepEqual(places(), ["image", "end_image", "audio", "video"]);
  assert.deepEqual(S.values[distilled.id], {});
  await addRefs([new File(["x"], "day.png", {type: "image/png"})]);
  assert.deepEqual(places(), ["end_image", "audio"]);
  // So is a second picture of a model that took more of them.
  S.video.refs.image.push({name: "night.png", blob: new Blob(["y"])});
  element.value = "a kite";
  await create();
  assert.match(S.video.problem.message, /night.png cannot be used/);
  Object.assign(globalThis, {OffscreenCanvas, document: page, manifest: load, precisionOf: () => ({}), params: () => ({})});
}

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

// Background removal takes no words: every added picture is a result of its own, and its file goes as it is.
{
  const cut = manifest("birefnet-lite"), sent = [], before = {...globalThis};
  // It is never the model that a screen starts with or suggests.
  assert.ok(JSON.parse(app.match(/const WORDLESS = (\[[^\]]*\])/)[1]).includes(cut.id));
  Object.assign(globalThis, {inCloud: () => false, sentDevice: take => ({device: "cuda:0", ...take.threads && {threads: take.threads}}), params: m => S.values[m.id]?.mask_only ? {mask_only: true} : {}, placed: (m, set) => ({name: m.name, set}), keyOf: id => id,
    quote: text => /^[\w.:-]+$/.test(text) ? text : `'${text}'`, curl: () => "curl", location: {origin: "http://127.0.0.1:8080"}, tool: name => name + " ",
    $: query => query === "#stage canvas" || query === "img" ? null : element, value: (m, name) => S.values[m.id]?.[name] ?? m.params[name]?.default ?? "", createImageBitmap: async () => ({width: 300, height: 200}), manifest: async () => cut, keep: async () => {}, select() {},
    api: async (path, {body}) => { sent.push([path, body]); return {}; }, eventsOf: async function* () { yield {b64_json: "AA=="}; },
    OffscreenCanvas: class { getContext() { return {drawImage() {}}; } async convertToBlob({type}) { return new Blob(["redrawn"], {type}); } }});
  S.manifests[cut.id] = cut;
  S.models.set(cut.id, cut);
  Object.assign(S, {kind: "image", takes: [], values: {}, before: {}, runOn: {}, image: {model: cut.id, refs: {}, on: null}});
  drawRefs(cut);
  assert.match(element.innerHTML, /data-ref="image"[^>]* accept="image\/\*" multiple/);
  assert.equal(drawShapes(cut), "");
  await addRefs([new File(["one"], "my dog.jpg", {type: "image/jpeg"}), new File(["two"], "cat.png", {type: "image/png"})]);
  assert.equal(S.image.problem, null);
  element.value = "words left from another model";
  await create();
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual(S.takes.map(take => [take.text, take.done, take.set]), [["my dog.jpg", true, {}], ["cat.png", true, {}]]);
  assert.deepEqual(sent.map(([path]) => path), ["/v1/images/edits", "/v1/images/edits"]);
  const form = sent[0][1];
  assert.deepEqual([...form.keys()], ["model", "device", "stream", "image"]);
  assert.deepEqual([form.get("image").name, await form.get("image").text()], ["my dog.jpg", "one"]);
  assert.equal(element.value, "words left from another model");
  S.values[cut.id] = {mask_only: true};
  await create(); // the pictures stay attached
  await new Promise(done => setTimeout(done, 20));
  assert.equal(sent.at(-1)[1].get("mask_only"), "true");
  const [mask, whole] = [S.takes.at(-1), S.takes[0]];
  assert.equal(pictureCommand(mask, cut, "Command"), "multimodal run birefnet-lite cat.png --device cuda:0 --set mask_only=true -o cat-mask.png");
  assert.equal(pictureCommand(whole, cut, "Command"), "multimodal run birefnet-lite 'my dog.jpg' --device cuda:0 -o 'my dog-cutout.png'");
  assert.equal(pictureCommand(mask, cut, "API"), "curl http://127.0.0.1:8080/v1/images/edits -F model=birefnet-lite -F device=cuda:0 -F mask_only=true -F 'image=@cat.png'");
  assert.match(pictureCommand({...mask, threads: 3}, cut, "Command"), / --threads 3 /);
  assert.match(pictureCommand({...mask, threads: 3}, cut, "API"), / -F threads=3 /);
  assert.deepEqual([pictureTools(whole), pictureTools(mask)], ["edit video save ", "edit save "]);
  // A still picture made any other way offers it, while a model that removes backgrounds is there.
  Object.assign(globalThis, {WORDLESS: [cut.id], list: kind => [...S.models.values()].filter(m => m.kind === kind)});
  const offers = take => /data-tool="cutout"/.test(pictureTools({format: "png", set: {}, ...take}));
  assert.deepEqual([offers({kind: "image"}), offers({kind: "upscale"}), offers({kind: "upscale", film: true}), offers({kind: "video"})], [true, true, false, false]);
  S.models.delete(cut.id);
  assert.equal(offers({kind: "image"}), false);
  S.models.set(cut.id, cut);
  delete globalThis.list;
  delete globalThis.WORDLESS;
  assert.doesNotMatch(pictureFacts(whole), /seed/);
  // The route reads PNG and JPEG only: what else the browser can read is sent as a PNG.
  Object.assign(S, {takes: [], values: {}, image: {model: cut.id, refs: {}, on: null}});
  await addRefs([new File(["webp"], "sign.webp", {type: "image/webp"})]);
  await create();
  await new Promise(done => setTimeout(done, 20));
  const redrawn = sent.at(-1)[1].get("image");
  assert.deepEqual([redrawn.name, redrawn.type, await redrawn.text()], ["sign.webp", "image/png", "redrawn"]);
  Object.assign(globalThis, Object.fromEntries(["value", "params", "sentDevice", "placed", "keyOf", "quote", "tool", "select", "api", "eventsOf", "inCloud", "OffscreenCanvas"].map(name => [name, before[name]])));
}

// Its ways in on Images, the button under a picture and Remove a background, choose the model for the new file only,
// Back to the prompt returns to a model that takes words, and neither it nor setup ever starts with the remover.
{
  const remover = "birefnet-lite", words = "painter", log = [], saved = {}, added = {name: "a.png"};
  const attached = {image: [1, 2], mask: [3]};
  const S = {kind: "image", image: {model: words, refs: attached}, get model() { return this.image.model; },
    models: new Map([[remover, {id: remover, kind: "image"}], [words, {id: words, kind: "image", pulled: true}]])};
  const between = (from, to) => app.slice(app.indexOf(from), app.indexOf(to));
  const page = new Function("S", "list", "WORDLESS", "unref", "openHash", "where", "pickModel", "drawBox", "drawEmpty", "addRefs", "$",
    between("const remover = ", "// Downloads and loaded models") + "return {remover, writer, imagesWith}")(S,
    () => [...S.models.values()], [remover], (kind, role) => S[kind].refs[role].shift(), hash => log.push(hash), () => {},
    async id => { if (id === remover && S.image.model !== remover) S.image.words = S.image.model; S.image.model = id; }, () => {}, () => {},
    async files => { S.image.refs.image = [...files]; log.push(...files); }, query => ({hidden: query === "#text" && S.model === remover, focus: () => log.push(query)}));
  assert.equal(page.remover(), remover);
  await page.imagesWith(remover, [added]);
  // The remover has its file only, and what was attached for the prompt waits untouched. Another file replaces the first.
  assert.deepEqual([S.image.refs, S.image.kept, S.image.model, log], [{image: [added]}, attached, remover, ["images", added, "#go"]]);
  assert.deepEqual(attached, {image: [1, 2], mask: [3]});
  await page.imagesWith(remover, [{name: "b.png"}]);
  assert.deepEqual([S.image.refs.image.map(file => file.name), S.image.kept], [["b.png"], attached]);
  assert.equal(page.writer(), words);
  await page.imagesWith(page.writer(), []);
  assert.deepEqual([S.image.model, log.slice(-2)], [words, ["images", "#text"]]);
  const at = {kind: "image", model: words}, choose = new Function("S", "cloud", "otherDevice", "manifest", "findVoices", "PICTURES", "resetPreview", "store", "WORDLESS", "refRole", "stopMic",
    between("async function choose(", "// Background removal is offered") + "return choose")({image: at, deviceChange: null, models: S.models},
    {models: new Map()}, () => "", async () => ({}), async () => {}, {image: 1}, () => {}, {set: (key, value) => saved[key] = value}, [remover], () => true, () => {});
  await choose(remover);
  assert.deepEqual([at.model, at.words, saved], [remover, words, {}]);
  await choose(words);
  assert.deepEqual(saved, {"image-model": words});
  assert.doesNotMatch(between("const PICKS = ", "const memoryNeed"), /birefnet/);
}

// Picking a model with words again, by the list or by Back to the prompt, brings its pictures back.
{
  const chosen = globalThis.choose, waiting = {image: [{name: "kept.png"}]};
  globalThis.choose = async id => { S.image.model = id; };
  Object.assign(globalThis, {WORDLESS: ["birefnet-lite"]});
  S.models.set("birefnet-lite", manifest("birefnet-lite"));
  S.models.set(klein.id, klein);
  Object.assign(S, {kind: "image", values: {}, before: {}, image: {model: klein.id, refs: {image: []}, kept: waiting}});
  await pickModel("birefnet-lite");
  assert.equal(S.image.kept, waiting);
  await pickModel(klein.id);
  assert.deepEqual([S.image.refs, S.image.kept], [waiting, null]);
  globalThis.choose = chosen;
  delete globalThis.WORDLESS;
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
const madeWith = (seed, model = klein.id, more) => {
  const data = Buffer.concat([Buffer.from("multimodal\0\0\0\0\0"), Buffer.from(JSON.stringify({model, prompt: "a kite", settings: {seed, ...more}}))]), head = Buffer.alloc(8);
  head.writeUInt32BE(data.length);
  head.write("iTXt", 4);
  return new File([Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), head, data, Buffer.alloc(4)], "made.png", {type: "image/png"});
};
// Such a picture is one to work from, also while the box is empty. Its button brings its settings back, and then it leaves.
// Words that are already there stay, and so do the other pictures.
for (const m of [klein, zimage]) S.models.set(m.id, m);
{
  const {choose} = globalThis, offers = () => { drawRefs(S.manifests[S.image.model]); return [...element.innerHTML.matchAll(/data-act="use-settings" data-i="(\d)"/g)].map(([, i]) => Number(i)); };
  const plain = () => new File(["x"], "day.png", {type: "image/png"});
  globalThis.choose = async id => { S.image.model = id; };
  for (const [from, made, typed] of [[zimage.id, madeWith(37), " "], [klein.id, madeWith(37, klein.id, {width: 1024, height: 64}), "make it snow"]]) {
    Object.assign(S, {kind: "image", image: {model: from, refs: {}}, values: {}, before: {}});
    element.value = typed;
    await addRefs([plain()]);
    assert.deepEqual(offers(), []);
    if (from === zimage.id) unref("image", "image", 0);
    await addRefs([made]);
    const at = S.image.refs.image.length - 1;
    assert.deepEqual([S.image.model, offers(), element.value], [from, [at], typed]);
    await useSettings(at);
    assert.deepEqual([S.image.model, S.image.refs.image.map(ref => ref.name), S.values[klein.id].seed], [klein.id, from === zimage.id ? [] : ["day.png"], 37]);
    assert.equal(element.value, typed.trim() || "a kite");
    if (from === klein.id) assert.deepEqual([S.values[klein.id].width, S.values[klein.id].height], [1024, 64]); // not the size from before the picture
  }
  S.image = {model: zimage.id, refs: {}};
  await addRefs([madeWith(37)], "mask");
  assert.deepEqual([S.image.refs.mask.length, offers()], [1, []]); // it is no picture to work from
  element.value = "";
  globalThis.choose = choose;
}
// What a model has no place for is said, also when it has one place. A new picture alone replaces the one that is there.
{
  const ltx = manifest("ltx-2.5-dev"), files = count => Array.from({length: count}, (_, i) => new File([], `${i}.png`, {type: "image/png"}));
  for (const [m, count, stay, says] of [[klein, 12, 10, "This model takes up to 10 pictures."], [zimage, 3, 1, "This model takes one file of this kind."], [ltx, 4, 2, "This model takes up to 2 pictures."], [ltx, 2, 2]]) {
    const {kind} = m;
    S.manifests[m.id] = m;
    Object.assign(S, {kind, model: m.id, [kind]: {model: m.id, refs: {}}, values: {}, before: {}});
    await addRefs(files(count));
    assert.deepEqual([Object.values(S[kind].refs).flat().map(ref => ref.name), S[kind].problem?.message], [files(stay).map(file => file.name), says]);
  }
  const {decode} = globalThis, sounds = ["a.wav", "b.wav"].map(name => new File([], name, {type: "audio/wav"}));
  globalThis.decode = async () => {};
  Object.assign(S, {video: {model: ltx.id, refs: {}}}); // two sounds do not keep the picture out
  await addRefs([...sounds, ...files(1)]);
  assert.deepEqual([S.video.refs.audio.map(ref => ref.name), S.video.refs.image.map(ref => ref.name), S.video.problem.message], [["a.wav"], ["0.png"], "This model takes one file of this kind."]);
  globalThis.decode = decode;
  Object.assign(S, {values: {[ltx.id]: {frames: 1}}, video: {model: ltx.id, refs: {}}}); // the page before the slider could keep this
  assert.match(drawShapes(ltx), /id="frames"[^>]* min="9"[^>]* value="9"/);
  assert.equal(S.values[ltx.id].frames, 9);
  Object.assign(S, {kind: "image", model: zimage.id, image: {model: zimage.id, refs: {}}});
  await addRefs(files(1));
  await addRefs([new File([], "new.png", {type: "image/png"})]);
  assert.deepEqual([S.image.refs.image.map(ref => ref.name), S.image.problem], [["new.png"], null]);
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
  eventsOf: async function* (events) { yield* events; }, holds: () => prompt.value,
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

// From the load to the end the words name what is being done, and a step counts from its start.
{
  const usual = {querySelectorAll: document.querySelectorAll, setInterval, isCold, isLoading: globalThis.isLoading, take: S.image.refs}, said = [];
  let tell, loading;
  document.querySelectorAll = () => [{set textContent(text) { said.push(text); }}];
  Object.assign(globalThis, {setInterval: draw => { tell = draw; }, isCold: job => { job.cold = loading; }, isLoading: ({cold}) => cold && loading});
  for (const [cold, refs, words] of [
    [true, {}, ["Loading the model", "Reading the prompt"]],
    [false, {}, ["Reading the prompt"]],
    [false, {image: [{name: "a.png", blob: new Blob(["x"])}]}, ["Reading the prompt and your files"]],
    [undefined, {}, ["Starting"]], // it is busy with somebody else's request
  ]) {
    said.length = 0;
    loading = cold;
    S.image.refs = refs;
    await make(() => { tell(); if (cold) { loading = false; tell(); } return [{step: 0, steps: 2}, {step: 1, steps: 2}, {step: 2, steps: 2}, {b64_json: "eA=="}]; });
    assert.deepEqual(said.filter((text, i) => text !== said[i - 1]), [...words, "Step 1 of 2", "Step 2 of 2", "Finishing"].map(text => text + ", 0 s"));
  }
  document.querySelectorAll = usual.querySelectorAll;
  Object.assign(globalThis, {setInterval: usual.setInterval, isCold: usual.isCold, isLoading: usual.isLoading});
  S.image.refs = usual.take;
}

// "Unknown" is only for an answer that had started.
for (const [answer, said] of [
  [() => { throw {message: "The server is not answering."}; }, "The server is not answering."],
  [() => [{step: 1, steps: 2}], "The picture outcome is unknown."],
  [async function* () { yield {step: 1, steps: 2}; throw {code: "runner_unavailable", message: "The engine stopped."}; }, "The engine stopped."],
]) {
  await make(answer);
  assert.equal(S.image.problem.message, said);
}

// A smaller text encoder is named in the request and in both commands of the result, also when it is made again.
{
  const usual = {placed: globalThis.placed, quote: globalThis.quote, said: globalThis.said, has: globalThis.has, curlJson: globalThis.curlJson};
  Object.assign(S, {takes: [], image: {model: zimage.id, refs: {}}});
  Object.assign(globalThis, {placed: (m, set) => ({name: m.name, set, text_encoder: "q8_0"}), quote: String, said: (text, options) => [text, ...options], curlJson: (_, body) => body});
  const small = await make(() => [{b64_json: "eA=="}]);
  assert.equal(JSON.parse(bodies.at(-1)).text_encoder, "q8_0");
  assert.match(page.pictureCommand(small, zimage, "Command"), /^multimodal run z-image-turbo a cliff --text-encoder q8_0 /);
  assert.equal(page.pictureCommand(small, zimage, "API").text_encoder, "q8_0");
  let asked;
  S.models.set(zimage.id, zimage);
  globalThis.has = (...of) => { asked = of; return false; };
  page.usePicture({...small, key: "z-image-turbo:bf16"}, "again");
  assert.deepEqual(asked, ["z-image-turbo", "bf16", "q8_0"]);
  Object.assign(globalThis, usual);
}

// Every setting of every picture and video model, stored with another value: without a file only those listed here are sent.
// A new one either works without a file and belongs in this list, or waits for its file in needs(). With their file all are sent.
{
  const alone = new Set(["width", "height", "frames", "fps", "steps", "seed", "embed_settings", "guidance", "guidance_scale", "negative", "negative_prompt", "cfg_normalization", "cfg_truncation",
    "guidance_scale_2", "boundary_ratio", "flow_shift", "sampler", "mu", "std", "alpha", "max_sequence_length", "publisher_precision", "min_generation_area", "pack_weights", "audio", "slg_scale", "slg_start", "slg_stop"]);
  const read = new Function("PICTURES", "needs", "usesSetting", "m", "S", "value", "isRefText", "soundOnly", "copied", "refRole", app.slice(app.indexOf("const levels = "), app.indexOf("// The same settings under the names")) + "return params(m, true);");
  const other = p => p.type === "bool" ? !p.default : p.type === "string" ? "text" : p.type === "enum" ? p.values.find(v => v !== p.default) : p.max;
  const usual = {inCloud: globalThis.inCloud, value: globalThis.value, values: S.values, refs: {image: S.image.refs, video: S.video.refs}};
  globalThis.inCloud = () => false;
  globalThis.value = (m, name) => S.values[m.id]?.[name] ?? "";
  const media = readdirSync(new URL("../../models/catalog/", import.meta.url)).filter(name => name.endsWith(".json")).map(name => manifest(name.slice(0, -5))).filter(m => ["image", "video"].includes(m.kind));
  assert.ok(media.length >= 9);
  for (const m of media) {
    const all = Object.entries(m.params).filter(([, p]) => !fixed(p) && p.type !== "array").map(([name]) => name);
    S.values = {[m.id]: Object.fromEntries(all.map(name => [name, other(m.params[name])]))};
    const sent = refs => { S[m.kind].refs = refs; return Object.keys(read({image: "", video: ""}, needs, (m, name) => !fixed(m.params[name]), m, S, value, () => false, () => false, () => null, () => null)); };
    if (!m.features?.background_removal) assert.deepEqual(sent({}).filter(name => !alone.has(name)), [], `${m.id} without a file`); // it never runs without one
    const files = Object.fromEntries(Object.keys(m.inputs).filter(role => !["prompt", "video"].includes(role)).map(role => [role, [{name: role}]]));
    assert.deepEqual(new Set(sent(files)), new Set(all), `${m.id} with its files`);
  }
  Object.assign(globalThis, {inCloud: usual.inCloud, value: usual.value});
  Object.assign(S, {values: usual.values});
  [S.image.refs, S.video.refs] = [usual.refs.image, usual.refs.video];
}

// Noise levels: typed with commas, sent as numbers in place of Steps, and back with a saved picture.
{
  assert.ok(!fixed(zimage.params.sigmas));
  const read = new Function("PICTURES", "needs", "usesSetting", "m", "S", "value", "isRefText", "soundOnly", "copied", "refRole", app.slice(app.indexOf("const levels = "), app.indexOf("// The same settings under the names")) + "return params(m, true);");
  const typed = sigmas => { const set = read({image: ""}, () => "", (m, name) => !fixed(m.params[name]), zimage, S, (m, name) => name === "sigmas" ? sigmas : m.params[name].default ?? "", () => false, () => false, () => null, () => null); return [set.sigmas, set.steps]; };
  const {steps} = zimage.params;
  for (const text of ["1, 0.6, 0.2", "[1,0.6,0.2]", "1، 0.6، 0.2", "1 0.6 0.2,"]) assert.deepEqual(typed(text), [[1, .6, .2], undefined], text);
  for (const text of ["", " , "]) assert.deepEqual(typed(text), [undefined, steps.default], text);
  assert.deepEqual(typed("1, half")[0], [1, NaN]);
  Object.assign(globalThis, {inCloud: () => true, cloudTakes: () => false}); // it shows Steps and has no noise levels
  assert.deepEqual(typed("1, 0.6, 0.2"), [undefined, steps.default]);
  const things = () => read({image: ""}, () => "", () => true, {id: "flux-3-image-klein", kind: "image", params: {boxes: {type: "array"}}}, S, () => [{bbox: [0, 0, 1, 1], desc: "x"}], () => false, () => false, () => null, () => null).boxes;
  globalThis.sentBoxes = page.sentBoxes;
  assert.equal(things(), undefined);
  globalThis.inCloud = () => false;
  assert.equal(things().length, 1);

  const usual = {params: globalThis.params, quote: globalThis.quote, said: globalThis.said};
  Object.assign(S, {takes: [], values: {}, image: {model: zimage.id, refs: {}}});
  Object.assign(globalThis, {quote: text => /^[\w.=-]+$/.test(text) ? text : `'${text}'`, said: (text, options) => [text, ...options]});
  for (const wrong of [[1, NaN], [1, 0], [1.5, 1]]) {
    globalThis.params = () => ({sigmas: wrong, seed: 5});
    const before = bodies.length;
    page.setPreview(true);
    prompt.value = "a kite";
    await page.create();
    assert.match(S.image.problem.message, /Noise levels are numbers/);
    assert.deepEqual([bodies.length, prompt.value], [before, "a kite"]);
    assert.match(page.drawShapes(zimage), /id="image-preview" checked/, "nothing was made, so the choice stands");
  }
  page.setPreview(false);
  globalThis.params = () => ({sigmas: [1, .6, .2], seed: 5});
  const take = await make(() => [{b64_json: "eA=="}]);
  assert.deepEqual(JSON.parse(bodies.at(-1)).params, {sigmas: [1, .6, .2], seed: 5, stream: true});
  assert.match(page.pictureCommand(take, zimage, "Command"), / --set sigmas='\[1,0\.6,0\.2\]'/);
  globalThis.jsonText = () => "[as-the-shell-needs-it]"; // on Windows other quotes are spelled out
  assert.match(page.pictureCommand(take, zimage, "Command"), / --set sigmas='\[as-the-shell-needs-it\]'/);
  globalThis.jsonText = JSON.stringify;
  Object.assign(globalThis, usual);

  for (const [saved, back] of [[[1, .6, .2], "1, 0.6, 0.2"], [["<b>"], undefined], ["1", undefined]]) {
    Object.assign(S, {kind: "image", values: {}, image: {model: zimage.id, refs: {}}});
    prompt.value = "";
    await page.addRefs([madeWith(5, zimage.id, {sigmas: saved})]);
    await page.useSettings(0);
    assert.deepEqual([S.values[zimage.id].seed, S.values[zimage.id].sigmas], [5, back]);
  }
}

// Things and their places: shown in percent from the left, kept as the engine's [top, left, bottom, right].
{
  const percentOf = side => String(+(side * 100).toFixed(1));
  const m = manifest("flux-3-image-klein"), kite = {bbox: [.1, .2, .4, .6], desc: "red kite"};
  assert.ok(!fixed(m.params.boxes));
  S.values = {};
  Object.assign(S, {kind: "image", image: {model: m.id, refs: {}}});
  assert.doesNotMatch(page.boxList(m), /id="draw"|class="dim"/); // nothing to draw on before the first thing
  page.addBox(m);
  const first = S.values[m.id].boxes, box = () => S.values[m.id].boxes[0];
  // Every change makes a new list, because an earlier picture keeps its own.
  const change = (...args) => { for (const {bbox} of S.values[m.id].boxes) Object.freeze(bbox); S.values[m.id].boxes.forEach(Object.freeze); Object.freeze(S.values[m.id].boxes); page.setBox(m, 0, ...args); };
  for (const [side, v] of [[undefined, " red kite "], [1, "20"], [0, "10"], [3, "60"], [2, "40"]]) change(side, v);
  for (const [v, kept] of [["140", 1], ["-5", 0], ["33.333", .333], ["", .333], ["abc", .333], ["60", .6]]) { change(3, v); assert.equal(box().bbox[3], kept, v); }
  // On leaving, the field shows the side that is sent.
  for (const [v, shown] of [["140", "100"], ["", "100"], ["12.34", "12.3"], ["60", "60"]]) {
    const field = {value: v, defaultValue: percentOf(box().bbox[3])};
    page.leaveBox(m, 0, 3, field);
    assert.deepEqual([field.value, field.defaultValue, percentOf(box().bbox[3])], [shown, shown, shown], v);
  }
  page.addBox(m);
  assert.deepEqual(first, [{bbox: [.25, .25, .75, .75], desc: ""}]);
  assert.deepEqual(page.sentBoxes(S.values[m.id].boxes), [kite, ...first]);
  assert.match(page.boxList(m), /id="box-0-1"[^>]*value="20"/);
  page.removeBox(m, 0);
  assert.deepEqual(S.values[m.id].boxes, first);
  S.values[m.id].boxes = Array(63).fill(first[0]);
  assert.match(page.boxList(m), /id="box-add"/);
  page.addBox(m); // the last one that the engine takes
  assert.doesNotMatch(page.boxList(m), /id="box-add"/);
  // Drawing another one does nothing either. A picture to change lies under the things.
  const area = {...element, clientWidth: 100, clientHeight: 100, getBoundingClientRect: () => ({top: 0, left: 0, width: 100, height: 100}), insertAdjacentHTML() {}};
  const usual = {$: globalThis.$, kind: S.kind, model: S.image.model, refs: S.image.refs}, at = (x, y) => ({button: 0, isPrimary: true, pointerId: 1, clientX: x, clientY: y, target: {closest: name => name === "#draw" ? area : null, matches: () => false}});
  const draw = () => { page.startDrag(at(10, 20)); page.moveDrag(at(60, 80)); return page.endDrag(at(60, 80)); };
  globalThis.$ = () => area;
  Object.assign(S, {kind: "image"});
  Object.defineProperty(S, "model", {get: () => m.id, configurable: true});
  S.manifests[m.id] = m;
  assert.deepEqual([draw(), S.values[m.id].boxes.length], [undefined, 64]);
  page.removeBox(m, 0);
  assert.deepEqual([draw(), S.values[m.id].boxes[63]], [63, {bbox: [.2, .1, .8, .6], desc: ""}]);
  S.image.refs = {image: [{url: "blob:kite"}]};
  assert.match(page.boxList(m), /<img src="blob:kite" alt="">/);
  globalThis.$ = usual.$;
  S.image.refs = usual.refs;
  delete S.model;

  // Generate stops at a thing without words, width or height, and goes to that field.
  {
    const usual = {params: globalThis.params, $: globalThis.$}, focused = [], add = S.takes.length;
    globalThis.$ = query => query === "#text" ? {value: "a field", focus() {}} : {...element, focus() { focused.push(query); }};
    Object.assign(S, {kind: "image", image: {model: m.id, refs: {}}});
    S.manifests[m.id] = m;
    for (const [wrong, field, message] of [
      [{bbox: [0, 0, 1, 1], desc: ""}, "#box-1", "One thing in the list has no words."],
      [{bbox: [0, .3, 1, .3], desc: "a tree"}, "#box-1-3", "a tree needs a width and a height."],
      [{bbox: [0, .7, 1, .3], desc: "a tree"}, "#box-1-3", "a tree needs a width and a height."],
      [{bbox: [.5, 0, .5, 1], desc: "a tree"}, "#box-1-2", "a tree needs a width and a height."],
    ]) {
      globalThis.params = () => ({boxes: [kite, wrong], seed: 5});
      await page.create();
      assert.deepEqual([focused.pop(), S.image.problem.message, S.takes.length], [field, message, add]);
    }
    Object.assign(globalThis, usual);
  }

  S.manifests[m.id] = m;
  S.models.set(m.id, m);
  for (const [saved, back] of [[[kite], [kite]], [[{...kite, bbox: [0, 0, 2, 1]}], undefined], [[{desc: "<b>"}], undefined], [[{desc: "", bbox: "1111"}], undefined], ["1", undefined]]) {
    Object.assign(S, {kind: "image", values: {}, image: {model: m.id, refs: {}}});
    await page.addRefs([madeWith(5, m.id, {boxes: saved})]);
    await page.useSettings(0);
    assert.deepEqual([S.values[m.id].seed, S.values[m.id].boxes], [5, back]);
  }
}

// Both commands of a result say that it was made with less graphics memory.
{
  const usual = {quote: globalThis.quote, said: globalThis.said, sentDevice: globalThis.sentDevice, curlJson: globalThis.curlJson};
  Object.assign(globalThis, {quote: String, said: (text, options) => [text, ...options], sentDevice: take => ({offload: take.offload}), curlJson: (_, body) => body});
  const take = {kind: "image", key: "z-image-turbo:bf16", text: "a cliff", set: {}, refs: {}, format: "png", offload: "8GB"};
  assert.equal(page.pictureCommand(take, zimage, "Command"), "multimodal run z-image-turbo:bf16 a cliff --offload 8GB -o image.png");
  assert.equal(page.pictureCommand(take, zimage, "API").offload, "8GB");
  assert.doesNotMatch(page.pictureCommand({...take, offload: undefined}, zimage, "Command"), /offload/);
  Object.assign(globalThis, usual);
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
