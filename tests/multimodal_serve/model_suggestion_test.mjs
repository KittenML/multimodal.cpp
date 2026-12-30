// Exercise the app's actual fit and suggestion functions with controlled catalog and hardware data.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const start = source.indexOf("const list = kind =>"), end = source.indexOf("function advice(m)", start);
assert.ok(start >= 0 && end > start);
const values = new Map(), store = {get: key => values.get(key) ?? null};
const model = (id, kind, memory, extra = {}) => ({id, name: id, kind, device: "cpu", pulled: false, pulled_precisions: [], default_precision: "q8", precisions: [{id: "q8", available: true, memory_gb: memory, download_bytes: 1e9, missing_bytes: 1e9}], ...extra});
const large = model("large", "image", 20), small = model("small", "image", 3), smaller = model("smaller", "image", 2), other = model("other", "speech", 1);
const S = {models: new Map([large, small, smaller, other].map(m => [m.id, m])), computer: {device: {id: "cpu"}, ram_gb: 8, disk_free_gb: 100}, pulls: {}, picked: {}, runOn: {}, image: {model: "large"}, speech: {model: "other"}, transcription: {}, video: {}};
const context = {S, store, WORDLESS: [], console};
const suggest = runInNewContext(source.slice(start, end) + "\nmodelSuggestion", context);
const before = JSON.stringify({image: S.image, saved: [...values]});
assert.equal(suggest("image")?.id, "smaller");
assert.equal(JSON.stringify({image: S.image, saved: [...values]}), before); // advisory only
small.pulled = true; small.pulled_precisions = ["q8"];
assert.equal(suggest("image")?.id, "small"); // selected precision pulled first
values.set("image-model", "large"); assert.equal(suggest("image"), undefined);
values.set("image-model", "other"); assert.equal(suggest("image")?.id, "small"); // wrong-kind saved id
values.clear(); S.image.chosen = true; assert.equal(suggest("image"), undefined); delete S.image.chosen;
S.image.suggestionDismissed = true; assert.equal(suggest("image"), undefined); delete S.image.suggestionDismissed;
assert.equal(suggest("video"), undefined);
const computer = S.computer; S.computer = null; assert.equal(suggest("image"), undefined); S.computer = computer;
delete S.computer.disk_free_gb; assert.equal(suggest("image"), undefined); S.computer.disk_free_gb = 100;
S.computer.ram_gb = 0; assert.equal(suggest("image"), undefined); S.computer.ram_gb = 8;
large.precisions[0].memory_gb = 8; assert.equal(suggest("image"), undefined); large.precisions[0].memory_gb = 20;
large.precisions[0].memory_gb = undefined; assert.equal(suggest("image"), undefined); large.precisions[0].memory_gb = 20;
small.precisions[0].available = false; smaller.precisions[0].needs_conversion = true; assert.equal(suggest("image"), undefined);
small.precisions[0].available = true; smaller.precisions[0].needs_conversion = false;
small.precisions[0].memory_gb = undefined; smaller.precisions[0].memory_gb = undefined; assert.equal(suggest("image"), undefined);
small.precisions[0].memory_gb = 3; smaller.precisions[0].memory_gb = 2;
S.computer.disk_free_gb = .1; assert.equal(suggest("image"), undefined); S.computer.disk_free_gb = 100;
// A small alternative precision does not make the model safe if the chosen precision is too large.
small.precisions.push({id: "tiny", available: true, memory_gb: 1, download_bytes: 1e9, missing_bytes: 1e9}); small.precisions[0].memory_gb = 30;
assert.equal(suggest("image")?.id, "smaller");
S.picked.small = "tiny";
smaller.pulled = true; smaller.pulled_precisions = ["q8"];
assert.equal(suggest("image")?.id, "smaller"); // small has a cached q8, but its selected tiny precision is not cached
small.pulled_precisions = ["q8", "tiny"];
assert.equal(suggest("image")?.id, "small"); // both selected precisions cached, smaller memory wins
small.pulled_precisions = []; smaller.pulled_precisions = [];
assert.equal(suggest("image")?.id, "small"); // no selected precision cached
small.pulled_precisions = undefined; smaller.pulled_precisions = undefined;
assert.equal(suggest("image")?.id, "small"); // missing cache data is treated as not cached
S.computer.disk_free_gb = .1;
assert.equal(suggest("image"), undefined); // uncached downloads still obey disk accounting
console.log("PASS first-run model suggestion boundaries");
// A locally prepared pack can run even though the page cannot download it.
const setup = runInNewContext("needsSetup", context);
const prepared = {id: "f32", available: true, needs_conversion: true};
other.pulled_precisions = ["q8"];
assert.ok(setup(other.id, prepared));
other.pulled_precisions.push("f32");
assert.ok(!setup(other.id, prepared));
assert.ok(setup(other.id, {...prepared, available: false}));
// The model list says how much a download is, and nothing when the server cannot tell: never "0 MB".
const menu = source.slice(source.indexOf("const MENU = {"), source.indexOf("\n  code() {")) + "\n};\nMENU.model()";
const unsized = model("unsized", "speech", 1), sized = model("sized", "speech", 1);
sized.precisions[0].download_bytes = 1236970700;
delete unsized.precisions[0].download_bytes;
const listing = runInNewContext(source.slice(start, end) + menu, {...context, esc: String, inCloud: () => false, cloud: {models: new Set(), url: ""}, S: {...S, kind: "speech", models: new Map([["unsized", unsized], ["sized", sized]])}});
assert.match(listing, /<b>sized<\/b><small>1\.2 GB<\/small>/);
assert.match(listing, /<b>unsized<\/b><small><\/small>/);

// A long run is only a reason to offer Cloud for a comparable job, once. Never contact Cloud from the suggestion.
const offers = [], box = {value: "hi"}, settings = {width: 512, height: 512, steps: 3};
const prior = {key: "other:q8", done: true, text: "hello", took: 65000};
Object.assign(S, {kind: "speech", model: "other", takes: [prior], manifests: {}});
S.computer.disk_free_gb = 100;
const nudge = runInNewContext(source.slice(start, end) + source.slice(source.indexOf("function suggestCloud()"), source.indexOf('$("#cloud-cancel").onclick')) + "\nsuggestCloud",
  {...context, $: () => true, suggested: new Set(), box, params: () => settings, clock: String, offerCloud: reason => offers.push(reason)});
assert.equal(nudge(), false); // shorter than the slow run
box.value = "hello again";
prior.cloud = true;
assert.equal(nudge(), false);
prior.cloud = false;
assert.equal(nudge(), true);
assert.equal(nudge(), false);
Object.assign(S, {kind: "image", model: "smaller"});
S.takes = [{key: "smaller:q8", done: true, took: 75000, set: {...settings, steps: 4}}];
assert.equal(nudge(), false);
settings.steps = 4;
assert.equal(nudge(), true);
S.model = "large";
assert.equal(nudge(), true);
assert.match(offers.at(-1), /memory/);

// A large first image on CPU, even with ample memory. A quick local result takes precedence.
const photo = model("photo", "image", 3, {device: "cuda:0"});
S.models.set(photo.id, photo);
Object.assign(S, {kind: "image", model: photo.id, takes: []});
Object.assign(settings, {width: 1024, height: 1024, steps: 9});
assert.equal(nudge(), false);
photo.precisions[0].device = "cpu";
for (const name of ["width", "height", "steps"]) {
  settings[name]--;
  assert.equal(nudge(), false);
  settings[name]++;
}
S.takes = [{key: "photo:q8", done: true, took: 19000, set: {...settings}}];
assert.equal(nudge(), false);
S.takes.push({...S.takes[0], set: {width: 256, height: 192, steps: 3}});
assert.equal(nudge(), false); // still have a quick full-size run
S.takes.shift(); // only a small test image
assert.equal(nudge(), true);
assert.match(offers.at(-1), /image.*CPU/);
assert.equal(nudge(), false);

// Offer a choice before the first full-size CPU video, even with ample memory.
const movie = model("movie", "video", 3);
S.models.set(movie.id, movie);
Object.assign(S, {kind: "video", model: movie.id, takes: []});
Object.assign(settings, {width: 768, height: 448, frames: 9, steps: 6});
movie.precisions[0].device = "cuda:0";
assert.equal(nudge(), false);
movie.precisions[0].device = "cpu";
for (const name of ["width", "height", "frames", "steps"]) {
  const prev = settings[name];
  settings[name] = 1;
  assert.equal(nudge(), false);
  settings[name] = prev;
}
S.takes = [{key: "movie:q8", done: true, took: 19000, set: {...settings}}];
assert.equal(nudge(), false);
S.takes[0].set.frames = 1;
assert.equal(nudge(), true);
assert.match(offers.at(-1), /CPU/);
assert.equal(nudge(), false);

// Only an uninterrupted key setup can switch the current model to Cloud.
for (const action of ["save", "not now", "switch model", "choose local"]) {
  const state = {model: "one", kind: "video", page: "video", video: {cloud: false},
    models: new Map([["one", {kind: "video"}], ["two", {kind: "video"}]])};
  const ctx = {S: state, cloud: {models: new Set(state.models.keys()), key: "test"}, asking: true,
    async saveKey() {}, async pickModel() {}, drawBox() {}, drawEmpty() {}};
  const where = source.slice(source.indexOf("const where ="), source.indexOf("// Models and precisions"));
  const save = source.slice(source.indexOf("async function useKey("), source.indexOf("function drawVoices()"));
  const menu = runInNewContext(where + save + "\n({where, useKey})", ctx);
  const pending = menu.useKey("test");
  if (action === "not now") ctx.asking = false;
  if (action === "switch model") state.model = "two";
  if (action === "choose local") menu.where("one", false);
  await pending;
  assert.equal(state.video.cloud, action === "save", action);
}

// Only send the files that were visible when the Cloud dialog opened.
const offer = source.slice(source.indexOf("function offerCloud("), source.indexOf("function suggestCloud("));
for (const change of ["none", "added", "replaced", "removed", "reordered", "role", "voice"]) {
  const form = {}, dialog = {showModal() { this.open = true; }, close() { this.open = false; }};
  const nodes = {form, "#go": {dataset: {}}, "#cloud-once-key": {parentElement: {}}}, sent = [], notes = [];
  const frames = change === "added" ? [] : [{name: "a"}, {name: "b"}];
  const state = {...S, kind: change === "voice" ? "speech" : "video", ref: {}, video: {refs: {image: frames}}};
  const cloud = {models: new Set([S.model])};
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const show = runInNewContext(offer + "\nofferCloud", {
    S: state, box, store: {get() {}}, cloud, cloudDialog: dialog, $: key => nodes[key] ??= {},
    cloudReady: () => !!cloud.status, inCloud: () => false, saveKey: () => pending,
    runOnce: () => sent.push(true), note: message => notes.push(message)
  });
  show();
  form.onsubmit({preventDefault() {}});
  if (change === "added") frames.push({});
  if (change === "replaced") frames[0] = {name: "a"};
  if (change === "removed") frames.pop();
  if (change === "reordered") frames.reverse();
  if (change === "role") state.video.refs = {end_image: frames};
  if (change === "voice") state.ref = {};
  cloud.status = {};
  release();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(dialog.open, false, change);
  assert.equal(sent.length, change === "none" ? 1 : 0, change);
  assert.equal(notes.length, change === "none" ? 0 : 1, change);
}
