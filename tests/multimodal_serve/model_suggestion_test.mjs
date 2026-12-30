// Exercise the app's actual fit and suggestion functions with controlled catalog and hardware data.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {t} from "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const start = source.indexOf("const list = kind =>"), end = source.indexOf("function advice(m)", start);
assert.ok(start >= 0 && end > start);
const values = new Map(), store = {get: key => values.get(key) ?? null};
const model = (id, kind, memory, extra = {}) => ({id, name: id, kind, device: "cpu", pulled: false, pulled_precisions: [], default_precision: "q8", precisions: [{id: "q8", available: true, memory_gb: memory, download_bytes: 1e9, missing_bytes: 1e9}], ...extra});
const large = model("large", "image", 20), small = model("small", "image", 3), smaller = model("smaller", "image", 2), other = model("other", "speech", 1);
const S = {models: new Map([large, small, smaller, other].map(m => [m.id, m])), computer: {device: {id: "cpu"}, ram_gb: 8, disk_free_gb: 100}, pulls: {}, picked: {}, runOn: {}, image: {model: "large"}, speech: {model: "other"}, transcription: {}, video: {}};
const context = {S, store, WORDLESS: [], console, t};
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
