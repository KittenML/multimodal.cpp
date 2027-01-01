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
// A screen starts with a downloaded model, or with one that fits this computer.
{
  const parts = [source.slice(start, end), source.slice(source.indexOf("let refreshing = null;"), source.indexOf("const changingDevice =")), "refresh"];
  const first = async (models, {gpu = 11.45, ram = 17.2, saved, system = true} = {}) => {
    const S = {models: new Map(), computer: null, pulls: {}, picked: {}, values: {}, runOn: {}, manifests: {}, image: {model: saved}, speech: {}};
    const computer = {device: {id: "metal", memory_gb: gpu}, devices: [{id: "metal", memory_gb: gpu}, {id: "cpu"}], ram_gb: ram, disk_free_gb: 100};
    const api = async path => {
      if (path === "/v1/system" && !system) throw Error("not allowed here");
      return {json: async () => path === "/v1/models" ? {data: models} : computer};
    };
    const refresh = runInNewContext(parts.join("\n"), {S, api, t, console, WORDLESS: [], PICTURES: {image: 1}, FIRST_MODEL: {image: "flux"}, cloud: {},
      store: {get: key => key === "image-model" ? saved ?? null : null}, restored: null, resetPreview() {}, manifest: async () => {}, findVoices: async () => {},
      $: () => ({}), drawComputer() {}, drawRows() {}, drawDock() {}, openMenu() {}});
    await refresh();
    return S.image.model;
  };
  const picture = (id, memory, extra) => model(id, "image", memory, {device: "metal", devices: ["metal"], ...extra});
  const flux = picture("flux", 13.2), klein = picture("flux", 10.5), other = picture("other", 5), larger = picture("larger", 30);
  assert.equal(await first([other, flux]), "other");
  assert.equal(await first([other, klein]), "flux");
  assert.equal(await first([other, flux], {gpu: 48}), "flux");
  assert.equal(await first([larger, flux]), "flux"); // nothing fits
  assert.equal(await first([other, {...flux, pulled: true, pulled_precisions: ["q8"]}]), "flux");
  assert.equal(await first([other, flux], {saved: "flux"}), "flux");
  assert.equal(await first([other, flux], {system: false}), "flux");
  // A Mac gets a model that fits whole first, then one that reads weights from its files, and with 8 GB only the first kind.
  const streamed = (id, memory) => { const m = picture(id, memory); m.precisions[0].minimum_memory_gb = 2.6; return m; };
  assert.equal(await first([streamed("other", 12.2), picture("smaller", 11), flux]), "smaller");
  assert.equal(await first([streamed("larger", 20), streamed("other", 12.2), flux]), "other");
  assert.equal(await first([streamed("other", 12.2), flux], {gpu: 5.73, ram: 8.6}), "flux");
  assert.equal(await first([streamed("other", 12.2), streamed("flux", 13.2)]), "flux"); // it runs here, so it stays
}

const large = model("large", "image", 20), small = model("small", "image", 3), smaller = model("smaller", "image", 2), other = model("other", "speech", 1);
const S = {models: new Map([large, small, smaller, other].map(m => [m.id, m])), computer: {device: {id: "cpu"}, ram_gb: 8, disk_free_gb: 100}, pulls: {}, picked: {}, values: {}, manifests: {}, runOn: {}, image: {model: "large"}, speech: {model: "other"}, transcription: {}, video: {}};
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

// The text encoder that was chosen decides what is downloaded, how much that is, and whether it fits.
{
  const catalog = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8")), klein = catalog("flux-2-klein-4b");
  const own = {download_bytes: 16e9, missing_bytes: 0, memory_gb: 16}, small = {pulled: false, file_bytes: 4e9, download_bytes: 12e9, missing_bytes: 4e9, partial_bytes: 1e9, memory_gb: 12};
  const S = {models: new Map([[klein.id, {id: klein.id, device: "cuda:0", default_precision: "bf16", pulled_precisions: ["bf16"], precisions: [
    {id: "bf16", available: true, partial_bytes: 5, ...own, text_encoder: "bf16", text_encoders: {bf16: {pulled: true, file_bytes: 8e9, ...own}, q8_0: small}}, {id: "nvfp4", available: true, download_bytes: 9e9}]}]]),
    computer: {device: {id: "cuda:0", memory_gb: 12}, ram_gb: 64, disk_free_gb: 100}, pulls: {}, picked: {}, values: {}, manifests: {[klein.id]: klein}, runOn: {}};
  const page = runInNewContext(source.slice(start, end) + "\n({precisionOf, encoderField, jobOf, has, tagOf, short})", {S, store, WORDLESS: [], console, t});
  const now = () => ({fits: !page.short(S.models.get(klein.id), page.precisionOf(klein.id)), job: page.jobOf(klein.id), here: page.has(klein.id, "bf16"), missing: page.precisionOf(klein.id).missing_bytes, sent: {...page.encoderField(klein.id)}});
  assert.deepEqual(now(), {fits: false, job: "flux-2-klein-4b:bf16", here: true, missing: 0, sent: {}});
  S.values[klein.id] = {text_encoder: "q8_0"};
  assert.deepEqual(now(), {fits: true, job: "flux-2-klein-4b:bf16+q8_0", here: false, missing: 4e9, sent: {text_encoder: "q8_0"}});
  assert.equal(page.tagOf(klein.id), "bf16"); // the precision that was downloaded stays chosen
  assert.equal(page.has(klein.id, "bf16", ""), true); // a result made with the usual one
  S.picked[klein.id] = "nvfp4"; // which has no other text encoder
  assert.deepEqual([page.jobOf(klein.id), {...page.encoderField(klein.id)}], ["flux-2-klein-4b:nvfp4", {}]);
  // A server started with --text-encoder q8_0: a terminal has another one by itself, so the command names it.
  S.picked = {}; S.values = {};
  S.models.get(klein.id).precisions[0].text_encoder = "q8_0";
  assert.deepEqual([page.jobOf(klein.id), {...page.encoderField(klein.id)}], ["flux-2-klein-4b:bf16", {text_encoder: "q8_0"}]);
  S.values[klein.id] = {text_encoder: "bf16"};
  assert.deepEqual([page.jobOf(klein.id), {...page.encoderField(klein.id)}], ["flux-2-klein-4b:bf16+bf16", {text_encoder: "bf16"}]);
  // Only a smaller precision is downloaded: a text encoder that is not leaves it chosen, and is what is left to download.
  const m = S.models.get(klein.id), [usual] = m.precisions;
  Object.assign(m, {pulled_precisions: ["q4_k"], precision: "q4_k", precisions: [{...usual, text_encoder: "bf16", missing_bytes: 8e9}, {...usual, id: "q4_k", text_encoder: "bf16"}]});
  for (const [chosen, job] of [["", "flux-2-klein-4b:q4_k"], ["q8_0", "flux-2-klein-4b:q4_k+q8_0"]]) {
    S.values[klein.id] = {text_encoder: chosen};
    assert.deepEqual([page.tagOf(klein.id), page.jobOf(klein.id), page.has(klein.id, "q4_k")], ["q4_k", job, !chosen]);
  }
}
console.log("PASS the chosen text encoder");

// Save graphics memory: a model that is too large for the card fits, and its request says how.
{
  const p = {id: "q8", available: true, memory_gb: 16, offload: "8GB"}, S = {models: new Map([["klein", {id: "klein", device: "cuda:0", pulled_precisions: ["q8"], default_precision: "q8", precisions: [p]}]]),
    computer: {device: {id: "cuda:0", memory_gb: 12}, ram_gb: 64, disk_free_gb: 100}, pulls: {}, picked: {}, runOn: {}, values: {}};
  const page = runInNewContext(source.slice(start, end) + "\n({short, offloadField})", {S, store, WORDLESS: [], console, t});
  const now = () => [!page.short(S.models.get("klein"), p), page.offloadField("klein").offload];
  assert.deepEqual(now(), [false, undefined]); // off: the server's own setting
  S.values.klein = {offload: true};
  assert.deepEqual(now(), [true, "8GB"]);
  S.computer.device.memory_gb = 6; // too small for that size as well
  assert.deepEqual(now(), [false, "8GB"]);
  S.computer.device.memory_gb = 12;
  delete p.offload; // on the processor, say, where a request with it would change nothing
  assert.deepEqual(now(), [false, undefined]);
}
console.log("PASS saving graphics memory");
// A locally prepared pack can run even though the page cannot download it.
const setup = runInNewContext("needsSetup", context);
const prepared = {id: "f32", available: true, needs_conversion: true};
other.pulled_precisions = ["q8"];
assert.ok(setup(other.id, prepared));
other.pulled_precisions.push("f32");
assert.ok(!setup(other.id, prepared));
assert.ok(setup(other.id, {...prepared, available: false}));
// Speaker labels offer a diarizer that was converted on this computer, and not one that still has to be.
S.models.set("converted", model("converted", "transcription", 1, {precisions: [{...prepared, prepared: true}]}));
S.models.set("unconverted", model("unconverted", "transcription", 1, {precisions: [{...prepared, prepared: false}]}));
S.modelListings = new Map([["", S.models]]);
const offered = runInNewContext(source.slice(source.indexOf("function diarizers("), source.indexOf("// The downloaded precision that runs here")) + "diarizers", context);
assert.deepEqual(offered({id: "other", params: {diarizer: {values: ["converted", "unconverted"]}}}).map(m => m.id), ["converted"]);
S.models.delete("converted"); S.models.delete("unconverted"); delete S.modelListings;
// Without the default, the page takes the downloaded precision that the server takes for the name alone.
S.models.set("several", model("several", "speech", 1, {default_precision: "f16", precision: "q8_0", pulled_precisions: ["q4_k", "q8_0"],
  precisions: ["f16", "q4_k", "q8_0"].map(id => ({id, available: true}))}));
assert.equal(runInNewContext("tagOf", context)("several"), "q8_0");
S.models.delete("several");
// The model list says how much a download is, and nothing when the server cannot tell: never "0 MB".
const menu = source.slice(source.indexOf("const searchKey ="), source.indexOf("const MENU = {")) + "\nmodelChoices";
const unsized = model("unsized", "speech", 1), sized = model("sized", "speech", 1);
sized.precisions[0].download_bytes = 1236970700;
delete unsized.precisions[0].download_bytes;
const missing = model("no-engine", "speech", 1, {devices: [], pulled: true, pulled_precisions: ["q8"]});
Object.assign(missing.precisions[0], {available: false, missing_runner: true});
const installed = model("local", "speech", 1, {pulled: true, pulled_precisions: ["q8"]});
Object.assign(sized, {name: "Qwen3-TTS", license: "Apache-2.0", tasks: ["clone"]});
const cloud = {models: new Set(), url: ""};
const choices = runInNewContext(source.slice(start, end) + menu, {...context, esc: String, icon: () => "", inCloud: () => false, suggestions: () => [],
  KIND: {speech: "Speech"}, cloud, S: {...S, kind: "speech", models: new Map([missing, unsized, sized, installed, large].map(m => [m.id, m]))}});
const listing = choices("");
// The model that the setup screen suggests for a task is marked and listed first.
const suggesting = runInNewContext(source.slice(start, end) + menu, {...context, esc: String, icon: () => "", inCloud: () => false, suggestions: () => [{m: installed, fit: "yes"}],
  KIND: {speech: "Speech"}, cloud, S: {...S, computer: {}, kind: "speech", models: new Map([sized, installed].map(m => [m.id, m]))}})("");
assert.match(suggesting, /Good first choice/);
assert.ok(suggesting.indexOf('data-pick="local"') < suggesting.indexOf('data-pick="unsized"') || suggesting.indexOf('data-pick="local"') < suggesting.indexOf('Qwen3-TTS'), suggesting);
assert.match(listing, /<b>Qwen3-TTS<\/b><small>1\.2 GB<\/small>/);
assert.match(listing, /<b>unsized<\/b><small><\/small>/);
assert.match(listing, /Engine not installed[\s\S]*engine-note[\s\S]*data-catalog="no-engine"[^>]*><b>no-engine<\/b><small>Files on disk/);
assert.match(choices("no engine"), /Choose a model for setup instructions/);
assert.doesNotMatch(choices("local"), /engine-note/);
assert.ok(listing.indexOf('data-pick="local"') < listing.indexOf('data-catalog="sized"'));
assert.ok(listing.indexOf('data-catalog="sized"') < listing.indexOf('data-catalog="no-engine"'));
assert.equal(listing.match(/data-how-model=/g).length, 4);
assert.doesNotMatch(listing, /large/);
const result = choices("CLONE Apache 2.0 qwen_3 tts");
assert.match(result, /data-catalog="sized"/);
assert.doesNotMatch(result, /unsized|no-engine|data-pick/);
assert.match(choices("SIZED qwen"), /data-catalog="sized"/);
const elsewhere = choices("image");
assert.match(elsewhere, /No matching models in Speech/);
assert.match(elsewhere, /data-act="all-matches"/);
assert.doesNotMatch(elsewhere, /data-pick|data-catalog/);
assert.match(choices("unknown-model"), /data-act="clear-model-search"/);
cloud.url = "https://example.test";
cloud.models.add("no-engine");
assert.match(choices("no engine"), /data-pick="no-engine" data-cloud="on"/);
assert.match(choices("no engine"), /data-how-model="no-engine" data-how-cloud="on"/);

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
// "{model} should fit" never names a larger download than the one that does not fit, unless it streams its weights.
const at = source.indexOf("function advice(m)"), after = source.indexOf("const load = (p, name) =>", at);
const advise = runInNewContext(`${source.slice(start, end)}\n${source.slice(at, after)}\nadvice`, {S, store, WORDLESS: [], console, t});
const weighing = (id, memory_gb, bytes, extra = {}) => ({id, available: true, memory_gb, download_bytes: bytes, missing_bytes: bytes, ...extra});
const breeze = model("breeze", "speech", 1, {precisions: [weighing("q8", 20, 5e9), weighing("f16", 7, 9e9), weighing("q4", 4, 4e9)]});
S.models.set("breeze", breeze); S.picked.breeze = "q8"; S.computer.disk_free_gb = 100;
assert.match(advise(breeze), /q4 should fit/);
breeze.precisions.pop();
assert.doesNotMatch(advise(breeze), /should fit/);
breeze.precisions[1].streams = true;
assert.match(advise(breeze), /f16 should fit/);
delete breeze.precisions[1].streams; breeze.precisions[1].memory_measured = true;
assert.doesNotMatch(advise(breeze), /should fit/);  // one of the two figures is an estimate
breeze.precisions[0].memory_measured = true;
assert.match(advise(breeze), /f16 should fit/);
console.log("PASS larger downloads in the fit advice");
// The Precision list has what must be converted in a terminal too, and says so until it is.
{
  const listed = source.slice(source.indexOf("const usable = "), source.indexOf("// The device that runs a model which"));
  const list = source.slice(source.indexOf("const precisions = "), source.indexOf("function encoders(m)"));
  const precisions = runInNewContext(listed + list + "precisions", {t, esc: String, size: String, fitMark: () => "", withEncoder: (_, p) => p, has: (_, tag) => tag === "f16", tagOf: () => "bf16", copying: () => null});
  const html = precisions({id: "h3", name: "H3", precisions: [{id: "bf16", available: true}, {id: "f16", available: true, needs_conversion: true},
    {id: "q4_k", available: false, needs_conversion: true}, {id: "q8_0", available: true, needs_conversion: true}]});
  assert.deepEqual([...html.matchAll(/>([^<]+)<\/option>/g)].map(([, text]) => text), ["bf16", "f16", "q8_0, needs conversion"]);
}
console.log("PASS precisions that need conversion");
