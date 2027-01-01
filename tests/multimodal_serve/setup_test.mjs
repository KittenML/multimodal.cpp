// The first run: what the setup screen suggests for each task on a large card, small cards, a Mac and a processor
// alone, with the catalog's own memory figures, and how fast a download is said to be.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {t} from "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const start = source.indexOf(from), end = source.indexOf(to, start); assert.ok(start >= 0 && end > start, from); return source.slice(start, end); };
const code = [cut("const size = bytes =>", "// Offer a known-fit alternative"), cut("// The first run: a new install", "// What the model's license allows"), cut("function verdict(", "// The download of a suggestion"), "({suggestions, setupModel, verdict})"].join("\n");

const GB = 1.073741824; // the server says the catalog's GiB in GB
const catalog = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
// A model as the server lists it on this computer: a precision that the card has no room for runs on the processor.
function listed(id, c, extra = {}) {
  const m = catalog(id), device = c.device.id;
  const precisions = Object.entries(m.precisions).map(([tag, p]) => {
    const peak = p.memory_by_backend?.[device], memory = (peak?.memory_gb ?? p.memory_gb ?? 0) * GB, least = (peak?.minimum_gb ?? 0) * GB;
    return {id: tag, available: p.backends.includes(device), download_bytes: 1e9, missing_bytes: 1e9,
      ...memory && {memory_gb: memory}, ...least && least < memory && {minimum_memory_gb: least}, ...extra};
  });
  const usual = Object.keys(m.precisions).find(tag => m.precisions[tag].default_on?.includes(device)) ?? precisions.find(p => p.available)?.id ?? precisions[0].id;
  return [id, {id, kind: m.kind, device, default_precision: usual, precisions}];
}
const IDS = ["kitten-tts-2-gguf", "kitten-tts-mini-0.8", "whisper-turbo", "parakeet", "moonshine-streaming-tiny", "z-image-turbo",
  "flux-2-klein-4b", "flux-3-image-klein", "wan2.2-ti2v-5b", "wan2.1-t2v-1.3b"];
function here(id, memory, ram = 64, {extra, ids = IDS} = {}) {
  const card = {id, memory_gb: memory}, computer = {device: card, devices: [card, {id: "cpu"}], ram_gb: ram, disk_free_gb: 500};
  const models = new Map(ids.map(one => listed(one, computer, extra?.[one])));
  const page = runInNewContext(code, {S: {computer, models, pulls: {}, values: {}}, t, saves: () => "", jobOf: (id, p) => `${id}:${p.id}`,
    precisionAt: (name, tag) => models.get(name).precisions.find(p => p.id === tag)});
  const picks = Object.fromEntries(page.suggestions().map(one => [one.kind, one.fit === "no" ? "no" : `${one.m.id}:${one.p.id} ${one.fit}`]));
  return {picks, speech: page.setupModel()?.id, said: Object.fromEntries(page.suggestions().map(one => [one.kind, page.verdict(one)]))};
}

assert.deepEqual(here("cuda", 24 * GB).picks, {speech: "kitten-tts-2-gguf:q8_0 fits", transcription: "whisper-turbo:f16 fits",
  image: "z-image-turbo:bf16 fits", video: "wan2.2-ti2v-5b:mixed fits"});
assert.deepEqual(here("cuda", 16 * GB).picks, {speech: "kitten-tts-2-gguf:q8_0 fits", transcription: "whisper-turbo:f16 fits",
  image: "z-image-turbo:q8_0 fits", video: "wan2.1-t2v-1.3b:mixed fits"});
assert.deepEqual(here("cuda", 12 * GB).picks, {speech: "kitten-tts-2-gguf:q8_0 fits", transcription: "whisper-turbo:f16 fits",
  image: "z-image-turbo:q4_k fits", video: "wan2.1-t2v-1.3b:q4_k fits"});
assert.deepEqual(here("cuda", 8 * GB).picks, {speech: "kitten-tts-2-gguf:q8_0 fits", transcription: "whisper-turbo:f16 fits",
  image: "flux-3-image-klein:q4_k fits", video: "wan2.2-ti2v-5b:q4_k fits"});
// A small card: no image or video model fits it, so the large ones run on the processor, or nothing does.
const small = here("cuda", 4 * GB, 8).picks;
assert.equal(small.speech, "kitten-tts-mini-0.8:f32 fits");
assert.equal(small.image, "no");
assert.equal(small.video, "no");
assert.deepEqual(here("cpu", undefined, 32).picks, {speech: "kitten-tts-mini-0.8:f32 fits", transcription: "parakeet:q8_0 fits",
  image: "z-image-turbo:bf16 slow", video: "wan2.2-ti2v-5b:mixed slow"});
assert.equal(here("metal", 11.5, 17.2).picks.video.split(" ")[1], "slow");
assert.match(here("metal", 11.5, 17.2).picks.image, /^(z-image-turbo|flux)\S+ (fits|tight)$/);
assert.equal(here("cuda", 24 * GB).speech, "kitten-tts-2-gguf");
// A model that fits whole is said to use what it uses whole, not the least it can do with.
const [whole, least] = [{memory_gb: 6.7, minimum_memory_gb: 4.3}, {memory_gb: 4.3}];
assert.equal(here("cuda", 24 * GB, 64, {extra: {"kitten-tts-2-gguf": whole}}).said.speech.includes("6.7 GB"), true);
assert.equal(here("cuda", 24 * GB, 64, {extra: {"kitten-tts-2-gguf": least}}).said.speech.includes("4.3 GB"), true);
assert.equal(here("cuda", 24 * GB, 64, {extra: {"kitten-tts-2-gguf": {device: "cpu"}}}).speech, "kitten-tts-mini-0.8");
assert.equal(here("cuda", 24 * GB, 64, {extra: {"kitten-tts-2-gguf": {available: false}}}).speech, "kitten-tts-mini-0.8");
// A server with only some models says nothing about a task that it has no suggestion for.
assert.deepEqual(Object.keys(here("cpu", undefined, 32, {ids: ["kitten-tts-mini-0.8", "parakeet"]}).picks), ["speech", "transcription"]);
console.log("PASS one suggestion for each task");

const speed = runInNewContext(cut("const seen = {};", "const active = pull =>") + "speed", {});
const at = (ms, done, more) => speed({model: "a:b", state: "downloading", done, ...more}, ms);
assert.equal(at(0, 0), undefined);
assert.equal(at(500, 5e6), undefined); // not a second yet
assert.equal(at(1000, 1e7), 1e7);
for (const ms of [2000, 3000, 4000, 5000]) at(ms, ms * 1e4);
assert.equal(at(6000, 8e7), (8e7 - 3e7) / 3000 * 1000); // the last three seconds
assert.equal(at(6100, 8e7, {retrying: true}), undefined);
assert.equal(at(9000, 8e7), undefined); // it starts again
console.log("PASS the speed of a download");

// Processor threads under Settings: a count that the server has goes with what this browser starts.
const counted = (stored, computer, precision = {}) => runInNewContext(cut("const threadCount = ", "\nfunction deviceName") + "[threadCount(), JSON.stringify(threadField('m'))]", {
  S: {computer}, store: {get: () => stored}, precisionOf: () => precision,
});
assert.equal(counted("8", {max_threads: 16}, {threads: false})[1], "{}"); // an engine without a count: nothing is named
assert.deepEqual([...counted("8", {max_threads: 16})], [8, '{"threads":8}']);
assert.equal(counted("", {max_threads: 16})[0], 0); // Automatic
assert.equal(counted(null, {max_threads: 16})[0], 0);
assert.equal(counted("20", {max_threads: 16})[0], 0); // more than this server has
assert.equal(counted("8", {max_threads: 16, threads: 8})[0], 0); // the server's own --threads
assert.equal(counted("8", {})[0], 0); // a server that others reach names no count
assert.equal(counted("8", undefined)[0], 0);
const sent = runInNewContext(cut("const sentDevice = ", "\n") + "JSON.stringify(sentDevice({model: 'a', threads: 4}))", {S: {models: new Map()}});
assert.equal(sent, '{"threads":4}');
const row = (max_threads, chosen) => runInNewContext(cut("function threadsRow()", "async function openSettings") + "threadsRow()", {
  S: {computer: {max_threads}}, threadCount: () => chosen, automatic: ["Kokoro: 8"], esc: text => text, t: (text, value) => text.replace("{0}", value),
});

// An iPhone reports no memory and cannot manage models through HTTP.
{
  const S = {computer: {device: {id: "iphone", name: "iPhone Metal"}}, page: "create", models: new Map()};
  const el = {focus() {}}, body = {classList: {toggle() {}}};
  let html = "", suggestionCalls = 0;
  const {openSetup} = runInNewContext(cut('let setup = ""', '// What stays here and what goes online.') + '\n({openSetup})', {
    S, t, esc: text => text, $: () => el, document: {body}, PAGES: {create: ["Speech"]}, TALK: {create: "Speech"},
    store: {get: () => null}, suggestions: () => { suggestionCalls++; throw Error("unexpected suggestions"); },
    swap: (_, text) => { html = text; }, size: n => String(n),
  });
  await openSetup(false);
  assert.equal(suggestionCalls, 0);
  assert.match(html, /Manage iPhone models/);
  assert.match(html, /data-setup="skip"/);
  assert.doesNotMatch(html, /data-setup="download|data-setup="all/);
  await openSetup(true);
  assert.match(html, /data-setup="close"/);
}
console.log("PASS iPhone setup without memory or HTTP downloads");

assert.equal(row(undefined, 0), "");
assert.match(row(4, 2), /<select id="setup-threads"[^>]*><option value="">Automatic<\/option><option>1<\/option><option selected>2<\/option><option>3<\/option><option>4<\/option><\/select>/);
assert.match(row(4, 0), /Automatic takes, by model: Kokoro: 8\./);
console.log("PASS the processor threads that this browser asks for");

// A server started with --device iphone reports the fixed route in /v1/system
// and leaves the request-level device choices in /v1/models empty.
{
  const phone = {id: "iphone", name: "iPhone Metal"}, m = {id: "whisper-turbo", name: "Whisper Turbo", device: "iphone", devices: []};
  const S = {computer: {device: phone}, models: new Map([[m.id, m]]), model: m.id, page: "transcribe", kind: "transcription",
    transcription: {}, runOn: {}, pulls: {}};
  const p = {id: "f16", available: true};
  const button = {setAttribute() {}};
  const {drawTarget, hardwareMenu} = runInNewContext(cut("function targetInfo()", "async function selectHardware") + "({drawTarget, hardwareMenu})", {
    S, t, esc: text => text, $: () => button, inCloud: () => false, precisionOf: () => p, placeOf: m => m.device,
    changingDevice: () => false, PICTURES: {}, jobOf: id => id, active: () => false, blocked: p => !p.available, setupLabel: () => "Unavailable",
    gpuNote: () => "", deviceName: id => id,
  });
  drawTarget();
  assert.equal(button.textContent, "iPhone");
  assert.equal(button.title, "Whisper Turbo on iPhone");
  assert.match(hardwareMenu(), /This server uses an iPhone/);
  assert.doesNotMatch(hardwareMenu(), /compatible engine|data-hardware=/);
  p.available = false;
  assert.match(hardwareMenu(), /This precision cannot run on the iPhone/);
  p.missing_runner = true;
  assert.match(hardwareMenu(), /Engine not installed on this server/);
  S.computer = {device: {id: "cpu", name: "Processor"}};
  m.device = "cpu";
  m.devices = ["cpu"];
  p.available = true;
  p.missing_runner = false;
  drawTarget();
  assert.equal(button.textContent, "CPU");
  assert.match(hardwareMenu(), /data-hardware="cpu"/);
}
