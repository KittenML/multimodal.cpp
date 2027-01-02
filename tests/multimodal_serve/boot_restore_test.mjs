// Fetch models in parallel, but do not publish model controls before saved takes are restored.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const source = readFileSync(new URL('../../tools/multimodal/ui/app.js', import.meta.url), 'utf8').replaceAll('\r\n', '\n'); // Git on Windows
const refresh = source.slice(source.indexOf('let refreshing = null;'), source.indexOf('async function useDevice('));
const boot = source.slice(source.indexOf('const withoutInputs ='), source.indexOf('drawTakes();', source.indexOf('const restored = records(')));
assert.ok(refresh.indexOf('api("/v1/models")') < refresh.indexOf('await restored;') && refresh.indexOf('await restored;') < refresh.indexOf('S.models ='));
assert.ok(boot.includes('await Promise.all([refresh(), restored])'));
const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
globalThis.screenOf = take => take.kind;
const run = new AsyncFunction('records', 'api', 'S', 'FIRST_MODEL', '$', 'list', 'manifest', 'findVoices', 'drawComputer', 'drawRows', 'drawDock', `${refresh}\n${boot}`);
for (const failed of [false, true]) {
  let release, fetches = 0, controls = 0;
  const disk = new Promise((resolve, reject) => { release = failed ? () => reject(Error('storage unavailable')) : () => resolve([{id: 17, kind: 'speech', comparisonInputs: ['private recording']}]); });
  const S = {takes: [], models: new Map(), runOn: {}, speech: {model: undefined}, manifests: {}};
  const api = async path => { if (path === '/v1/models') { fetches++; return {json: async () => ({data: [{id: 'kokoro', kind: 'speech', pulled: true}]})}; } return {json: async () => ({})}; };
  const manifest = async id => { S.manifests[id] = {id}; };
  const work = run(() => disk, api, S, {speech: 'kokoro'}, () => ({}), () => [], manifest, async () => {}, () => {}, () => {}, () => { controls++; });
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  assert.equal(fetches, 1, 'model fetch must start while storage is pending');
  assert.equal(S.models.size, 0, 'model state was published before storage resolved');
  assert.equal(controls, 0, 'actionable controls were drawn before storage resolved');
  release(); await work; await Promise.resolve();
  assert.equal(S.models.has('kokoro'), true);
  assert.equal(S.speech.on, failed ? undefined : 17);
  if (!failed) assert.deepEqual(S.takes, [{id: 17, kind: 'speech'}], 'restored history must not expose comparison inputs');
  assert.equal(S.speech.text, failed ? 'The kettle is on. Come sit down, and tell me about your trip.' : undefined);
}
console.log('PASS model fetch runs during restore without publishing controls early');

// An input event includes deleting the last character before the first screen is drawn.
const editor = source.slice(source.indexOf('function claimDraft('), source.indexOf('function show(kind)'));
const start = new Function('S', 'box', 'location', 'PAGES', 'ASK', editor + '\nreturn {claimDraft, switchDraft}');
for (const [hash,kind] of [['','speech'], ['#images','image'], ['#video','video']]) {
  for (const entry of ['typed', 'cleared', 'prefilled', 'untouched']) {
    const state = {speech: {}, image: {}, video: {}};
    const box = {value: entry === 'prefilled' ? 'Mine' : ''};
    const {claimDraft, switchDraft} = start(state, box, {hash}, {images: ['', 'image'], video: ['', 'video']}, state);
    if (entry === 'typed' || entry === 'cleared') {
      box.value = entry === 'typed' ? 'Mine' : '';
      claimDraft();
    }
    // Leaving Speech while the history read is pending saves even an empty edit.
    const restore = new AsyncFunction('records', 'refresh', 'S', 'FIRST_MODEL', boot);
    let release;
    const disk = new Promise(resolve => { release = resolve; });
    const pending = restore(() => disk, () => {}, state, {});
    if (entry !== 'untouched') switchDraft(kind === 'speech' ? 'video' : 'speech');
    release([]);
    await pending;
    const expected = entry === 'untouched' ? state[kind].text ?? '' : entry === 'cleared' ? '' : 'Mine';
    switchDraft(kind);
    assert.equal(box.value, expected, [hash,entry].join(' '));
    switchDraft(kind === 'speech' ? 'video' : 'speech');
    switchDraft(kind);
    assert.equal(box.value, expected);
  }
}

// A result keeps the device that made it. On a computer without that device, it opens on Automatic.
{
  const code = source.slice(source.indexOf("async function useDevice("), source.indexOf("async function choose("));
  const asked = [], notes = [], S = {models: new Map([["kokoro", {id: "kokoro", name: "Kokoro", devices: ["cpu"]}]]), runOn: {}};
  const useDevice = new Function("S", "location", "drawPulls", "api", "note", "t", "changingDevice", code + "return useDevice;")(
    S, {hash: "#create"}, () => {}, async path => { asked.push(path); throw Error("no such device"); }, text => notes.push(text), text => text, () => false);
  assert.notEqual(await useDevice("kokoro", "cuda:0"), false);
  assert.deepEqual([asked, notes, S.runOn], [[], [], {}]);
  assert.equal(await useDevice("kokoro", "cpu"), false); // a real switch that fails still keeps the previous choice
  assert.deepEqual(S.runOn, {});
}
console.log("PASS a saved device that is gone falls back to Automatic");

// A result made on a device that has gone since is made again without naming it: the server would answer 400.
{
  const helper = source.slice(source.indexOf("const sentDevice = "), source.indexOf("\n", source.indexOf("const sentDevice = ")));
  const remake = source.slice(source.indexOf("async function remakeLine("), source.indexOf("function editedScript("));
  const S = {models: new Map([["kokoro", {devices: ["cpu"]}]])};
  const run = new AsyncFunction("S", "manifest", "refRole", "makeLine", "take", `${helper}\n${remake}\nreturn remakeLine(take, {voice: ""}, null);`);
  for (const [device, sent] of [["cuda:7", undefined], ["cpu", "cpu"], [undefined, undefined]]) {
    const take = {model: "kokoro", key: "kokoro:f32", device, set: {}, lineEdit: {params: {}}};
    const body = await run(S, async () => ({}), () => null, (m, body) => body, take);
    assert.equal(body.device, sent, String(device));
    assert.equal("offload" in body, false);
    assert.equal((await run(S, async () => ({}), () => null, (m, body) => body, {...take, offload: "8GB"})).offload, "8GB");
  }
  for (const name of ["app.js", "pictures.js"]) // every other request goes through the same helper
    assert.doesNotMatch(readFileSync(new URL(`../../tools/multimodal/ui/${name}`, import.meta.url), "utf8"), /\{device: take\.device\}(?! : \{\})/, name);
  assert.doesNotMatch(readFileSync(new URL("../../tools/multimodal/ui/transcribe.js", import.meta.url), "utf8"), /take\.device \? \[`-/); // nor in the command that is shown
}
console.log("PASS a result from a device that is gone is made again without it");

// Editing an automatic historic Sano line must validate and send the same automatic device routing after Run on changes.
{
  const helper = source.slice(source.indexOf("const sentDevice = "), source.indexOf("\n", source.indexOf("const sentDevice = ")));
  const remake = source.slice(source.indexOf("async function remakeLine("), source.indexOf("function editedScript("));
  const checks = [], sent = [];
  const run = new AsyncFunction("S", "manifest", "refRole", "makeLine", "take", "checkSanoSpeech", `${helper}\n${remake}\nreturn remakeLine(take, {voice: ""}, null);`);
  const base = {model: "sano", key: "sano:f32 --voice hfc", set: {voice: "hfc"}, lineEdit: {params: {voice: "hfc"}}};
  const go = async take => run({models: new Map([["sano", {devices: ["cpu", "cuda:0"]}]]), runOn: {sano: "cuda:0"}},
    async () => ({id: "sano"}), () => null,
    async (_model, body) => { sent.push(body); return body; }, take,
    async (_voice, _lines, device) => checks.push(device));
  await go({...base});
  assert.deepEqual(checks, [""]);
  assert.equal("device" in sent[0], false, "automatic historic take remains automatic even with GPU currently selected");
  await go({...base, device: "cpu"});
  assert.deepEqual(checks, ["", "cpu"]);
  assert.equal(sent[1].device, "cpu", "an explicit historical device remains explicit");
}
console.log("PASS Sano replay checks the exact device routing sent for the historical take");

// A hidden tab gives its event stream back, but the server of a model run must not end while the page is open.
{
  const code = source.slice(source.indexOf("setInterval(() => { if (document.hidden)"), source.indexOf("// What a change of the language"));
  const asked = [], document = {hidden: false};
  let tick, wait;
  new Function("setInterval", "document", "fetch", code)((run, ms) => { tick = run; wait = ms; }, document, async path => { asked.push(path); throw Error("no server"); });
  tick();
  assert.deepEqual(asked, []);
  document.hidden = true;
  tick();
  assert.deepEqual([asked, wait <= 120_000], [["/health"], true]);
}
console.log("PASS a hidden tab keeps the server of a model run");

// Only the server of a model run asks for the lock that keeps a hidden tab awake, and the page takes it once.
{
  const code = source.slice(source.indexOf("let events = null"), source.indexOf("const active = pull =>")), locks = [];
  let stream;
  const follow = new Function("EventSource", "navigator", "active", "progress", "S", code + "\nreturn follow;")(
    function () { return stream = {close() {}}; }, {locks: {async request(name, {mode}) { locks.push(mode); }}}, () => true, () => {}, {pulls: {"a:b": {state: "queued"}}});
  follow();
  await stream.onmessage({data: JSON.stringify({type: "pull", model: "a:b", state: "queued"})});
  assert.deepEqual(locks, []);
  for (let i = 0; i < 2; i++) { follow(); await stream.onmessage({data: '{"type":"temporary"}'}); }
  assert.deepEqual(locks, ["shared"]);
}
console.log("PASS only the page of a model run stays awake");

// Download and generate: with another task open when the download ends, nothing starts and the page says why.
{
  const code = source.slice(source.indexOf("let events = null"), source.indexOf("const active = pull =>"));
  for (const [kind, told, from = "image"] of [["speech", true], ["video", true], ["image", false], ["image", true, "speech"], ["speech", true, "transcription"]]) {
    const notes = [], created = [], stream = {};
    const S = {pulls: {"klein:q2_k": {state: "downloading"}}, kind, page: kind === "image" ? "images" : kind, model: kind === "image" ? "klein" : "other",
      job: null, after: {key: "klein:q2_k", kind: from, ...from === "image" && {sameDraft: () => true}}, image: {cloud: false}};
    new Function("EventSource", "S", "active", "refresh", "refreshing", "drawPulls", "note", "t", "changingDevice", "jobOf", "PICTURES", "ready", "pageOf", "create",
      `${code}\nfollow();`)(function () { return stream; }, S, p => p?.state === "downloading", async () => {}, null, () => {}, text => notes.push(text), text => text,
      () => false, id => `${id}:q2_k`, {image: "", video: ""}, () => true, () => "images", () => created.push(1));
    await stream.onmessage({data: JSON.stringify({type: "pull", model: "klein:q2_k", state: "done"})});
    assert.deepEqual([notes.length === 1, created.length], [told, told ? 0 : 1], `${from}, now ${kind}`);
    if (told) assert.match(notes[0], from === "transcription" ? /Open Transcribe/ : /press Generate/);
  }
}
console.log("PASS a finished download says so on another task");

// Finishing a download refreshes preview availability for the selected speech model only.
{
  const code = source.slice(source.indexOf("let events = null"), source.indexOf("const active = pull =>"));
  for (const [kind, model, state, expected] of [["speech", "kokoro", "done", 1], ["speech", "other", "done", 0], ["image", "kokoro", "done", 0], ["speech", "kokoro", "downloading", 0]]) {
    let draws = 0; const stream = {}, S = {pulls: {}, kind, page: kind === "speech" ? "create" : "images", model};
    new Function("EventSource", "S", "active", "refresh", "refreshing", "drawPulls", "syncVoicePreviews", "progress", `${code}\nfollow();`)(
      function () { return stream; }, S, p => p?.state === "downloading", async () => {}, null, () => {}, () => { draws++; }, () => {});
    await stream.onmessage({data: JSON.stringify({type: "pull", model: "kokoro:f32", state})});
    assert.equal(draws, expected);
  }
}
console.log("PASS voice previews refresh after the selected model downloads");

// Preview buttons are updated in place and the unavailable glyph is restored.
{
  const code = source.slice(source.indexOf("function syncVoicePreviews()"), source.indexOf("// A voice is heard as it is made here"));
  let ready = false, existing = null, mark = null;
  const card = {dataset: {voice: "af_alloy"}, querySelector: () => mark, parentElement: {querySelector: () => existing}, insertAdjacentHTML(where, html) {
    if (where === "beforeend") { mark = {style: {display: ""}}; return; }
    assert.equal(where, "afterend"); assert.match(html, /data-hear="af_alloy"/); existing = {remove() { existing = null; }};
  }};
  const sync = new Function("S", "$$", "canHear", "voicePreviewButton", "glyph", code + "\nreturn syncVoicePreviews;")(
    {model: "kokoro", manifests: {kokoro: {}}}, () => [card], () => ready, voice => `<button data-hear="${voice}"></button>`, () => "glyph");
  sync(); assert.equal(existing, null); ready = true; sync(); assert.ok(existing); sync(); assert.ok(existing);
  ready = false; sync(); assert.equal(existing, null); assert.ok(mark);
}
console.log("PASS preview refresh updates cards in place");

// Files that waited for a download which ended on another screen start when Transcribe opens, once.
{
  const code = source.slice(source.indexOf("function show(kind)"), source.indexOf("function route()"));
  const names = "$ $$ hush switchDraft box ASK openLibrary drawTiles PAGES PICTURES layout grow drawBox select current tick".split(" ");
  for (const [kind, here, cloud, starts] of [["transcription", true, false, 1], ["transcription", false, false, 0], ["transcription", true, true, 0], ["speech", true, false, 0]]) {
    const el = {setAttribute() {}}, S = {kind: "image", page: "transcribe", model: "parakeet", takes: [], transcription: {}, files: Object.assign(["talk.wav"], {cloud})};
    let started = 0;
    const stubs = {$: () => el, $$: () => [], box: el, ASK: {}, PAGES: {transcribe: ["Transcribe"]}, PICTURES: {image: "", video: ""}};
    const show = new Function("S", "ready", "useFiles", ...names, code + "\nreturn show;")(S, () => here, () => { started++; S.files = []; }, ...names.map(name => stubs[name] ?? (() => {})));
    show(kind); show(kind);
    assert.equal(started, starts, `${kind}, model ${here ? "here" : "missing"}${cloud ? ", for Cloud" : ""}`);
  }
}
console.log("PASS waiting files start when their screen opens");

// A reload keeps what was typed on each screen; a box left empty stays empty, and no sample comes back over it.
{
  const keep = source.slice(source.indexOf('addEventListener("pagehide", () => {\n  // A cut-out'), source.indexOf('drawTakes();', source.indexOf('const restored = records(')));
  const editor = source.slice(source.indexOf("function claimDraft("), source.indexOf("function show(kind)"));
  let full = false;
  const session = new Map(), sessionStorage = {getItem: key => session.get(key) ?? null, removeItem: key => session.delete(key),
    setItem(key, value) { if (full) throw new Error("full"); session.set(key, value); }};
  const waiting = []; // pictures that are running or waiting
  const open = async () => {
    const S = {speech: {}, image: {}, video: {}}, box = {value: ""}, lyrics = {value: ""}, listeners = {}, ASK = {speech: "", image: "", video: ""};
    const {switchDraft} = new Function("S", "box", "location", "PAGES", "ASK", editor + "\nreturn {switchDraft}")(S, box, {hash: ""}, {}, ASK);
    await new AsyncFunction("$", "addEventListener", "sessionStorage", "S", "box", "ASK", "records", "refresh", "FIRST_MODEL", "speechQueue", "picturesAsked", keep)(
      () => lyrics, (type, listener) => listeners[type] = listener, sessionStorage, S, box, ASK, async () => [], () => {}, {speech: 1, image: 1, video: 1}, [], () => waiting);
    return {box, lyrics, type(kind, text) { switchDraft(kind); box.value = text; }, show(kind) { switchDraft(kind); return box.value; }, leave: () => listeners.pagehide()};
  };
  // Firefox would put the text of the screen that was open last into the box.
  assert.match(readFileSync(new URL("../../tools/multimodal/ui/index.html", import.meta.url), "utf8"), /<textarea id="text"[^>]*autocomplete="off"/);
  let page = await open();
  assert.match(page.show("speech"), /^The kettle/);
  page.type("image", "a red kite"); page.type("video", "waves"); page.type("speech", ""); page.lyrics.value = "[verse]\nrain"; page.leave();
  page = await open();
  assert.equal(page.lyrics.value, "[verse]\nrain"); // the words of a song have a box of their own
  assert.deepEqual(["speech", "image", "video"].map(page.show), ["", "a red kite", "waves"]);
  // Words being made come back; the file names of backgrounds being removed are no words.
  waiting.push({kind: "image", cutout: true, text: "my dog.jpg"}, {kind: "image", cutout: true, text: "cat.png"});
  page.leave();
  assert.equal((await open()).show("image"), "a red kite");
  waiting.push({kind: "image", text: "a blue boat"});
  page.leave();
  assert.equal((await open()).show("image"), "a blue boat\n\na red kite");
  full = true;
  page.leave();
  assert.equal(session.has("drafts"), false); // no older text comes back when the new one does not fit
  session.set("drafts", "not JSON");
  assert.match((await open()).show("speech"), /^The kettle/);
}
console.log("PASS typed text survives a reload");

// Sano uses voice-specific readiness and ignores stale device inventories.
{
const start = source.indexOf("const sanoFamily ="), end = source.indexOf("let sanoInventory =", start);
assert.ok(start >= 0 && end > start);
const {sanoVoiceId, sanoVoiceReady, sanoVoiceKey, sanoVoicePull} = new Function(source.slice(start, end) + "\nreturn {sanoVoiceId, sanoVoiceReady, sanoVoiceKey, sanoVoicePull};")();
const rows = [{id: "amy", status: "available", pulled: true, devices: ["cpu"]},
  {id: "other", status: "available", pulled: false, devices: ["cpu"]},
  {id: "pending", status: "pending", pulled: false, devices: ["cpu"], blocker: "Awaiting pack"}];
assert.equal(sanoVoiceId("default"), "amy");
assert.equal(sanoVoiceReady(rows, "default", "cpu"), true);
assert.equal(sanoVoiceReady(rows, "default", "cuda"), false);
assert.equal(sanoVoiceReady([{id:"amy", status:"available", pulled:true, devices:["cuda"]}], "amy", "cuda:0"), true);
assert.deepEqual(sanoVoicePull("sano:f32", "cuda:0", "amy", [{id:"amy", status:"available", devices:["cuda"]}]), {model:"sano:f32", device:"cuda:0"});
assert.equal(sanoVoiceReady(rows, "other"), false);
assert.equal(sanoVoiceReady(rows, "pending"), false);
assert.equal(sanoVoiceKey("sano:f32", "amy"), "sano:f32");
assert.equal(sanoVoiceKey("sano:f32", "other"), "sano:f32 --voice other");
assert.deepEqual(sanoVoicePull("sano:f32", "cpu", "other", rows), {model: "sano:f32", device: "cpu", voice: "other"});
assert.deepEqual(sanoVoicePull("sano:f32", "cpu", "default", rows), {model: "sano:f32", device: "cpu"});
assert.equal(sanoVoicePull("sano:f32", "cpu", "pending", rows), null);
assert.equal(sanoVoicePull("sano:f32", "cuda", "other", rows), null);
console.log("PASS Sano voice identity, readiness and selected-device pulls");

// A slower response for the old device must not replace the new device's inventory.
{
  const endFetch = source.indexOf("const sanoChosen =", end);
  const pending = [], S = {runOn: {sano: "cpu"}};
  const api = url => new Promise(resolve => pending.push({url, resolve}));
  const state = new Function("S", "api", "URLSearchParams", source.slice(end, endFetch) + "\nreturn {refreshSano, inventory: () => sanoInventory};")(S, api, URLSearchParams);
  const first = state.refreshSano(); S.runOn.sano = "cuda"; const second = state.refreshSano();
  pending[1].resolve({json: async () => ({voices: [{id: "new"}]})}); await second;
  pending[0].resolve({json: async () => ({voices: [{id: "old"}]})}); await first;
  assert.equal(state.inventory()[0].id, "new");
  assert.match(pending[0].url, /device=cpu/); assert.match(pending[1].url, /device=cuda/);
}
console.log("PASS Sano inventory discards stale device responses");

}

// Sano cards expose pending reasons and allow only a supported voice to be selected or pulled.
const licenseLabelSource = source.slice(source.indexOf("const licenseLabel ="), source.indexOf("const selectedSanoLicense ="));
{
  const code = source.slice(source.indexOf("function sanoVoiceCard("), source.indexOf("// Preserve the open sheet", source.indexOf("function sanoVoiceCard(")));
  const S = {runOn: {sano: "cpu"}, sanoPullDevices: {}, pulls: {}};
  const escapeHtml = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
  const makeRenderer = sanoInventory => new Function("sanoInventory", "S", "sanoDevice", "sanoSupports", "sanoVoiceKey", "tagOf", "sanoChosen", "voicePreviewButton", "pulling", "active", "problem", "pullProblem", "glyph", "esc", "t", "TONES", licenseLabelSource + code + "\nreturn sanoVoiceCard;")(
    sanoInventory, S, () => "cpu", (row, device) => !device || row.devices?.includes(device.split(":")[0]), (key, voice) => voice === "amy" ? key : `${key} --voice ${voice}`, () => "f32", () => "amy", () => "PLAY", () => "PROGRESS", j => j?.state === "downloading", e => e.message, j => j.error, () => "GLYPH", escapeHtml, (text, name) => text.replace("{0}", name), 5);
  const render = makeRenderer([]);
  const pending = render({id: "later", name: "Later", status: "pending", blocker: "Approval pending", devices: ["cpu"]}, 0);
  assert.match(pending, / disabled/); assert.match(pending, /Approval pending/); assert.doesNotMatch(pending, /data-sano-pull/);
  const available = render({id: "new", name: "New", status: "available", pulled: false, devices: ["cpu"], language: "en", license: "MIT"}, 1);
  assert.match(available, /data-sano-pull="new"/); assert.match(available, /en/); assert.match(available, /MIT/);
  assert.match(render({id:"unknown", name:"Unknown", status:"available", devices:["cpu"]}, 1), /License unverified/);
  const wrong = render({id: "gpu", name: "GPU", status: "available", pulled: false, devices: ["cuda"]}, 2);
  assert.match(wrong, / disabled/); assert.doesNotMatch(wrong, /data-sano-pull/);

  const duplicateRows = [
    {id: "en-hfc-26k", name: "en-hfc-26k", language: "en_US", status: "pending", blocker: "Tiny validation pending", devices: ["cpu"]},
    {id: "hfc-26k", name: "en-hfc-26k", language: "en_US", status: "pending", blocker: "Tiny validation pending", devices: ["cpu"]},
    {id: "heart-nano", name: "heartnano-f16", language: "en_US", status: "available", pulled: false, devices: ["cpu"]},
    {id: "heart-nano-s", name: "heartnano-f16", language: "en_US", status: "available", pulled: false, devices: ["cpu"]},
    {id: "amy", name: "Amy", language: "en_US", status: "available", pulled: false, devices: ["cpu"]}
  ];
  const duplicateRender = makeRenderer(duplicateRows);
  const [tiny, tinyAlias, heart, heartAlias, amy] = duplicateRows.map(duplicateRender);
  assert.match(tiny, /<b>en-hfc-26k<\/b>/); assert.match(tiny, /<small>en_US · cpu<\/small>/);
  assert.match(tinyAlias, /<b>en-hfc-26k<\/b>/); assert.match(tinyAlias, /<small>en_US · cpu · hfc-26k<\/small>/);
  for (const card of [tiny, tinyAlias]) {
    assert.match(card, /en_US/); assert.match(card, /Tiny validation pending/); assert.match(card, /License unverified/);
    assert.match(card, / disabled/); assert.doesNotMatch(card, /data-sano-pull/);
  }
  assert.match(heart, /<b>heartnano-f16<\/b>/); assert.match(heart, /<small>en_US · cpu · heart-nano<\/small>/);
  assert.match(heartAlias, /<b>heartnano-f16<\/b>/); assert.match(heartAlias, /<small>en_US · cpu · heart-nano-s<\/small>/);
  assert.match(heart, /data-voice="heart-nano"/); assert.match(heartAlias, /data-voice="heart-nano-s"/);
  assert.match(heart, /data-sano-pull="heart-nano" aria-label="Download heartnano-f16 \(heart-nano\)">Download heartnano-f16<\/button>/);
  assert.match(heartAlias, /data-sano-pull="heart-nano-s" aria-label="Download heartnano-f16 \(heart-nano-s\)">Download heartnano-f16<\/button>/);
  for (const card of [heart, heartAlias]) assert.match(card, /License unverified/);
  assert.match(amy, /data-sano-pull="amy" aria-label="Download Amy \(amy\)">Download Amy<\/button>/);
  assert.match(duplicateRender({id: "x<y", name: "Display", language: "en", devices: ["cpu"], status: "pending"}, 4), /x&lt;y/);
}
console.log("PASS Sano voice cards preserve labels and disambiguate duplicate IDs in details and accessible actions");

// A pull refresh replaces each card while the voice search is open.
{
  const refreshCards = source.slice(source.indexOf("function syncSanoCards()"), source.indexOf("function drawVoices()"));
  const filter = source.slice(source.indexOf("function filterVoices("), source.indexOf("const voiceLabel ="));
  const inventory = [{id: "amy", name: "Amy"}, {id: "hfc", name: "HFC"}];
  const cards = new Map();
  function makeCard(row) {
    const button = {dataset: {voice: row.id}, textContent: row.name, hidden: false};
    const parent = {
      hidden: false,
      contains: () => false,
      querySelector: () => button,
      insertAdjacentHTML: (_position, replacement) => { parent.previousElementSibling = replacement; },
      remove: () => cards.set(row.id, parent.previousElementSibling.querySelector("[data-voice]")),
    };
    button.parentElement = parent;
    return parent;
  }
  for (const row of inventory) cards.set(row.id, makeCard(row).querySelector("[data-voice]"));
  const count = {scrollIntoView() {}}, empty = {};
  const voiceSearch = new Function("sanoInventory", "S", "document", "$$", "$", "sanoVoiceCard", "t",
    refreshCards + filter + "\nreturn {syncSanoCards, filterVoices};")(
    inventory, {model: "sano"}, {}, () => [...cards.values()], selector => selector === "#voice-count" ? count : empty,
    makeCard, (message, matches, total) => message.replace("{0}", matches).replace("{1}", total));
  voiceSearch.filterVoices("hfc");
  voiceSearch.syncSanoCards();
  assert.equal(cards.get("amy").parentElement.hidden, true);
  assert.deepEqual([...cards.values()].filter(button => !button.hidden).map(button => button.dataset.voice), ["hfc"]);
  assert.equal(count.textContent, "1 of 2 voices");
}
console.log("PASS Sano voice search keeps keyboard candidates filtered after a pull");

// How to run keeps the selected local Sano voice and its native prompt in both commands.
{
  const voiceStart = source.indexOf("const sanoFamily ="), voiceEnd = source.indexOf("// Plan before sending any speech", voiceStart);
  const voiceHelpers = new Function(source.slice(voiceStart, voiceEnd) + "\nreturn {sanoVoice, sanoVoicePull};")();
  const languageStart = source.indexOf("const catalogVoiceLanguage ="), languageEnd = source.indexOf("const sanoEnglishVoice =", languageStart);
  const helloSource = source.match(/const HELLO = (\{[\s\S]*?\});\nconst samples/)[1];
  const HELLO = new Function(`return (${helloSource});`)();
  const helperStart = source.indexOf("function howLocalSano("), helperEnd = source.indexOf("async function showHow(", helperStart);
  const baseExample = "'Good morning. The sun is out.' -o speech.wav";
  const create = (rows, chosen, id = "sano", remote = false, device = "cpu", key = "sano:f32", example = baseExample) => {
    const catalogVoiceLanguage = new Function("sanoVoice", "sanoInventory", "inCloud", source.slice(languageStart, languageEnd) + "\nreturn catalogVoiceLanguage;")(
      voiceHelpers.sanoVoice, rows, () => false);
    return new Function("entry", "remote", "device", "key", "example", "sanoChosen", "sanoVoice", "sanoVoicePull", "sanoInventory", "catalogVoiceLanguage", "HELLO", "quote", "t",
      source.slice(helperStart, helperEnd) + "\nreturn howLocalSano(entry, remote, device, key, example);")(
        {id}, remote, device, key, example, () => chosen === "default" ? "amy" : chosen, voiceHelpers.sanoVoice, voiceHelpers.sanoVoicePull,
        rows, catalogVoiceLanguage, HELLO, value => `'${value}'`, text => text);
  };
  const rows = [
    {id: "amy", name: "Amy", language: "en_US", status: "available", devices: ["cpu"]},
    {id: "fr", name: "French", language: "fr_FR", status: "available", devices: ["cpu"]},
    {id: "pending", name: "Pending", status: "pending", blocker: "Validation pending", devices: ["cpu"]},
    {id: "gpu-only", name: "GPU only", status: "available", devices: ["cuda"]}
  ];
  assert.deepEqual(create(rows, "fr"), {
    voiceArgs: " --voice 'fr'", example: `'${HELLO.fr}' -o speech.wav`, blocked: ""
  });
  assert.deepEqual(create(rows, "fr", "sano", false, ""), {
    voiceArgs: " --voice 'fr'", example: `'${HELLO.fr}' -o speech.wav`, blocked: ""
  }, "an automatic voice route stays automatic in How to run");
  assert.deepEqual(create(rows, "amy"), {voiceArgs: "", example: baseExample, blocked: ""});
  assert.deepEqual(create([], "default"), {voiceArgs: "", example: baseExample, blocked: ""});
  assert.equal(create([{...rows[0], status: "pending", blocker: "Amy validation pending"}], "amy").blocked, "Amy validation pending");
  assert.equal(create([{...rows[0], devices: ["cuda"]}], "amy").blocked, "Not for this device");
  assert.equal(create(rows, "pending").blocked, "Validation pending");
  assert.equal(create(rows, "gpu-only").blocked, "Not for this device");
  assert.deepEqual(create(rows, "fr", "kokoro", false, "cpu", "kokoro"), {voiceArgs: "", example: baseExample, blocked: ""});
  assert.deepEqual(create(rows, "fr", "sano", true), {voiceArgs: "", example: baseExample, blocked: ""});
  const showHowSource = source.slice(source.indexOf("async function showHow("), source.indexOf("// Models", source.indexOf("async function showHow(")));
  assert.ok(showHowSource.includes("multimodal pull ${quote(key)}${localSano.voiceArgs}"));
  assert.ok(showHowSource.includes("multimodal run ${quote(key)} ${example}${localSano.voiceArgs}"));
  assert.match(showHowSource, /\(p\.available \|\| other \|\| p\.missing_runner\) && !localSano\.blocked/);
}
console.log("PASS Sano How to run binds local voice, language, and device to commands");

// Automatic Sano voice routing must stay automatic even when the model's ordinary default device is a GPU.
{
  const deviceSource = source.match(/^const sanoDevice = .*$/m)[0];
  const device = state => new Function("S", `${deviceSource}\nreturn sanoDevice();`)(state);
  assert.equal(device({runOn: {}, models: new Map([["sano", {device: "cuda:0"}]])}), "");
  assert.equal(device({runOn: {sano: "cuda:0"}, models: new Map()}), "cuda:0");

  const start = source.indexOf("const sanoFamily ="), end = source.indexOf("function sanoSpeechProblem(", start);
  const {sanoVoicePull, sanoSpeechPlan} = new Function(source.slice(start, end) + "\nreturn {sanoVoicePull, sanoSpeechPlan};")();
  const rows = [
    {id: "amy", status: "available", pulled: false, devices: ["cpu", "cuda"], sample_rate: 22050},
    {id: "hfc", status: "available", pulled: false, devices: ["cpu"], sample_rate: 22050},
    {id: "pending", status: "pending", pulled: false, devices: ["cpu"], sample_rate: 22050},
  ];
  assert.deepEqual(sanoVoicePull("sano:f32", "", "hfc", rows), {model: "sano:f32", voice: "hfc"});
  assert.equal(sanoVoicePull("sano:f32", "cuda:0", "hfc", rows), null);
  assert.equal(sanoVoicePull("sano:f32", "", "pending", rows), null);
  assert.equal(sanoVoicePull("sano:f32", "", "unknown", rows), null);
  assert.deepEqual(sanoVoicePull("sano:f32", "", "amy", rows), {model: "sano:f32"});
  const readyRows = rows.map(row => row.id === "amy" || row.id === "hfc" ? {...row, pulled: true} : row);
  assert.deepEqual(sanoSpeechPlan(readyRows, "hfc", [], ""), {rate: 22050, mixed: false});
  assert.deepEqual(sanoSpeechPlan(readyRows, "hfc", [], "cuda:0"), {error: "unavailable", voice: "hfc"});
  assert.deepEqual(sanoSpeechPlan(readyRows, "amy", [], "cuda:0"), {rate: 22050, mixed: false});
  assert.deepEqual(sanoSpeechPlan(readyRows, "unknown", [], ""), {error: "unavailable", voice: "unknown"});

  const refreshStart = source.indexOf("let sanoInventory = null"), refreshEnd = source.indexOf("const sanoChosen =", refreshStart);
  const calls = [];
  const refresh = new Function("S", "api", refreshStart >= 0 ? source.slice(refreshStart, refreshEnd) + "\nreturn refreshSano;" : "")(
    {runOn: {}, models: new Map([["sano", {device: "cuda:0"}]])}, async path => {
      calls.push(path); return {json: async () => ({voices: rows})};
    });
  await refresh();
  assert.equal(calls[0], "/v1/audio/voices?model=sano", "automatic inventory leaves device routing to the server");
}
console.log("PASS Sano implicit voice device routing, explicit-device and pending guards, Amy, and unknown voices");

// Sano plans every script voice and keeps mixed sample rates out of raw streaming.
{
  const start = source.indexOf("const sanoFamily ="), end = source.indexOf("function sanoSpeechProblem(", start);
  const {sanoSpeechPlan} = new Function(source.slice(start, end) + "\nreturn {sanoSpeechPlan};")();
  const rows = [{id: "amy", status: "available", pulled: true, devices: ["cuda"], sample_rate: 22050},
    {id: "nano", status: "available", pulled: true, devices: ["cuda"], sample_rate: 24000},
    {id: "later", status: "available", pulled: false, devices: ["cuda"], sample_rate: 24000},
    {id: "pending", status: "pending", pulled: false, devices: ["cuda"], sample_rate: 22050}];
  assert.deepEqual(sanoSpeechPlan(rows, "default", [], "cuda:0"), {rate: 22050, mixed: false});
  assert.deepEqual(sanoSpeechPlan(rows, "nano", [], "cuda:0"), {rate: 24000, mixed: false});
  assert.deepEqual(sanoSpeechPlan(rows, "amy", [{voice: "amy"}, {voice: "nano"}], "cuda:0"), {rate: 22050, mixed: true});
  assert.deepEqual(sanoSpeechPlan(rows, "amy", [{voice: "amy"}, {voice: "later"}], "cuda:0"), {error: "missing", voice: "later"});
  assert.deepEqual(sanoSpeechPlan(rows, "pending", [], "cuda:0"), {error: "unavailable", voice: "pending"});
  assert.deepEqual(sanoSpeechPlan(rows, "amy", [], "cpu"), {error: "unavailable", voice: "amy"});
  assert.deepEqual(sanoSpeechPlan([{...rows[0], sample_rate: undefined}], "amy", [], "cuda"), {error: "rate", voice: "amy"});
}
console.log("PASS Sano script voice and rate planning");

// Selected alternate terms use the publisher's label, link and scope. Amy and Cloud use the base terms.
{
  const block = source.slice(source.indexOf("const licenseLabel ="), source.indexOf("const nonCommercialTag ="));
  const render = new Function("inCloud", "sanoChosen", "sanoVoice", "sanoInventory", "esc", "t", `${block}\nreturn {selectedSanoLicense, licenseUse};`);
  const base = {id: "sano", license_terms: "conditions", license_use: "Free to use, also for business."};
  const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const run = (selected, rows, remote = false) => render(() => remote, () => selected, (all, id) => all.find(row => row.id === id), rows, esc, x => x);
  const voices = JSON.parse(readFileSync(new URL("../../models/catalog/sano.json", import.meta.url), "utf8")).voice_catalog;
  for (const id of ["hfc", "id", "vi"]) assert.equal(run(id, voices).selectedSanoLicense(base), "License unverified");
  assert.equal(run("id", null).selectedSanoLicense(base), "License unverified");
  assert.equal(run("amy", voices).selectedSanoLicense(base), "");
  assert.equal(run("hfc", voices, true).selectedSanoLicense(base), "");
  assert.equal(run("amy", voices).licenseUse(base), `<p class="dim">${base.license_use}</p>`);

  const ace = voices.find(row => row.id === "ace-nano"), terms = run("ace-nano", voices).selectedSanoLicense(base);
  assert.equal(terms, `<a href="${ace.license_url}" target="_blank" rel="noopener noreferrer">${ace.license}</a>`);
  const scoped = {...ace, license_url: "javascript:unsafe()", license_scope: "Teacher & <distilled> attribution"};
  assert.equal(run("ace-nano", [scoped]).selectedSanoLicense(base), `${ace.license} · Teacher &#38; &#60;distilled&#62; attribution`);

  const cardStart = source.indexOf("function sanoVoiceCard(");
  const cardBody = source.slice(cardStart, source.indexOf("// Preserve the open sheet", cardStart));
  const renderCard = new Function("esc", "t", "row", `
    const S = {runOn: {}, sanoPullDevices: {}, pulls: {}};
    const TONES = 1;
    const sanoVoiceKey = () => "";
    const tagOf = () => "f32";
    const sanoChosen = () => "amy";
    const glyph = () => "";
    ${block}
    ${cardBody}
    return sanoVoiceCard({...row, status: "pending"}, 0);
  `);
  assert.match(renderCard(esc, x => x, voices.find(row => row.id === "amy")), /Installed Amy pack/);
  assert.match(renderCard(esc, x => x, scoped), /Teacher &#38; &#60;distilled&#62; attribution/);
  assert.match(renderCard(esc, x => x, voices.find(row => row.id === "hfc")), /License unverified/);

  const start = source.indexOf("  const voiceLicense = selectedSanoLicense(model, remote);");
  const dock = source.slice(start, source.indexOf("  const hint =", start));
  const notice = new Function("model", "m", "p", "remote", "has", "selectedSanoLicense", "esc", "t", `${dock}\nreturn license;`);
  const dockNotice = (id, selectedPulled, basePulled, remote = false) => {
    const inventory = voices.map(row => row.id === id ? {...row, pulled: selectedPulled} : row);
    return notice(base, base, {id: "f32"}, remote, () => basePulled,
      run(id, inventory, remote).selectedSanoLicense, esc, x => x);
  };
  assert.equal(dockNotice("hfc", true, false), "License unverified");
  assert.equal(dockNotice("hfc", false, true), "License unverified");
  assert.equal(dockNotice("hfc", true, true), "License unverified");
  assert.equal(dockNotice("ace-nano", false, true), terms);
  assert.equal(dockNotice("amy", false, false), base.license_use);
  assert.equal(dockNotice("amy", true, true), "");
  assert.equal(dockNotice("hfc", false, false, true), "");
}
console.log("PASS Selected Sano license labels, links, and scopes");

// A cold Sano model can enter the existing voice picker without pulling Amy.
{
  const code = source.slice(source.indexOf('const sanoCanChoose ='), source.indexOf('function modelChoices('));
  const helper = code.slice(0, code.indexOf('// The model of each task'));
  const choices = source.slice(source.indexOf('function modelChoices('), source.indexOf('// /v1/system lists', source.indexOf('function modelChoices(')));
  let inventory = [{id: 'id', status: 'available', pulled: false, devices: ['cpu']}], blocked = false;
  const sano = {id:'sano', name:'Sano', kind:'speech'}, other = {id:'other', name:'Other', kind:'speech'};
  const get = new Function('catalogReason', 'inventory', 'sanoSupports', 'sanoDevice', 'goodFirst', 'searchWords', 'onTop', 'list', 'matchesModel', 'S', 'esc', 'inCloud', 't', 'videoSoundKey', 'goodTag', 'icon', 'ready', 'precisionOf', 'otherDevice', 'has', 'tagOf', 'listedSize', 'cloud', 'emptyModelSearch', `const sanoInventory = inventory; ${helper} ${choices} return {sanoCanChoose, modelChoices};`);
  const create = () => get(() => blocked ? 'Unavailable' : '', inventory, (row, device) => row.devices.includes(device), () => 'cpu', () => [], () => [], x => x, () => [sano, other], () => true, {kind:'speech', model:'other'}, x => x, () => false, x => x, () => '', '', () => '', () => false, () => ({}), () => null, () => false, () => 'f32', () => 'size', {models:new Set(), url:''}, () => '');
  let ui = create();
  assert.match(ui.modelChoices(''), /data-pick="sano"/);
  assert.match(ui.modelChoices(''), /data-catalog="other"/);
  assert.match(ui.modelChoices(''), /Choose a voice/);
  blocked = true; assert.doesNotMatch(create().modelChoices(''), /data-pick="sano"/);
  blocked = false; inventory = [{id:'id', status:'pending', devices:['cpu']}]; assert.doesNotMatch(create().modelChoices(''), /data-pick="sano"/);
  inventory = [{id:'id', status:'available', devices:['cuda']}]; assert.doesNotMatch(create().modelChoices(''), /data-pick="sano"/);
  assert.match(source, /else if \(d\.pick\) \{ where\(d\.pick, !!d\.cloud\); await pickModel\(d\.pick\)/);
  assert.match(source, /data-open="\$\{esc\(m.id\)\}">\$\{t\("Choose a voice"\)\}/);
}
{
  const chooseCode = source.slice(source.indexOf('async function choose(id,'), source.indexOf('// Background removal', source.indexOf('async function choose(id,')));
  const requests = [], state = {models:new Map([['sano', {kind:'speech'}]]), speech:{model:'other'}, manifests:{sano:{}}, deviceChange:null};
  const choose = new AsyncFunction('S', 'cloud', 'otherDevice', 'useDevice', 'findVoices', 'manifest', 'PICTURES', 'WORDLESS', 'resetPreview', 'store', 'refRole', 'stopMic', 'refreshSano', 'cancelOpening', 'drawBox', `${chooseCode}\nawait choose('sano');`);
  await choose(state, {models:new Set()}, () => null, async()=>{}, async()=>{}, async()=>({}), {}, [], ()=>{}, {set:()=>{}}, ()=>false, ()=>{}, async()=>requests.push('GET voices'), ()=>{}, ()=>{});
  assert.equal(state.speech.model, 'sano');
  assert.deepEqual(requests, ['GET voices'], 'selection must only refresh voice inventory, never pull');
}
