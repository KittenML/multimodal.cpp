// The page of `multimodal serve`. Settings are drawn from the model catalog, so a new model needs no code here.
import {again, correct, drawDrop, drawPaper, followText, history, micOpen, record, save, saveMenu, transcriptCommand, transcriptLine, useFiles} from "./transcribe.js";
import {PICTURES, cancelAll, cancelCloud, create, drawRefs, drawShapes, drawStage, drawTiles, pickModel, pickSize, pictureCommand, pictureFacts, pictureTools, resetPreview, setPreview, takeFiles, unref, usePicture} from "./pictures.js";
import {choose as chooseTake, drawList, favour, listed, openLibrary, search, showTools, star, useLibrary} from "./library.js";
import {assembleLines, cast, clipPCM, editableLines, editLine, joined, lineWav, plain, wavHeader} from "./cast.js";
import {speechOptions, switchShown, watching} from "./stream.js";
import {cloud, cloudFetch, cloudReady, cloudRequest, cloudSet, cloudTakes, deploy, forgetKey, openCloud, saveKey} from "./cloud.js";
import {captureVoiceTokens, checkVoiceTokens, copied, drawCopy, findVoices, gone, linkQueuedReference, lostSound, pickVoice, quiet, sameSound, stopMic, trackReference, useRecording, useVoices} from "./voices.js";
const $ = (query, root = document) => root.querySelector(query), $$ = query => [...document.querySelectorAll(query)];
const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const KIND = {speech: "Speech", transcription: "Transcription", image: "Image", video: "Video"};
const ICON = {
  cloud: "M6 19a5 5 0 0 1-.6-9.96A7 7 0 0 1 19 10.5 4.3 4.3 0 0 1 18 19Z",
  speech: "M4 12h2m3-5v10m3-13v16m3-12v8m3-4h2", transcription: "M5 7h14M5 12h14M5 17h9", image: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4", video: "M4 6h11v12H4zM15 10l5-3v10l-5-3z",
  models: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9", down: "M7 10l5 5 5-5", settings: "M4 8h9m4 0h3M4 16h3m4 0h9M15 5.5v5M9 13.5v5", record: "M12 3a3 3 0 0 1 3 3v5a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3zM6 11a6 6 0 0 0 12 0M12 17v4",
  send: "M12 19V5M6 11l6-6 6 6", again: "M4 12a8 8 0 1 0 3-6.2M4 4v5h5", edit: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4", save: "M12 4v11m-5-4l5 5 5-5M5 20h14", code: "M8 7l-5 5 5 5M16 7l5 5-5 5", star: "M12 3.6l2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z", bin: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13",
  play: "M8 5l11 7-11 7z", pause: "M7 5h4v14H7zM13 5h4v14h-4z", stop: "M7 7h10v10H7z", copy: "M9 9h11v11H9zM5 15V4h11", next: "M5 12h14M13 6l6 6-6 6", close: "M7 7l10 10M17 7L7 17",
};
const icon = (name, full = ["play", "pause", "stop"].includes(name)) => `<svg class="i ${full ? "full" : ""}" viewBox="0 0 24 24" aria-hidden="true"><path d="${ICON[name]}"/></svg>`;
const store = {get: key => { try { return localStorage.getItem(key); } catch { return null; } }, set: (key, value) => { try { localStorage.setItem(key, value); } catch { /* private window */ } }};
// Every voice has a colour and a small wave of its own. Its results wear the same colour.
const TONES = 8;
const letters = name => [...name].reduce((sum, c) => (sum * 31 + c.charCodeAt(0)) >>> 0, 7);
const glyph = name => { let n = letters(name); const bars = Array.from({length: 7}, (_, i) => { n = (n * 1103515245 + 12345) >>> 0; const h = 2 + (n >>> 16) % 8 * (i % 6 ? 1 : .5); return `M${i * 5 + 3} ${12 - h}v${2 * h}`; }); return `<svg class="glyph" viewBox="0 0 36 24" aria-hidden="true">${bars.map(d => `<path d="${d}"/>`).join("")}</svg>`; };
const title = text => text[0].toUpperCase() + text.slice(1);
// Figtree has no Vietnamese letters. A word with them takes a system font whole, not letter by letter.
const vietnamese = text => /[\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]/.test(text.normalize()) ? ' lang="vi"' : "";

const S = {
  page: "create", kind: "speech", models: new Map(), manifests: {}, pulls: {}, loaded: null, picked: {}, values: {}, format: "wav", ref: null, refText: "", saved: [], files: [],
  takes: [], shown: 50, after: null, asking: null, editing: null, find: "", filter: "all", view: "Command", menu: null,
  runOn: {}, // the models that have a device of their own
  before: {}, // by model, the size from before a picture set another
};
// Every kind has a chosen model, a running job, an open result and a problem. S.model is the one on screen.
const FIRST_MODEL = {speech: "kokoro", transcription: "kitten-asr-tiny", image: "flux-3-image-klein", video: "wan2.2-ti2v-5b"};
for (const kind in FIRST_MODEL) S[kind] = {model: store.get(kind + "-model"), stream: store.get(kind + "-stream") !== "off", cloud: false, job: null, on: null, problem: null, refs: {}};
for (const name of ["model", "job", "on", "problem"]) Object.defineProperty(S, name, {get: () => S[S.kind][name], set: value => { S[S.kind][name] = value; }});
const KEEP = 500; // results kept in this browser, and every favourite

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options.body instanceof FormData ? {...options, method: "POST"} : options.body ? {...options, method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(options.body)} : options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw {message: "The server is not answering.", hint: "Start it again with multimodal serve."};
  }
  if (response.ok) return response;
  const {error} = await response.json().catch(() => ({}));
  throw error ?? {message: `The server answered HTTP ${response.status}.`, hint: ""};
}

// The events of a streamed answer
async function* eventsOf(response) {
  let line = "";
  for (const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();;) {
    const {value, done} = await reader.read();
    if (done) return;
    const [first, ...more] = value.split("\n");
    line += first;
    for (const next of more) { if (line.startsWith("data:")) yield JSON.parse(line.slice(5)); line = next; }
  }
}

// The model of a screen runs in KittenML Cloud. Each visit starts on this computer: the user opens Cloud again.
export const inCloud = id => { const at = S[S.models.get(id)?.kind]; return cloud.opened && !!at?.cloud && at.model === id; };
export const where = (id, remote) => {
  asking = false;
  const at = S[S.models.get(id).kind];
  at.cloud = remote;
  if (!remote) delete at.once;
};

// Models and precisions
const list = kind => [...S.models.values()].filter(m => m.kind === kind);
const has = (id, tag) => S.models.get(id).pulled_precisions?.includes(tag) ?? false;
const needsSetup = (id, p) => !p.available || (p.needs_conversion && !has(id, p.id));
const usable = m => m.precisions.filter(p => p.available && !p.needs_conversion);
// The device that runs a model which the server's own choice of hardware cannot: the processor beside an old card, say.
const otherDevice = m => m.precisions.some(p => p.available) ? undefined : m.devices[0];
function tagOf(id) {
  const m = S.models.get(id), open = tag => m.precisions.some(p => p.id === tag && p.available), picked = open(S.picked[id]) ? S.picked[id] : undefined;
  // A precision that the server puts on the processor beside the GPU is not picked over one that runs on the GPU.
  const here = tag => m.precisions.some(p => p.id === tag && p.available && p.device !== "cpu");
  // The server's default can be one that does not run here: a GPU's, when the GPU could not be asked about itself.
  const runs = open(m.default_precision);
  const first = runs ? m.default_precision : (usable(m).find(p => p.device !== "cpu") ?? usable(m)[0] ?? m.precisions.find(p => p.available))?.id ?? m.default_precision;
  return picked ?? (first && has(id, first) ? first : m.pulled_precisions?.find(here) ?? (runs ? undefined : m.pulled_precisions?.find(open)) ?? first) ?? m.precisions[0].id;
}
// The hardware: what the server chose by itself, unless the user chose for this model.
const deviceField = id => S.runOn[id] ? {device: S.runOn[id]} : {};
function deviceName(id) {
  if (id === "cpu") return "Processor";
  const all = S.computer?.devices ?? [], d = all.find(x => x.id === id) ?? (S.computer?.device.id === id ? S.computer.device : null), same = all.filter(x => x.id !== "cpu" && x.name === d?.name); // a Mac's chip is both
  const name = d?.name.replace(/^(NVIDIA|AMD)( GeForce| Radeon)? /, ""); // a short list cuts off the rest
  return !d ? id : same.length > 1 ? `${name} (${same.indexOf(d) + 1})` : name;
}
const ready = (id, there = inCloud(id)) => there ? cloudReady() : has(id, tagOf(id));
const keyOf = id => `${id}:${tagOf(id)}`;
const precisionOf = id => S.models.get(id).precisions.find(p => p.id === tagOf(id));
const size = bytes => bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : (bytes && Math.max(1, Math.round(bytes / 1e6))) + " MB";
const listedSize = p => p.download_bytes ? size(p.download_bytes) : ""; // the server leaves it out when it cannot tell
// Where the server runs this precision by itself: a precision that only the processor can run has its own device.
const placeOf = (m, p) => p.device ?? m.device;
// Why this precision may not work here, or "". The memory figures are estimates, so a near miss passes.
function short(m, p) {
  const c = S.computer, key = `${m.id}:${p.id}`;
  if (!c) return "";
  const bytes = Math.min(p.missing_bytes ?? 0, (p.download_bytes ?? 0) - (S.pulls[key]?.done ?? 0)), gb = n => n.toFixed(n < 10 ? 1 : 0) + " GB";
  const at = placeOf(m, p), card = (c.devices?.find(d => d.id === at) ?? (at === c.device.id ? c.device : null))?.memory_gb, have = card || c.ram_gb, need = p.minimum_memory_gb ?? p.memory_gb ?? (p.download_bytes ?? 0) / 1e9;
  if (have && need > have * 1.05 && !(card && c.offload)) return `Needs about ${gb(need)} of memory, and this ${card ? "graphics card" : "computer"} has ${gb(have)}.`;
  return bytes > c.disk_free_gb * 1e9 ? `The download needs ${gb(bytes / 1e9)} of disk space, and ${gb(c.disk_free_gb)} are free.` : "";
}
// Offer a known-fit alternative only before the person has chosen a model in this category.
function modelSuggestion(kind) {
  if (!["speech", "transcription", "image"].includes(kind) || !S.computer?.device || !Number.isFinite(S.computer.disk_free_gb) || S[kind].chosen || S[kind].suggestionDismissed) return;
  const saved = store.get(kind + "-model");
  if (S.models.get(saved)?.kind === kind) return;
  const model = S.models.get(S[kind].model);
  if (!model) return;
  const memory = p => p.minimum_memory_gb ?? p.memory_gb;
  const known = p => Number.isFinite(memory(p)) && memory(p) > 0;
  const hasMemory = (m, p) => {
    const c = S.computer, at = placeOf(m, p), card = (c.devices?.find(d => d.id === at) ?? (at === c.device.id ? c.device : null))?.memory_gb;
    return Number.isFinite(card || c.ram_gb) && (card || c.ram_gb) > 0;
  };
  const selected = precisionOf(model.id);
  if (!selected || !known(selected) || !hasMemory(model, selected) || !short(model, selected).startsWith("Needs about ")) return;
  const candidates = list(kind).filter(m => m.id !== model.id && !WORDLESS.includes(m.id) && m.precisions?.length)
    .map(m => ({model: m, precision: precisionOf(m.id)}))
    .filter(({model: m, precision: p}) => p && p.available && !p.needs_conversion && known(p) && hasMemory(m, p) && !short(m, p))
    .sort((a, b) => Number(has(b.model.id, b.precision.id)) - Number(has(a.model.id, a.precision.id)) || memory(a.precision) - memory(b.precision));
  return candidates[0]?.model;
}
function advice(m) {
  const p = precisionOf(m.id), why = short(m, p), other = why && usable(m).filter(x => placeOf(m, x) === placeOf(m, p) && !short(m, x)).sort((a, b) => (b.download_bytes ?? 0) - (a.download_bytes ?? 0))[0];
  return other ? `${why} ${other.id} should fit.` : why;
}
const load = p => p.download_bytes ? `Download ${size(p.missing_bytes || p.download_bytes)}` : "Download";
const manifest = async id => S.manifests[id] ??= tidy(await (await api("/v1/models/" + encodeURIComponent(id))).json());
const WORDLESS = ["ast-audioset", "nemotron-3-diarization", "wespeaker-resnet34-lm"];  // sounds and voices, not words
let refreshing = null;
const refresh = () => refreshing ??= (async () => {
  try {
    const {data} = await (await api("/v1/models")).json();
    await restored; // fetch in parallel, but install the saved take snapshot before exposing controls
    const initial = new Map(data.map(m => [m.id, m])), listings = new Map([["", initial]]);
    S.models = new Map(initial);
    // A model with a device of its own is listed as that device sees it.
    for (const [id, device] of Object.entries(S.runOn)) if (!S.models.get(id)?.devices.includes(device)) delete S.runOn[id];
    for (const device of new Set(Object.values(S.runOn))) {
      const {data} = await (await api("/v1/models?device=" + encodeURIComponent(device))).json();
      listings.set(device, new Map(data.map(m => [m.id, m])));
      for (const m of data) if (S.runOn[m.id] === device) S.models.set(m.id, m);
    }
    S.modelListings = listings;
    for (const [kind, first] of Object.entries(FIRST_MODEL)) {
      const best = [S.models.get(first), ...list(kind).filter(m => !WORDLESS.includes(m.id))].filter(Boolean);
      if (S.models.get(S[kind].model)?.kind !== kind) {
        const previous = S[kind].model, next = (best.find(m => m.pulled) ?? best[0])?.id;
        if (kind in PICTURES && previous !== next) resetPreview(kind);
        S[kind].model = next;
      }
      if (S[kind].model) await manifest(S[kind].model);
    }
    await findVoices(S.manifests[S.speech.model]);
    $("#offline").hidden = true;
    api("/v1/system").then(reply => reply.json()).then(found => { S.computer = found; if (found.cloud) cloud.url = found.cloud; drawComputer(); drawRows(); drawDock(); if (found.cloud && S.menu === "model") openMenu("model", true); }, () => {});
  } catch { $("#offline").hidden = false; }
  refreshing = null;
})();
async function useDevice(id, device) {
  if (S.runOn[id] === (device || undefined)) return;
  if (device) S.runOn[id] = device; else delete S.runOn[id];
  await refreshing; // it may have asked before this choice
  await refresh();
  // A result and saved settings bring their hardware back with them. Run on is out of sight, so the page says so.
  const said = `Run on is now ${S.runOn[id] ? deviceName(S.runOn[id]) : "Automatic"} for ${S.models.get(id).name}.`;
  note(said);
  return said;
}
async function choose(id) {
  const {kind} = S.models.get(id), at = S[kind];
  at.cloud &&= !cloud.models.size || cloud.models.has(id); // a model that Cloud does not list runs here
  // A model picked that only another device runs goes to that one, and the page says so.
  const elsewhere = !at.cloud && otherDevice(S.models.get(id));
  if (elsewhere) await useDevice(id, elsewhere);
  at.problem = null;
  try { await findVoices(await manifest(id)); } catch (error) { at.problem = error; return; }
  if (kind in PICTURES && at.model !== id) resetPreview(kind);
  at.model = id;
  at.chosen = true;
  store.set(kind + "-model", id);
  if (kind === "speech" && !refRole(S.manifests[id])) stopMic();
}

// Downloads and loaded models belong to the server. This only follows them, so a reload or a second tab shows the same.
let events = null;
function follow() {
  events?.close();
  events = new EventSource("/v1/events");
  let lost = false;
  events.onopen = async () => {
    const {model} = S;
    S.pulls = {}; // the server sends its downloads next, and a restarted one has none
    if (lost) S.after = null;
    lost = false;
    await refresh();
    if (S.model !== model || !$("#voices").firstChild) drawBox();
    drawPulls();
  };
  events.onerror = () => { lost = true; $("#offline").hidden = false; };
  events.onmessage = async ({data}) => {
    const event = JSON.parse(data);
    if (event.type === "loaded") {
      const before = loadedOn();
      S.loaded = event;
      if (loadedOn() !== before) drawRows(); // only then: a redraw closes an open list of choices
      return drawMemory();
    }
    if (event.type !== "pull") return;
    const before = S.pulls[event.model];
    S.pulls[event.model] = event;
    if (before?.state === event.state) return progress(event);
    const asked = !active(event) && event.model === S.after; // read before the wait: a press during it is for the next try
    if (asked) S.after = null;
    if (!active(event)) { await refreshing; await refresh(); } // what is on disk changed, however it ended
    drawPulls();
    if (event.state !== "done" || !asked && S.after !== event.model) return;
    if (S.after === event.model) S.after = null;
    if (S.job || keyOf(S.model) !== event.model) return;
    // What was asked for with the download was asked of this computer: it never starts in Cloud.
    if (S.kind === "transcription") { if (S.files.length && !S.files.cloud) useFiles(S.files); }
    else if (!S[S.kind].cloud) { if (S.kind === "speech") speak(); else if (S.kind in PICTURES) create(); }
  };
}
const active = pull => pull && ["queued", "downloading", "cancelling"].includes(pull.state);
const share = pull => pull.total ? pull.done / pull.total : 0;
const got = pull => pull.state === "queued" ? "Waiting" : pull.state === "cancelling" ? "Stopping" : !pull.total ? size(pull.done) : pull.done >= pull.total ? "Checking" : `${size(pull.done)} of ${size(pull.total)}`;
const pulling = (key, job) => `<progress data-pull-of="${esc(key)}" value="${share(job)}" aria-label="Download"></progress><span data-pull-of="${esc(key)}">${got(job)}</span>`;
function progress(pull) {
  for (const el of $$("[data-pull-of]")) {
    if (el.dataset.pullOf !== pull.model) continue;
    if (el.tagName === "PROGRESS") el.value = share(pull); else el.textContent = got(pull);
  }
}
async function pull(key, cancel) {
  try {
    const reply = await (await api("/v1/models/pull" + (cancel ? "/cancel" : ""), {body: {model: key, ...deviceField(key.split(":")[0])}})).json(), now = S.pulls[key];
    // The event stream may already have reported something newer than this reply.
    if (cancel ? active(now) : !(now?.attempt >= reply.attempt)) S.pulls[key] = reply;
  } catch (error) {
    if (cancel) return; // it had just ended
    S.pulls[key] = {model: key, state: "failed", error};
  }
  drawPulls();
}
async function unload(key, device) {
  const {busy} = await (await api("/v1/models/unload", {body: {model: key, ...device && {device}}})).json();
  if (busy.length) throw {message: "This model is still working.", hint: "Stop it or wait, then try again."};
}
async function remove(key) {
  const path = "/v1/models/" + encodeURIComponent(key);
  try {
    await api(path, {method: "DELETE"}).catch(async error => {
      if (error.code !== "model_loaded") throw error;
      await unload(key);
      await api(path, {method: "DELETE"});
    });
    delete S.pulls[key];
    note(`Deleted ${key}.`);
  } catch (error) { S.pulls[key] = {model: key, state: "failed", error}; }
  S.asking = null;
  await refresh();
  drawPulls();
  if (document.activeElement === document.body) document.getElementById("b-" + key)?.focus({preventScroll: true});
}
const problem = error => `<p class="problem"><b>${esc(error.message)}</b>${esc(error.hint ?? "")}</p>`;

// Settings of the chosen model. They stay for the next visit, so some may no longer fit after an update.
try { [S.values, S.format, S.picked = {}, S.runOn = {}, S.before = {}] = JSON.parse(store.get("settings")) ?? [{}, "wav"]; } catch { /* first visit */ }
function tidy(m) {
  for (const [name, set] of Object.entries(S.values[m.id] ?? {})) {
    const p = m.params[name];
    if (p?.values && !(name === "voice" && refRole(m)) && !p.values.some(v => String(v) === String(set)) || set > p?.max || set < p?.min) delete S.values[m.id][name];
  }
  return m;
}
// Settings saved under a name, with their model. They are read anew each time, because another tab may have saved some.
const presets = () => { try { return JSON.parse(store.get("presets")) ?? []; } catch { return []; } };
const presetsHere = () => presets().filter(p => p.kind === S.kind);
// The chosen voice of every model, the saved settings and the results made with a voice follow it to its new name.
// The server refuses a saved voice with the name of a built-in one, so a result with this name used the saved voice.
async function renameVoice(from, to) {
  const saved = presets(), named = name => name === from ? to : name;
  for (const set of [...Object.values(S.values), ...saved.map(p => p.values)]) set.voice &&= named(set.voice);
  store.set("presets", JSON.stringify(saved));
  const rename = take => {
    const uses = take.kind === "speech" ? [take.values, take.set, take.lineEdit?.params, ...take.cast ?? []].filter(x => x?.voice === from) : [];
    if (!uses.length) return false;
    for (const use of uses) use.voice = to;
    take.voice = take.voice.split(", ").map(named).join(", "); // a play lists its readers
    if (take.lineEdit) take.lineEdit.defaultVoice = named(take.lineEdit.defaultVoice);
    // The names at the start of a play's lines, which may follow a pause.
    if (take.cast) take.text = take.text.replace(/^((?:\s*\[pause:[^\]\n]*\])*\s*)([^:：\n]+?)(\s*[:：])/gim, (line, before, name, colon) => plain(name) === plain(from) ? before + to + colon : line);
    return true;
  };
  // The stored copy is renamed, not replaced by this tab's: another tab may have redone a line of it since.
  let stored = new Map();
  try {
    await records("readwrite", takes => {
      takes.getAll().onsuccess = ({target: {result}}) => {
        for (const take of result) {
          const changed = rename(take);
          stored.set(take.id, changed && take);
          if (!changed) continue;
          if (take.lineEdit) take.lineEdit.revision++; // a tab that still has the old name must not write over this
          takes.put(take);
        }
      };
    });
  } catch { stored = new Map(); note("The browser could not keep this change."); }
  for (const take of S.takes) {
    if (stored.get(take.id)) Object.assign(take, stored.get(take.id));
    else if (stored.has(take.id) || !rename(take)) continue; // else: still being made, or the browser could not keep it
    drawTake(take);
    if (S.on === take.id) select(take);
  }
}
function keepPreset(remove) {
  const field = $("#preset"), name = field.value.trim(), kind = S.kind;
  if (!name) return field.focus();
  const rest = presets().filter(p => p.kind !== kind || p.name !== name);
  if (!remove) rest.push({kind, name, model: S.model, key: keyOf(S.model), values: {...S.values[S.model]}, format: S.format, ...deviceField(S.model)});
  store.set("presets", JSON.stringify(rest));
  if (presetsHere().some(p => p.name === name) === remove) return note("The browser could not keep this change.");
  S.preset = remove ? "" : name;
  note(remove ? `${name} is deleted.` : `${name} is saved.`);
  drawSettings();
  (remove ? $("#preset") : $(`#fields [data-preset="${CSS.escape(name)}"]`))?.focus({preventScroll: true});
}
async function usePreset(name) {
  const preset = presetsHere().find(p => p.name === name);
  if (preset && !await restore(preset, true)) return;
  S.preset = preset ? name : "";
  drawSettings();
  $(`#fields [data-preset="${CSS.escape(name)}"]`)?.focus({preventScroll: true});
}
const LABEL = {timestamps: "Times for every", vad: "Leave out silence and noise", cfg_scale: "Guidance", top_p: "Top p", top_k: "Top k", guidance_scale: "Guidance", negative: "Leave out", negative_prompt: "Leave out", fps: "Frames per second", output_resolution: "Side of an edited picture", embed_settings: "Keep these settings in the picture"};
const FIRST = ["language", "speed", "instructions", "steps", "seed"], LAST = ["width", "height"]; // the shape and size set those
const REGION = {a: "American", b: "British", e: "Spanish", f: "French", h: "Hindi", i: "Italian", j: "Japanese", p: "Portuguese", z: "Chinese"};
const label = name => LABEL[name] ?? title(name).replaceAll("_", " ");
const voiceName = voice => { const m = /^([a-z])([fm])_(.+)$/.exec(voice); return m && REGION[m[1]] ? [title(m[3]), REGION[m[1]]] : [voice.split("_").filter(Boolean).map(title).join(" "), ""]; };
// Some models name no default voice: the first one is chosen, and its card shows it.
// Transcripts have times, so that they can play in step with their sound: for every word where the model gives them freely.
const value = (m, name) => S.values[m.id]?.[name] ?? (name === "seed" && S.models.get(m.id).kind in PICTURES ? "" : name === "timestamps" ? m.params[name].default ? "segment" : m.params[name].values[0] : m.params[name]?.default) ?? (name === "voice" ? voices(m)[0] : undefined) ?? "";
// Settings that have one possible value, that another setting covers, or that need a video: the page attaches none.
const fixed = p => p.type === "array" || p.type === "size" || p.status === "planned" || p.min != null && p.min === p.max || Boolean(p.server?.startsWith("retake_"));
const isRefText = param => param.server === "reference_text";
const refRole = m => Object.keys(m.inputs).find(role => m.inputs[role].server === "reference_audio_b64");
const refRequired = m => !m.tasks.includes("tts");
// Qwen3-TTS needs the words spoken in the recording, or this setting, which copies the sound of the voice alone.
const SOUND_ONLY = "x_vector_only";
const soundOnly = m => SOUND_ONLY in m.params && S.ref && !S.refText;
const voices = m => m.params.voice?.values?.length > 1 ? m.params.voice.values : [];
// "partial": the model often answers in the language it heard, so the page does not offer it.
export const translates = m => m.tasks.includes("translate") && m.features.translation === "now";
function diarizers(m) {
  const models = S.modelListings?.get(S.runOn[m.id] ?? "");
  return m.params.diarizer.values.map(id => models?.get(id)).filter(model =>
    model?.precisions.some(p => p.id === model.default_precision && p.available && !p.needs_conversion));
}
export function speakerProblem(m) {
  if (!m.params.diarizer) return;
  const id = value(m, "diarizer");
  if (!id) return;
  const model = diarizers(m).find(model => model.id === id);
  if (!model) return {message: "Speaker labels are unavailable on this device.", hint: "Choose another device in Settings, or turn off Speaker labels."};
  if (!model.pulled_precisions.includes(model.default_precision)) return {message: `${model.name} is not downloaded.`, hint: "Download it from Models first, or turn off Speaker labels in Settings."};
}
function field(m, name) {
  const p = m.params[name], v = value(m, name), at = `id="f-${name}" data-param="${name}"`;
  if (name === "diarizer") {
    const models = diarizers(m);
    if (!models.length && !v) return "";
    const options = models.map(model => `<option value="${esc(model.id)}" ${model.id === v ? "selected" : ""}>${esc(model.name)}</option>`);
    if (v && !models.some(model => model.id === v)) options.push(`<option value="${esc(v)}" selected disabled>Unavailable</option>`);
    const missing = models.filter(model => !model.pulled_precisions.includes(model.default_precision)).map(model => esc(model.name));
    return `<label>Speaker labels<select ${at} aria-describedby="diarizer-help"><option value="">Off</option>${options.join("")}</select></label>`
      + `<p class="dim" id="diarizer-help">${missing.length ? `Download ${missing.join(" or ")} from Models first. ` : ""}Speaker labels appear when the recording is finished.</p>`;
  }
  if (p.values?.length === 1) return "";
  if (p.type === "bool") return `<label class="check"><input type="checkbox" ${at} ${v ? "checked" : ""}> ${esc(label(name))}</label>`;
  if (p.values) return `<label>${esc(label(name))}<select ${at}>${v === "" ? '<option value="">Automatic</option>' : ""}${p.values.map(x => `<option ${x === v ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>`;
  if (p.type === "float" && p.default != null && p.min != null && p.max <= 10) return `<label><span>${esc(label(name))} <output>${v}</output></span><input type="range" ${at} min="${p.min}" max="${p.max}" step="0.05" value="${v}"></label>`;
  if (p.type === "int" || p.type === "float") return `<label>${esc(label(name))}<input type="number" ${at} step="${p.type === "int" ? p.step ?? 1 : "any"}" min="${p.min ?? ""}" max="${p.max > Number.MAX_SAFE_INTEGER ? Number.MAX_SAFE_INTEGER : p.max ?? ""}" value="${v}" placeholder="${name === "seed" && m.id !== "kokoro" ? "A new one every time" : "Automatic"}"></label>`;
  return `<label>${esc(label(name))}<input type="text" ${at} value="${esc(v)}" placeholder="${esc(p.placeholder ?? (name !== "language" ? "Optional" : m.kind === "transcription" ? "Automatic, or a code such as en" : "Automatic"))}"></label>`;
}
// The settings of a play's line with a voice of its own: the words of a loaded recording belong to that recording.
const withoutReference = (m, set) => Object.fromEntries(Object.entries(set).filter(([name]) => name !== SOUND_ONLY && !isRefText(m.params[name] ?? {})));
const lineSet = (m, set, voice) => ({...withoutReference(m, set), voice});
// The names that a line of a play can start with. Of two voices with the same name, one of the chosen voice's region goes first.
function names(m) {
  const all = new Map(), add = (name, x) => all.has(plain(name)) || all.set(plain(name), x), region = x => voiceName(x)[1];
  if (refRole(m)) for (const x of S.saved) add(x, x);
  for (const x of voices(m)) add(x, x);
  for (const near of [true, false]) for (const x of voices(m)) if ((region(x) === region(value(m, "voice"))) === near) add(voiceName(x)[0], x);
  return all;
}
const formats = m => m.outputs.formats.filter(f => f !== "pcm");
const formatOf = m => formats(m).includes(S.format) ? S.format : formats(m)[0];
function streamShown(m) {
  if (m.params.diarizer && value(m, "diarizer")) return false;
  return switchShown(m, tagOf(m.id), cast(box.value, names(m)).length ? "wav" : formatOf(m)); // a play is always WAV
}
// What the user set, by parameter name. With `all`, the catalog defaults too, as `multimodal run` sends them.
function params(m, all) {
  const out = {};
  for (const [name, p] of Object.entries(m.params)) {
    if (fixed(p)) continue;
    const v = isRefText(p) ? S.ref && S.refText : value(m, name);
    if (v === "" || v == null || v === false && !p.default || (!all && v === p.default)) continue;
    out[name] = p.type === "int" || p.type === "float" ? Number(v) : v;
  }
  if (soundOnly(m)) out[SOUND_ONLY] = true;
  if (copied(m)) out.voice = copied(m); else if (refRole(m) && !m.params.voice?.values?.includes(out.voice)) delete out.voice;
  return out;
}
// The same settings under the names the API has for them
function fields(m, set) {
  const out = {};
  for (const [name, v] of Object.entries(set)) {
    const path = (m.params[name]?.server || name).split(".");
    if (path.length > 1) (out.control ??= {})[path[1]] = v; else out[path[0]] = v;
  }
  return out;
}
// The request of a result, for a terminal or a program
// Elsewhere than on Windows single quotes, where the shell expands nothing. Windows has two shells, so double quotes that
// hold in both: a quote is doubled, "$" and "`" get PowerShell's backtick, and line breaks become spaces, because cmd
// would run the next line as a command. A leading "-" is quoted too: PowerShell splits a bare one at its dot.
// shortcut: cmd still expands %VAR% inside quotes, which no quoting stops; give Windows its own cmd form if that matters.
const quote = text => /^(?!-)[\w.:/+-]+$/.test(text) ? text
  : navigator.userAgent.includes("Windows") ? `"${String(text).replace(/[\r\n]+/g, " ").replace(/[`$]/g, "`$&").replace(/["\u201c\u201d\u201e]/g, "$&$&")}"`
  : `'${String(text).replaceAll("'", "'\\''")}'`;
// A text that starts with "-" goes last, after "--": before it, multimodal would read it as an option.
const said = (text, options) => text.startsWith("-") ? [...options, "--", quote(text)] : [quote(text), ...options];
// A copied curl command that posts JSON. On Windows no "\" may stand before a quote, so JSON's escapes are spelled out,
// and curl is curl.exe: in Windows PowerShell "curl" is something else.
function curlJson(path, body, origin = location.origin, extra = "") {
  const windows = navigator.userAgent.includes("Windows"), json = JSON.stringify(body);
  return `${windows ? "curl.exe" : "curl"} ${origin}${path}${extra} -H "Content-Type: application/json" -d ${quote(windows ? json.replace(/\\(["\\])/g, (_, c) => c === '"' ? "\\u0022" : "\\u005c") : json)}`;
}
// Cloud has no command line: the curl command of its request, without the user's key.
function cloudCommand(take, m) {
  const auth = ' -H "Authorization: Bearer YOUR_KITTENML_KEY"';
  if (take.kind === "transcription") return [`curl ${cloud.url}/v1/audio/transcriptions${auth}`, `-F model=${take.model}`, `-F file=@${quote(take.voice)}`,
    ...Object.entries(take.set).map(([name, v]) => `-F ${quote(`${m.params[name]?.server || name}=${v}`)}`)].join(" ");
  const inputs = Object.fromEntries(take.ref ? [[refRole(m), "..."]] : Object.keys(take.refs ?? {}).map(role => [role, "..."]));
  const speech = take.kind === "speech", [path, body] = cloudRequest(m, {prompt: take.text, params: take.set, inputs});
  return curlJson(path, {...body, ...speech && {response_format: take.format}, ...take.kind === "video" && {stream: true}}, cloud.url, auth) + (speech ? ` -o speech.${take.format}` : "");
}
function command(take, m) {
  if (take.cloud && !take.cast) return cloudCommand(take, m);
  if (take.kind === "transcription") return transcriptCommand(take, m, S.view);
  if (take.kind in PICTURES) return pictureCommand(take, m, S.view);
  if (take.cast) return take.cast.map(({voice, text}, i) => command({...take, cast: null, text, ...voice && {set: lineSet(m, take.set, voice), ref: ""}}, m).replace(/speech(\.\w+)$/, `speech-${i + 1}$1`)).join("\n");
  if (S.view === "Command") {
    const options = Object.entries(take.set).map(([name, v]) => name === "voice" ? `--voice ${quote(v)}` : m.params[name]?.flag ? `${m.params[name].flag} ${quote(v)}` : `--set ${name}=${quote(v)}`);
    if (take.ref) options.push(`--in ${refRole(m)}=${quote(take.ref)}`);
    if (take.device) options.push(`--device ${take.device}`);
    return ["multimodal run", take.key, ...said(take.text, [...options, "-o", "speech." + take.format])].join(" ");
  }
  const body = {model: take.key, ...take.device && {device: take.device}, input: take.text, response_format: take.format, ...fields(m, take.set)};
  if (take.ref) body.reference_audio_b64 = "...";
  return `${curlJson("/v1/audio/speech", body)} -o speech.${take.format}`;
}

// Results stay in this browser, on disk: the list holds text and wave heights, and a sound is read when it is played.
const disk = new Promise(done => {
  try {
    const open = indexedDB.open("multimodal", 1);
    open.onupgradeneeded = () => { open.result.createObjectStore("takes", {keyPath: "id"}); open.result.createObjectStore("sounds"); };
    open.onsuccess = () => done(open.result);
    open.onerror = open.onblocked = () => done(null);
  } catch { done(null); }
});
const unsaved = new Map(); // sounds the browser would not keep
async function records(mode, work, signal) {
  const db = await disk;
  signal?.throwIfAborted();
  if (!db) throw Error("no storage");
  return new Promise((done, fail) => {
    const change = db.transaction(["takes", "sounds"], mode);
    const abort = () => {
      try { change.abort(); } catch (error) {
        if (error.name !== "InvalidStateError") throw error;
      }
    };
    // A synchronous failure (e.g. uncloneable metadata) must also roll back earlier requests.
    let result;
    try { result = work(change.objectStore("takes"), change.objectStore("sounds")); }
    catch (error) { abort(); throw error; }
    const detach = () => signal?.removeEventListener("abort", abort);
    signal?.addEventListener("abort", abort, {once: true});
    change.oncomplete = () => { detach(); done(result?.result); };
    change.onerror = change.onabort = () => { detach(); fail(signal?.aborted ? signal.reason : change.error); };
  });
}
// Deletes results, except those that became a favourite in another tab: they stay, in this tab too.
async function erase(gone, more) {
  const stay = [];
  await records("readwrite", (takes, sounds) => {
    // In private WebKit a refused Blob write can stall the next transaction unless it comes first.
    more?.(takes, sounds);
    for (const t of gone) takes.get(t.id).onsuccess = ({target: {result}}) => {
      if (result?.star && !t.star) stay.push(t); else { takes.delete(t.id); sounds.delete(t.id); }
    };
  });
  if (!stay.length) return;
  for (const t of stay) t.star = true;
  S.takes = [...S.takes, ...stay].sort((a, b) => a.id - b.id);
  drawList();
}
// WebKit (Safari, the desktop app) loses a stored picture whose record is written back as it was read, and with it the
// handles this tab holds to it. So a result's pictures are copied into memory before its record is written again.
const copy = async blob => new Blob([await blob.arrayBuffer()], {type: blob.type});
// Read from the store afresh, as another tab may have written them again. A lost one is left out: written back, it
// would refuse the whole change.
async function pictures(take) {
  const stored = await records("readonly", takes => takes.get(take.id)), kept = {};
  const read = blob => copy(blob).catch(error => {
    if (error.name === "NotFoundError") return null;
    throw error; // A failed read need not mean the picture is gone.
  });
  if (stored?.thumb) kept.thumb = await read(stored.thumb);
  if (stored?.refs) kept.refs = {};
  for (const [role, list] of Object.entries(stored?.refs ?? {})) {
    const held = [];
    for (const [i, ref] of list.entries()) {
      const blob = await read(ref.blob);
      if (!blob) continue;
      held.push({...ref, blob});
      if (take.refs?.[role]?.[i]) take.refs[role][i].blob = blob; // a result being made again shares these
    }
    if (held.length) kept.refs[role] = held;
  }
  Object.assign(take, kept);
  return kept;
}
// One at a time, in the order asked for.
let turn = Promise.resolve();
const inTurn = (work, failed) => turn = turn.then(work).catch(failed);
const loadPictures = take => inTurn(() => pictures(take), () => {});
// Another tab may have changed the result since, or deleted it, so only these fields are written.
const amend = (take, fields) => inTurn(async () => {
  const kept = await pictures(take);
  await records("readwrite", takes => {
    takes.get(take.id).onsuccess = ({target: {result}}) => { if (result) takes.put({...result, ...kept, ...fields}); else note("This result is no longer stored in the browser."); };
  });
}, () => note("The browser could not keep this change."));
async function keep(take, sound) {
  const old = S.takes.filter(t => t.done && !t.star).slice(0, -KEEP);
  S.takes = S.takes.filter(t => !old.includes(t));
  for (const t of old) row(t)?.remove();
  try {
    await erase(old, (takes, sounds) => { sounds.put(sound, take.id); takes.put(take); });
  } catch { unsaved.set(take.id, sound); note("The browser could not keep this result. Save it if you need it."); }
}
const soundOf = async take => take.lineEdit ? editableSound(take) : unsaved.get(take.id) ?? await records("readonly", (_, sounds) => sounds.get(take.id));

// Sound. A stream is scheduled piece by piece as it arrives. Afterwards one player reads the stored file.
const audio = new Audio();
const live = {ctx: null, gain: null, nodes: new Set(), take: null, next: 0, start: 0};
const now = {take: null, url: "", line: null, pending: null};
// How fast to listen, kept for the next visit. Sound that is being made plays as it is, and goes on at this speed once done.
const SPEEDS = [.75, 1, 1.25, 1.5, 2];
audio.defaultPlaybackRate = audio.playbackRate = SPEEDS.find(speed => String(speed) === store.get("speed")) ?? 1;
// Some browsers expose volume but leave it fixed at 1 (for example on mobile).
const storedVolume = store.get("volume");
let volume = storedVolume !== null && storedVolume !== "" && Number.isFinite(Number(storedVolume)) ? Math.max(0, Math.min(1, Number(storedVolume))) : 1;
let nativeVolume = false;
try { audio.volume = .5; nativeVolume = audio.volume === .5; audio.volume = nativeVolume ? volume : 1; } catch { /* use device controls for stored sound */ }
function setVolume(value) {
  volume = Math.max(0, Math.min(1, Number(value)));
  store.set("volume", String(volume));
  if (nativeVolume) audio.volume = volume;
  if (live.gain) live.gain.gain.value = volume;
}
function openLive(rate) {
  if (live.ctx?.sampleRate !== rate) {
    live.ctx?.close();
    live.ctx = new AudioContext({sampleRate: rate});
    live.gain = live.ctx.createGain();
    live.gain.gain.value = volume;
    live.gain.connect(live.ctx.destination);
  }
  live.ctx.resume();
}
function endLive() {
  const {take} = live;
  for (const node of live.nodes) { node.onended = null; node.stop(); }
  live.nodes.clear();
  live.take = null;
  live.ctx?.suspend();
  if (take) mark(take);
}
function hear(take, samples, at) { // `at`: seconds already received
  if (live.take !== take) return; // the user plays something else now; this one plays from its file when it is done
  const {ctx} = live, buffer = ctx.createBuffer(1, samples.length, take.rate), node = ctx.createBufferSource();
  buffer.copyToChannel(samples, 0);
  node.buffer = buffer;
  node.connect(live.gain);
  const when = Math.max(ctx.currentTime + .04, live.next);
  node.start(when);
  live.next = when + samples.length / take.rate;
  live.start = when - at;
  live.nodes.add(node);
  node.onended = () => { live.nodes.delete(node); if (!live.nodes.size && take.done) endLive(); };
}
function position(take) {
  if (live.take === take) return Math.min(take.seconds, Math.max(0, live.ctx.currentTime - live.start));
  if (now.take !== take) return 0;
  return audio.currentTime + (now.line ? now.line.start / take.rate : 0);
}
const playing = take => live.take === take ? live.ctx.state === "running" : now.take === take && !audio.paused;
function setSound(take, sound, line = null) {
  const last = now.take;
  audio.pause();
  URL.revokeObjectURL(now.url);
  now.take = take;
  now.line = line;
  if (sound) audio.src = now.url = URL.createObjectURL(sound);
  else { now.url = ""; audio.removeAttribute("src"); }
  if (last) mark(last);
}
async function loadSound(take) { // false when the sound is gone
  if (now.take === take && !now.line) return true;
  const sound = await soundOf(take).catch(() => null);
  if (now.take === take && !now.line) return true; // another call put it in meanwhile: loading it again would stop its start
  if (!sound) { note("This sound is no longer in the browser."); return false; }
  setSound(take, sound);
  return true;
}
async function play(take, at = 0, paused = false) {
  if (micOpen()) return note("Stop the recording first, then play it.");
  if (take.lineEdit && !take.cast.length) return;
  now.pending = null;
  endLive();
  quiet();
  if ((now.take !== take || now.line) && !await loadSound(take)) return; // a press reaches play() directly if it is loaded
  if (at !== audio.currentTime) audio.currentTime = at;
  if (paused) return mark(take);
  audio.play().catch(error => { if (error.name === "NotSupportedError") note(`This browser cannot play ${take.format.toUpperCase()}. Save the file instead.`); });
}
// The pieces of a stream play only as they are. For another speed a finished result goes on from its file, paused or
// not. The pieces stop only once the file is heard, since a browser may refuse to start it without a press.
async function handOver() {
  const {take} = live;
  if (!take?.done || audio.defaultPlaybackRate === 1 || position(take) >= take.seconds - .1) return; // at its very end it would start again
  if (live.ctx.state !== "running") return play(take, position(take), true);
  if (!await loadSound(take) || live.take !== take) return; // something else plays now
  audio.currentTime = position(take);
  try { await audio.play(); } catch {
    if (live.take === take) audio.currentTime = 0; // the pieces play on, and the player shows the start when they end
    return;
  }
  // None live: an earlier call for this take has handed over already, and the file is the sound now.
  if (live.take === take) endLive(); else if (live.take) audio.pause();
}
function toggle(take) {
  // Resuming a finished result that is still in pieces: this press can start the file that could not start by itself.
  if (live.take === take && !playing(take) && take.done && audio.defaultPlaybackRate !== 1) play(take, position(take));
  else if (live.take === take) { if (playing(take)) live.ctx.suspend().then(() => mark(take)); else live.ctx.resume().then(() => mark(take)); }
  else if (playing(take)) audio.pause();
  else if (take.done) play(take, now.take === take && !audio.ended ? position(take) : 0);
  else note("It can play again when it is finished.");
}
audio.onplay = audio.onpause = audio.onended = () => { if (now.take) mark(now.take); };

const meterOf = (rate, bars = 25) => ({heights: [], peak: 0, count: 0, every: Math.round(rate / bars)});
function measure(meter, samples) { // one height for every 20 ms
  for (const s of samples) {
    meter.peak = Math.max(meter.peak, Math.abs(s));
    if (++meter.count % meter.every === 0) { meter.heights.push(meter.peak); meter.peak = 0; }
  }
}
const BARS = 160;
function squeeze(heights) { // grows from the left until the player is full, then each bar covers more sound
  const n = Math.min(BARS, heights.length), per = heights.length / n;
  return Array.from({length: n}, (_, i) => +Math.max(...heights.slice(Math.floor(i * per), Math.max(Math.floor((i + 1) * per), Math.floor(i * per) + 1))).toFixed(2));
}

const voiceOf = m => voices(m).length ? voiceName(value(m, "voice"))[0] : copied(m) || (refRole(m) && S.ref ? `Voice from ${S.ref.name}` : "");
const readers = (m, lines) => [...new Set(lines.map(({voice}) => !voice ? voiceOf(m) || m.name : voices(m).includes(voice) ? voiceName(voice)[0] : voice))].join(", ");
const nextSpeechTakeId = () => Math.max(Date.now(), (S.takes.at(-1)?.id ?? 0) + 1);
function speechTake(m, key, text, lines, format, there) {
  const role = refRole(m), voice = lines.length ? readers(m, lines) : voiceOf(m), first = lines[0]?.voice || m.params.voice && value(m, "voice");
  const tone = (voices(m).includes(first) ? voices(m).indexOf(first) : letters(lines[0]?.voice || copied(m) || (role && S.ref ? S.ref.name : m.id))) % TONES;
  return {
    kind: "speech", tone,
    text, key, model: m.id, ...placed(m, params(m), there), voice,
    values: {...S.values[m.id], ...role && !voices(m).includes(S.values[m.id]?.voice) && {voice: copied(m) || undefined}},
    ref: role && S.ref ? S.ref.name : "", format, rate: m.outputs.sample_rate,
    seconds: 0, bars: [], done: false, ...lines.length && {cast: lines},
  };
}
// What a result remembers of where it was made: the hardware here, or Cloud and only the settings it takes.
// Where a job goes is settled when the user starts it: a caller that waits for something first says it in `there`.
// The split button gives just this job permission, never the screen. The symbol is not saved with history.
const once = Symbol();
export const placed = (m, set, there = inCloud(m.id)) => there
  ? {cloud: true, name: m.name + " (Cloud)", set: cloudSet(m, set), ...typeof there === "symbol" && {singleCloud: true, [once]: there}}
  : {name: m.name, set, ...deviceField(m.id)};
async function speechInputs(m, reference, words) {
  const role = refRole(m);
  if (!reference || !role) return undefined;
  const inputs = {[role]: base64(new Uint8Array(await reference.wav.arrayBuffer()))};
  const textRole = Object.keys(m.inputs).find(name => isRefText(m.inputs[name]));
  if (words && textRole && !Object.values(m.params).some(isRefText)) inputs[textRole] = base64(new TextEncoder().encode(words));
  return inputs;
}
function requestSpeech(m, body, line, signal, take) {
  signal.throwIfAborted();
  const prompt = line.text, sent = line.voice ? {...body, prompt, params: lineSet(m, body.params, line.voice), inputs: undefined} : {...body, prompt};
  if (!body.cloud) return api("/v1/generate", {body: sent, signal});
  const [path, there] = cloudRequest(m, sent);
  return cloudFetch(path, {body: there, signal, take});
}
const speechQueue = [];
let speechQueueId = 0;

function speak(text = box.value.trim(), there) {
  const at = S.speech, m = S.manifests[at.model];
  if (!m) return;
  if (micOpen()) return note("Stop the recording first.");
  const key = keyOf(m.id), role = refRole(m), lines = cast(text, names(m)), format = lines.length ? "wav" : formatOf(m);
  if (!text) return box.focus();
  at.problem = role && refRequired(m) && !S.ref && !copied(m) ? {message: "This model copies a voice.", hint: "Press Choose a voice to record one, or to pick a file of 5 to 30 seconds."} : null;
  if (at.problem) return drawDock();
  const tag = tagOf(m.id), options = speechOptions(m, tag, at.stream, format);
  const take = speechTake(m, key, text, lines, format, there);
  const usesReference = !!role && !!S.ref && (!lines.length || lines.some(line => !line.voice));
  if (!usesReference) {
    take.ref = "";
    take.set = withoutReference(m, take.set);
    take.values = withoutReference(m, take.values);
  }
  const body = take.cloud ? {cloud: true, params: {...params(m), ...options}} : {model: key, ...deviceField(m.id), params: {...params(m, true), ...options}};
  if (!usesReference) body.params = withoutReference(m, body.params);
  const selected = lines.length ? lines.map(line => line.voice || body.params.voice) : [body.params.voice];
  const saved = role ? [...new Set(selected.filter(voice => voice && !m.params.voice?.values?.includes(voice)))] : [];
  const item = {id: ++speechQueueId, m, take, body, lines, saved, voiceTokens: captureVoiceTokens(saved), stream: options.stream, watch: watching(m, tag, at.stream), reference: usesReference ? S.ref : null, ...usesReference && {referenceText: S.refText}};
  box.value = "";
  grow();
  if (!at.job) return runSpeech(item, true);
  speechQueue.push(item);
  drawSpeechQueue();
  drawDock();
  note("Speech queued.");
}

async function checkSavedVoices(m, voices, signal) {
  if (!voices.length) return;
  const reply = await api("/v1/audio/voices?model=" + encodeURIComponent(m.id), {signal});
  const available = (await reply.json()).voices;
  const missing = voices.find(voice => !available.some(saved => saved.saved && saved.id === voice));
  if (missing) throw Error(`The voice ${missing} was deleted.`);
}

async function runSpeech(item, foreground = false) {
  const {m, lines, stream, reference, referenceText} = item, at = S.speech;
  const take = {...item.take, id: nextSpeechTakeId(), set: {...item.take.set}, values: {...item.take.values}};
  const body = {...item.body}, watch = foreground && item.watch;
  const {rate, text} = take, stop = new AbortController(), began = performance.now();
  const meter = meterOf(rate, 50), parts = [], piecewise = stream || lines.length > 0;
  at.job = {stop, began, take, doing: "Making speech"};
  S.takes.push(take);
  if (take.ref) trackReference(take, reference, foreground ? undefined : referenceText);
  addTake(take, foreground);
  drawDock();
  if (!foreground) drawSpeechQueue();
  drawLines(current());
  isCold(at.job);
  const add = pcm => {
    if (!pcm.length) return;
    const samples = Float32Array.from(pcm, s => s / 32768);
    const listening = live.take === take;
    if (listening) { take.first ??= performance.now() - began; hear(take, samples, meter.count / rate); }
    parts.push(pcm);
    measure(meter, samples);
    take.seconds = meter.count / rate;
    if (!listening) return;
    take.bars = squeeze(meter.heights);
    if (parts.length === 1) select(take); else if (S.on === take.id) wave(take);
  };
  try {
    if (foreground) {
      hush();
      openLive(rate);
      if (piecewise && watch) { live.take = take; live.next = 0; }
    } else if (item.saved.length) {
      checkVoiceTokens(item.voiceTokens);
      await checkSavedVoices(m, item.saved, stop.signal);
      checkVoiceTokens(item.voiceTokens);
    }
    if (reference) body.inputs = await speechInputs(m, reference, referenceText);
    const request = line => {
      if (!foreground) checkVoiceTokens(item.voiceTokens);
      return requestSpeech(m, body, line, stop.signal, take);
    };
    let sound;
    const mix = lines.length ? joined(rate, add) : {line() {}, hear: add, end() {}};
    if (piecewise) for (const line of lines.length ? lines : [{text}]) {
      mix.line(line.pause);
      const response = await request(line);
      if (!stream) { mix.hear((await decode(await response.blob(), rate)).pcm); continue; }
      let odd = new Uint8Array(0);
      for (const reader = response.body.getReader();;) {
        const {value: bytes, done} = await reader.read();
        if (done) break;
        const all = new Uint8Array(odd.length + bytes.length);
        all.set(odd); all.set(bytes, odd.length);
        odd = all.slice(all.length & ~1);
        mix.hear(new Int16Array(all.buffer.slice(0, all.length & ~1)));
      }
    }
    mix.end();
    if (piecewise) {
      sound = new Blob([wavHeader(meter.count * 2, rate), ...parts], {type: "audio/wav"});
      take.bars = squeeze(meter.heights);
    } else {
      sound = await (await request({text})).blob();
      try {
        const heard = await new OfflineAudioContext(1, 1, rate).decodeAudioData(await sound.arrayBuffer());
        meter.every = Math.round(heard.sampleRate / 50);
        measure(meter, heard.getChannelData(0));
        take.seconds = heard.duration;
        take.bars = squeeze(meter.heights);
      } catch { take.bars = [0]; } // a file type this browser cannot open can still be saved
    }
    if (!sound.size || piecewise && !meter.count) throw {message: "The model returned no sound.", hint: "Try a longer text."};
    stop.signal.throwIfAborted();
    if (!foreground && take.ref) linkQueuedReference(take, reference);
    take.took = performance.now() - began;
    take.done = true;
    await keep(take, sound);
    if (foreground && S.page === "create" && S.kind === "speech" && (!piecewise || !watch)) { select(take); play(take); }
    else if (live.take === take) { if (live.nodes.size) handOver(); else endLive(); }
  } catch (error) {
    if (live.take === take) endLive();
    drop(take);
    if (reference) reference.takes = reference.takes.filter(used => used !== take);
    if (foreground) giveBack("speech", text);
    if (!stop.signal.aborted && error.name !== "AbortError") {
      const failure = error.message ? error : {message: String(error), hint: ""};
      if (foreground) at.problem = failure;
      else { item.error = failure; speechQueue.push(item); drawSpeechQueue(); }
    }
  } finally {
    if (take.done) { drawTake(take); if (S.on === take.id) drawPlayer(); }
    finishSpeech();
  }
}

function drainSpeechQueue() {
  const next = speechQueue.findIndex(item => !item.error);
  if (S.speech.job || next === -1) return false;
  runSpeech(speechQueue.splice(next, 1)[0]);
  return true;
}

function finishSpeech() {
  S.speech.job = null;
  if (!drainSpeechQueue()) { drawDock(); drawLines(current()); }
}

async function makeLine(m, body, line, rate, signal) {
  const response = await requestSpeech(m, body, line, signal);
  return clipPCM((await decode(await response.blob(), rate)).pcm, rate);
}

async function lineTakeFields(result, rate, parts) {
  const meter = meterOf(rate, 50), chunk = 262144;
  for (let at = 44; at < result.sound.size; at += chunk) {
    const pcm = new Int16Array(await result.sound.slice(at, at + chunk).arrayBuffer());
    if (parts) {
      if (pcm.byteLength !== Math.min(chunk, result.sound.size - at)) throw Error("Could not read the whole recording.");
      parts.push(new Blob([pcm]));
    }
    measure(meter, Float32Array.from(pcm, sample => sample / 32768));
  }
  const bars = squeeze(meter.heights);
  return {cast: result.lines, seconds: result.frames / rate, bars: bars.length ? bars : [0]};
}

async function speakEditable(text = box.value.trim(), previous = null) {
  const at = S.speech, m = S.manifests[at.model];
  if (at.job || !m || inCloud(m.id) || !ready(m.id)) return;
  if (micOpen()) return note("Stop the recording first.");
  const {lines, tail} = previous ?? editableLines(text, names(m)), reference = S.ref, referenceText = S.refText;
  if (lines.length < (previous ? 1 : 2)) return note("Write at least two spoken lines.");
  if (refRequired(m) && !reference && !copied(m) && lines.some(line => !line.voice)) {
    at.problem = {message: "This model copies a voice.", hint: "Press Choose a voice to record one, or to pick a file of 5 to 30 seconds."};
    return drawDock();
  }
  const take = speechTake(m, keyOf(m.id), text, lines, "wav"), all = params(m, true);
  take.id = nextSpeechTakeId();
  if (lines.every(line => line.voice)) take.ref = "";
  take.lineEdit = {revision: 0, tail, params: all, reference: !!take.ref, defaultVoice: voiceOf(m) || m.name};
  const stop = new AbortController(), began = performance.now(), clips = new Map();
  at.problem = null;
  at.job = {stop, began, take, doing: "Making line 1"};
  S.takes.push(take);
  if (take.ref) reference.takes.push(take);
  hush();
  box.value = "";
  grow();
  addTake(take);
  drawDock();
  isCold(at.job);
  try {
    const inputs = take.ref ? await speechInputs(m, reference, referenceText) : undefined;
    const body = {model: take.key, ...take.device && {device: take.device}, params: {...all, response_format: "wav"}, inputs};
    for (const [index, line] of lines.entries()) {
      at.job.doing = `Making line ${index + 1} of ${lines.length}`;
      clips.set(line.id, await makeLine(m, body, line, take.rate, stop.signal));
    }
    const result = assembleLines(take.rate, lines, tail, null, clips);
    const fields = await lineTakeFields(result, take.rate);
    stop.signal.throwIfAborted();
    Object.assign(take, fields, {done: true, took: performance.now() - began});
    await keep(take, result.sound);
    select(take);
    if (current() === take && [document.body, $("#line-mode")].includes(document.activeElement)) $("#speech-lines-title").focus();
  } catch (error) {
    drop(take);
    giveBack("speech", text);
    if (error.name !== "AbortError") at.problem = {message: error.message || String(error), hint: error.hint || ""};
  } finally {
    finishSpeech();
  }
}

const isCold = job => job.take.cloud || api("/v1/models/loaded").then(r => r.json()).then(({data}) => {
  const {key, model, device} = job.take, m = S.models.get(model);
  if (!m) return;
  const place = device ?? placeOf(m, m.precisions.find(p => `${m.id}:${p.id}` === key) ?? m);
  job.cold = !data.some(x => x.id === key && x.device === place && x.state !== "loading");
}, () => {});
const base64 = bytes => { let text = ""; for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768)); return btoa(text); };
// Any format the browser can play becomes the 16-bit mono sound that the models take.
async function decode(file, rate) {
  const sound = await new OfflineAudioContext(1, 1, rate).decodeAudioData(await file.arrayBuffer());
  const channels = Array.from({length: sound.numberOfChannels}, (_, c) => sound.getChannelData(c)), pcm = new Int16Array(sound.length);
  for (let i = 0; i < pcm.length; i++) {
    let sum = 0;
    for (const channel of channels) sum += channel[i];
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(sum / channels.length * 32768)));
  }
  return {pcm, seconds: sound.duration};
}

const lineChanges = new Set();
let lineDraft = null;
const lineEditor = $("#speech-line-editor"), lineText = $("#speech-line-text");
function speechLineVoice(take, line) {
  if (line.voice) {
    const m = S.manifests[take.model];
    return m && voices(m).includes(line.voice) ? voiceName(line.voice)[0] : line.voice;
  }
  return take.lineEdit.reference && !take.ref && take.set.voice ? take.set.voice : take.lineEdit.defaultVoice;
}
const lineButton = (line, action) => `speech-line-${line.id}-${action}`;
const revealLineFocus = control => control.scrollIntoView({block: "nearest", inline: "nearest"});
async function editableSound(take) {
  if (unsaved.has(take.id)) return unsaved.get(take.id);
  let revision;
  const sound = await records("readonly", (takes, sounds) => {
    takes.get(take.id).onsuccess = ({target: {result}}) => { revision = result?.lineEdit?.revision; };
    return sounds.get(take.id);
  });
  if (!sound || revision !== take.lineEdit.revision) throw Error("This recording changed in another tab. Open it again after reloading the page.");
  return sound;
}

async function playEditableLine(take, line) {
  if (micOpen()) return note("Stop the recording first, then play it.");
  const request = now.pending = {};
  endLive();
  quiet();
  try {
    if (now.take === take && now.line?.id === line.id) {
      if (!audio.paused) return audio.pause();
      if (audio.ended) audio.currentTime = 0;
    } else {
      const sound = await editableSound(take);
      if (current() !== take || now.pending !== request || !take.cast.includes(line)) return;
      setSound(take, lineWav(sound, line, take.rate), line);
    }
    await audio.play();
  } catch (error) {
    if (now.pending === request) note(error.name === "NotAllowedError" ? "Press Play again to hear this line." : error.message);
  } finally {
    if (now.pending === request) now.pending = null;
  }
}

async function remakeLine(take, line, signal) {
  const m = await manifest(take.model);
  if (!line.voice && take.ref && !sameSound(take)) throw Error(lostSound(take));
  const voice = line.voice || take.set.voice || take.lineEdit.params.voice;
  if (voice && refRole(m) && !m.params.voice?.values?.includes(voice)) await checkSavedVoices(m, [voice], signal);
  let set = take.lineEdit.params;
  if (take.lineEdit.reference && !take.ref && take.set.voice) set = lineSet(m, set, take.set.voice);
  const inputs = !line.voice && take.ref ? await speechInputs(m, S.ref, S.refText) : undefined;
  const body = {model: take.key, ...take.device && {device: take.device}, params: {...set, response_format: "wav"}, inputs};
  return makeLine(m, body, line, take.rate, signal);
}

function editedScript(lines, tail) {
  const pause = seconds => seconds ? `[pause:${+seconds.toFixed(3)}s] ` : "";
  const text = lines.map(line => pause(line.pause) + (line.voice ? `${line.voice}: ` : "") + line.text).join("\n");
  return text ? (text + (tail ? ` ${pause(tail).trimEnd()}` : "")) : "";
}

async function storeLineEdit(take, result, signal) {
  // WebKit can save the entire old recording for each slice of a stored WAV.
  // Keep the bytes we already read for the waveform, without any references to the old file.
  const parts = [wavHeader(result.frames * 2, take.rate)];
  const fields = await lineTakeFields(result, take.rate, parts);
  const sound = new Blob(parts, {type: "audio/wav"});
  fields.lineEdit = {...take.lineEdit, revision: take.lineEdit.revision + 1};
  fields.voice = [...new Set(result.lines.map(line => speechLineVoice(take, line)))].join(", ");
  fields.text = editedScript(result.lines, fields.lineEdit.tail) || "Empty recording";
  signal.throwIfAborted();
  if (!S.takes.includes(take)) return;
  if (unsaved.has(take.id)) unsaved.set(take.id, sound);
  else {
    let saved = false;
    await records("readwrite", (takes, sounds) => {
      takes.get(take.id).onsuccess = ({target: {result: previous}}) => {
        if (previous?.lineEdit?.revision !== take.lineEdit.revision) return;
        takes.put({...previous, ...fields});
        sounds.put(sound, take.id);
        saved = true;
      };
    }, signal);
    if (!saved) throw Error("This recording changed in another tab. Reload to edit it again.");
  }
  Object.assign(take, fields);
  if (now.take === take) setSound(null, null);
  drawTake(take);
  if (current() === take) drawPlayer();
}

function openLineEditor(take, line, ordinal) {
  closeMenu();
  lineDraft = {take, id: line.id};
  $("#speech-line-editor-title").textContent = `Edit line ${ordinal}`;
  lineText.setCustomValidity("");
  lineText.value = line.text;
  lineEditor.showModal();
}

async function useEditableLine(take, id, action, text) {
  const line = take.cast.find(item => item.id === id);
  if (!line) return;
  if (action === "play") return playEditableLine(take, line);
  const at = S.speech, redo = action === "redo";
  if (lineChanges.has(take.id) || (redo || action === "edit") && at.job) return;
  const ordinal = take.cast.indexOf(line) + 1;
  if (action === "edit") return openLineEditor(take, line, ordinal);
  const stop = new AbortController();
  lineChanges.add(take.id);
  if (redo) at.job = {stop, began: performance.now(), take, doing: `Redoing line ${ordinal}`};
  drawLines(take);
  drawDock();
  try {
    const sound = await editableSound(take);
    const result = await editLine(take.rate, take.cast, take.lineEdit.tail, sound, id, action, item => remakeLine(take, item, stop.signal), text);
    if (!result) return;
    await storeLineEdit(take, result, stop.signal);
    if (redo) note(`Line ${ordinal} is ready.`);
  } catch (error) {
    if (error.name !== "AbortError") note(error.message || String(error));
  } finally {
    lineChanges.delete(take.id);
    if (current() === take) drawLines(take, take.cast[Math.min(ordinal - 1, take.cast.length - 1)]);
    if (redo) finishSpeech(); else drawDock();
  }
}

function drawLines(take, fallback) {
  const panel = $("#speech-lines"), list = $("ol", panel), status = $("[role=status]", panel);
  panel.hidden = S.kind !== "speech" || !take?.lineEdit || !take.done;
  if (panel.hidden) return;
  const active = document.activeElement, inside = panel.contains(active), focus = inside && active.id;
  const busy = lineChanges.has(take.id), redoing = S.speech.job?.take === take && busy;
  status.textContent = redoing ? S.speech.job.doing : take.cast.length ? "" : "No lines in this recording.";
  list.innerHTML = take.cast.map((line, i) => {
    const ordinal = i + 1;
    const button = (action, label, edge = false) => {
      const waiting = action !== "play" && (busy || (action === "redo" || action === "edit") && S.speech.job);
      const disabled = edge ? "disabled" : waiting ? 'aria-disabled="true"' : "";
      const editor = action === "edit" ? 'aria-haspopup="dialog"' : "";
      return `<button type="button" class="chip" id="${lineButton(line, action)}" data-line-action="${action}" data-line-id="${line.id}" aria-label="${label} line ${ordinal}" ${editor} ${disabled}>${label}</button>`;
    };
    const controls = button("play", "Play") + button("redo", "Redo") + button("edit", "Edit text") + button("up", "Move up", !i)
      + button("down", "Move down", i === take.cast.length - 1) + button("remove", "Remove");
    return `<li><div class="speech-line"><span class="dim">${ordinal}. ${esc(speechLineVoice(take, line))}</span>
      <p${vietnamese(line.text)}>${esc(line.text)}</p><div class="chips">${controls}</div></div></li>`;
  }).join("");
  if (inside) {
    const same = focus && document.getElementById(focus);
    const line = take.cast.find(item => item.id === Number(active.dataset.lineId)) ?? fallback;
    const target = same && !same.disabled ? same : (line && document.getElementById(lineButton(line, "play"))) ?? $("#speech-lines-title");
    target.focus({preventScroll: true});
    revealLineFocus(target);
  }
  markLine(take);
}

function markLine(take) {
  if (current() !== take || !take.lineEdit || $("#speech-lines").hidden) return;
  for (const [index, line] of take.cast.entries()) {
    const button = document.getElementById(lineButton(line, "play"));
    if (!button) continue;
    const label = now.take === take && now.line?.id === line.id && !audio.paused ? "Pause" : "Play";
    button.textContent = label;
    button.setAttribute("aria-label", `${label} line ${index + 1}`);
  }
}

// Results: a list, and one player for the chosen one
const clock = s => `${s < 3600 ? "" : Math.floor(s / 3600) + ":"}${String(Math.floor(s / 60) % 60).padStart(s < 3600 ? 1 : 2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const path = bars => bars.map((v, i) => { const h = Math.max(.5, Math.min(1, v * 1.25) * 18); return `M${i * 4 + 2} ${20 - h}V${20 + h}`; }).join("");
const secs = ms => `${(ms / 1000).toFixed(ms < 10 ? 3 : ms < 1000 ? 2 : 1)} s`; // a fast model is not "0.0 s"
const facts = take => [take.first && `first sound ${secs(take.first)}`, take.took && `made in ${secs(take.took)}`].filter(Boolean).join(", ");
const who = take => [take.voice, take.name].filter(Boolean).join(", ");
const row = take => document.getElementById("t-" + take.id);
const current = () => S.takes.find(t => t.id === S.on);
const face = take => take.bars.length ? icon(playing(take) ? "pause" : "play") : glyph(who(take));
const emptyLines = take => take.lineEdit && !take.cast.length;
const takeHTML = take => `<button type="button" class="round" data-tool="play" aria-label="Play" ${take.bars.length && !emptyLines(take) ? "" : "disabled"}>${face(take)}</button><button type="button" class="pick" data-tool="select"><span${vietnamese(take.text)}>${esc(take.text)}</span><small${vietnamese(who(take))}>${star(take)}${esc(who(take))}</small></button><time>${take.done ? clock(take.seconds) : ""}</time>`;
const element = take => { const el = document.createElement("li"); el.className = "take" + (take.bars.length ? "" : " wait"); el.id = "t-" + take.id; el.dataset.tone = take.tone; el.innerHTML = takeHTML(take); if (take.id === S.on) el.setAttribute("aria-current", "true"); return el; };
function drawTake(take) {
  const el = row(take), focus = el?.contains(document.activeElement) && document.activeElement.dataset.tool;
  if (!el) return;
  el.classList.toggle("wait", !take.bars.length);
  el.innerHTML = takeHTML(take);
  if (focus) $(`[data-tool="${focus}"]`, el)?.focus({preventScroll: true});
}
// The list names each day above its first result. A take's id is the time it was made.
function dayNames() {
  let last = "";
  const midnight = at => new Date(at).setHours(0, 0, 0, 0);
  for (const li of $$("#takes>li")) {
    const at = Number(li.id.slice(2)), ago = Math.round((midnight(Date.now()) - midnight(at)) / 864e5);
    const day = ago === 0 ? "Today" : ago === 1 ? "Yesterday" : new Date(at).toLocaleDateString([], {dateStyle: "long"});
    li.dataset.day = day === last ? "" : day;
    last = day;
  }
}
function addTake(take, reveal = true) {
  $("#takes").prepend(element(take));
  dayNames();
  drawEmpty();
  tick();
}
function drawTakes() {
  const all = listed("speech"), shown = all.slice(0, S.shown);
  $("#takes").replaceChildren(...shown.map(element));
  dayNames();
  $("#earlier").hidden = shown.length === all.length;
  drawEmpty();
}
function drawEmpty() {
  $("#empty").hidden = S.takes.some(t => t.kind === S.kind);
  showTools();
  $("#empty h2").textContent = PICTURES[S.kind] ?? (S.kind === "speech" ? "Type something and hear it" : "Drop a recording and read it");
  $("#empty p").textContent = inCloud(S.model) ? "It runs in KittenML Cloud." : "Everything runs on this computer.";
}
function giveBack(kind, text) { // the words of something that failed or was cancelled, if nothing new was typed
  if (S.typing !== kind) S[kind].text ||= text;
  else if (!box.value) { box.value = text; grow(); }
}
function drop(take) {
  S.takes = S.takes.filter(t => t !== take);
  row(take)?.remove();
  dayNames();
  if (S[take.kind].on === take.id) select(S.takes.findLast(t => t.kind === take.kind), take.kind);
  drawEmpty();
}
function select(take, kind = take?.kind ?? S.kind, fresh) {
  S[kind].on = take?.id;
  if (kind !== S.kind) return;
  if (lineEditor.open && lineDraft?.take !== take) lineEditor.close();
  now.pending = null;
  S.asking = S.editing = null;
  for (const el of $$("[aria-current=true]")) el.removeAttribute("aria-current");
  if (take) { row(take)?.setAttribute("aria-current", "true"); if (kind === "speech") drawTake(take); }
  drawEmpty();
  if (kind === "transcription") drawPaper(); else if (kind in PICTURES) drawStage(fresh);
  drawLines(take);
  drawPlayer();
}
const tool = (name, text, more = "") => `<button type="button" id="tool-${name}" data-tool="${name}" title="${text}" aria-label="${text}" ${more}>${icon(name)}</button>`;
function drawPlayer() {
  const take = current(), el = $("#player");
  const seen = take?.kind in PICTURES;
  el.hidden = !(seen || take?.bars.length) || take.kind !== "speech" && !take.done || seen && S.page === "models"; // a sound can go on playing there; a picture's bar is its own screen's
  el.classList.toggle("seen", seen);
  if (el.hidden) return;
  const menuOf = kind => `data-menu="${kind}" aria-haspopup="dialog" aria-expanded="${S.menu === kind}"`;
  el.dataset.tone = take.tone;
  const noLines = emptyLines(take) ? "disabled" : "";
  const line = `<svg viewBox="0 0 ${(take.done ? take.bars.length : BARS) * 4} 40" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke" d="${path(take.bars)}"/></svg>`;
  swap(el, (seen ? `<b>${esc(take.text)}</b>` : `<button type="button" class="round" id="tool-play" data-tool="play" ${noLines}></button><div class="wave" id="seek" role="slider" tabindex="${noLines ? -1 : 0}" aria-label="Position" aria-valuemin="0" aria-valuemax="${take.seconds.toFixed(1)}">${line}${line}</div><time></time>${take.done ? `<select id="speed" aria-label="Playback speed" title="Playback speed">${SPEEDS.map(speed => `<option value="${speed}"${speed === audio.defaultPlaybackRate ? " selected" : ""}>${speed}×</option>`).join("")}</select>` : "<span></span>"}`)
    + (seen ? "" : `<label class="volume">Volume <input id="volume" type="range" min="0" max="100" value="${Math.round(volume * 100)}" aria-label="${nativeVolume ? "Playback volume" : "Live playback volume; use device controls for saved sound"}">${nativeVolume ? "" : "<span>Use device controls for saved sound</span>"}</label>`)
    + (!take.done ? `<div class="tools"></div>` : S.asking === take.id ? `<div class="tools"><span>Delete it?</span><button type="button" class="chip danger" data-tool="delete">Delete</button><button type="button" class="chip" id="tool-keep" data-tool="keep">Keep</button></div>`
      : `<div class="tools">${seen ? pictureTools(take) : take.kind === "speech" ? tool("again", take.singleCloud ? "Say it again in Cloud" : "Say it again", noLines) + tool("edit", "Edit the text", noLines) + tool("save", `Save ${take.format.toUpperCase()}`, noLines)
        : tool("again", "Transcribe again") + (take.lines.length ? tool("edit", "Correct the text", `aria-pressed="${S.editing === take.id}"`) + tool("copy", "Copy the text") : "") + tool("save", "Save", menuOf("save"))}${tool("star", take.star ? "Remove from favourites" : "Keep in favourites", `aria-pressed="${!!take.star}"`)}${tool("code", "Command and API request", menuOf("code"))}${tool("bin", "Delete")}</div>`)
    + `<p${vietnamese(who(take))}>${seen ? esc(pictureFacts(take)) : `${esc(who(take))}<span>${facts(take) && ", " + facts(take)}</span>`}</p>`);
  if (!seen) mark(take);
}
function mark(take) { // the parts that change when it starts or stops
  const small = row(take)?.querySelector(".round");
  if (small) { small.innerHTML = face(take); small.setAttribute("aria-label", playing(take) ? "Pause" : "Play"); }
  if (S.on === take.id && !$("#player").hidden) { const big = $("#tool-play"); big.innerHTML = face(take); big.setAttribute("aria-label", playing(take) ? "Pause" : "Play"); place(take); }
  markLine(take);
  tick();
}
function place(take) {
  const bar = $("#seek"), time = $("#player time"), at = position(take), text = `${clock(at)} / ${clock(take.seconds)}`;
  if (S.on !== take.id || !bar) return;
  if (take.kind === "transcription") followText(take, at);
  // While a stream grows, its bars fill only part of the player.
  bar.style.setProperty("--at", (take.seconds ? at / take.seconds * (take.done ? 100 : take.bars.length / BARS * 100) : 0) + "%");
  if (time.textContent !== text) { time.textContent = text; bar.setAttribute("aria-valuenow", at.toFixed(1)); bar.setAttribute("aria-valuetext", text); }
}
const wave = take => { for (const p of $$("#seek path")) p.setAttribute("d", path(take.bars)); };
let frame = 0;
const tick = () => { frame ||= requestAnimationFrame(step); };
function step() {
  frame = 0;
  const {job} = S, wait = job && (job.take.kind === "transcription" ? $("#status") : !job.take.bars.length && row(job.take)?.querySelector("small"));
  if (wait) { const text = `${job.cold ? "Loading the model" : job.doing}, ${clock((performance.now() - job.began) / 1000)}`; if (wait.textContent !== text) wait.textContent = text; }
  const take = live.take ?? now.take;
  if (take) place(take);
  if (wait || take && playing(take)) tick();
}

// The box
const box = $("#text");
function grow() { box.style.flex = "none"; box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 320) + "px"; box.style.flex = ""; drawCast(); } // measured unstretched
const chip = (menu, inner, text) => `<button type="button" class="chip" id="c-${menu}" data-menu="${menu}" aria-haspopup="dialog" aria-expanded="${S.menu === menu}" ${text ? `aria-label="${text}" title="${text}"` : ""}>${inner}</button>`;
function drawSpeechQueue() {
  const panel = $("#speech-queue"), list = $("ol", panel), focus = document.activeElement;
  const row = list.contains(focus) && focus.closest("li");
  const nearby = row && (row.nextElementSibling ?? row.previousElementSibling)?.id;
  panel.hidden = speechQueue.length === 0;
  list.innerHTML = speechQueue.map(({id, take, error}) => {
    const button = (action, label) => `<button type="button" class="chip" id="speech-queue-${id}-${action}" data-queue-action="${action}" data-queue-id="${id}" aria-describedby="speech-queue-${id}-prompt">${label}</button>`;
    return `<li id="speech-queue-${id}"><p class="dim">${error ? "Failed" : "Waiting"} · ${esc(take.name)}${take.voice ? " · " + esc(take.voice) : ""}</p>
      <p id="speech-queue-${id}-prompt"${vietnamese(take.text)}>${esc(take.text)}</p>${error ? problem(error) : ""}
      <div class="chips">${error ? button("retry", "Retry") + button("dismiss", "Dismiss") : button("cancel", "Cancel")}</div></li>`;
  }).join("");
  if (row) {
    const neighbor = nearby && document.getElementById(nearby)?.querySelector("button");
    const target = document.getElementById(focus.id) || neighbor || $("button", list) || $("#queue-speech") || $("#go") || box;
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "nearest", inline: "nearest"});
  }
}

// "Run on this computer" and "Remove key": what waits or runs for Cloud is cancelled. Without a kind, on every screen.
function stopCloud(kind) {
  if (kind) delete S[kind].once;
  if (!kind || kind === "speech") {
    const held = [S.speech.job, ...speechQueue].filter(item => item?.take.cloud);
    if (held.length) giveBack("speech", held.map(item => item.take.text).join("\n\n"));
    speechQueue.splice(0, speechQueue.length, ...speechQueue.filter(item => !item.take.cloud)); // before the abort, which starts the next
    if (S.speech.job?.take.cloud) S.speech.job.stop.abort();
    drawSpeechQueue();
  }
  if (!kind || kind === "transcription") {
    const {job} = S.transcription;
    if (S.files.cloud) S.files = [];
    if (job?.take.cloud && job.doing !== "Listening") job.stop.abort(); // a recording goes on: it is kept, and not sent
  }
  cancelCloud(kind);
}

// Repeat a single Cloud job without moving the next job to Cloud. Only the choice is stored, never the permission.
export function moveToCloud(take) {
  if (take.singleCloud) { take[once] = S[take.kind].once ??= Symbol(); return; }
  if (!take.cloud || S[take.kind].cloud) return;
  where(take.model, true);
  choose(take.model).then(drawBox);
}

function useSpeechQueue(id, action) {
  const index = speechQueue.findIndex(item => item.id === id);
  if (index === -1) return;
  const [item] = speechQueue.splice(index, 1);
  if (action === "retry") {
    delete item.error;
    moveToCloud(item.take);
    speechQueue.push(item);
    if (drainSpeechQueue()) return;
  }
  drawSpeechQueue();
}

function drawDock() {
  const m = S.manifests[S.model];
  drawLineMode(m);
  if (!m) { $("#alert").innerHTML = S.problem ? problem(S.problem) : ""; return; }
  const key = keyOf(m.id), p = precisionOf(m.id), job = S.pulls[key], bar = $("#bar"), focus = document.activeElement;
  const remote = inCloud(m.id);
  const cloudRecording = S.kind === "transcription" && cloud.allows(S.job?.take);
  const inside = bar.contains(focus);
  const queue = S.kind === "speech" && S.job && ready(m.id), verb = (S.kind === "speech" ? "Generate" : "Run") + (remote ? " in cloud" : "");
  const voice = S.kind === "speech" && (voices(m).length || refRole(m))
    ? `<button type="button" class="chip" id="c-voice" popovertarget="voice-sheet" data-tone="${voices(m).indexOf(value(m, "voice")) % TONES}" aria-label="Voice: ${esc(voiceLabel(m))}">${glyph(voiceLabel(m))}<span>${esc(voiceLabel(m))}</span>${icon("down")}</button>` : "";
  const split = !S.job && !remote && !active(job) && !(S.kind === "transcription" && S.files.length) && cloud.url && (!cloud.status || cloud.models.has(m.id));
  const run = S.job ? `<button type="button" class="get end" id="go" data-act="stop">${icon("stop")}${cloudRecording && S.job.doing === "Listening" ? "Stop and send to Cloud" : "Stop"}</button>`
      : remote && !cloudReady() ? `<button type="button" class="get end" id="go" disabled>${S.kind === "transcription" ? "Record" : verb}</button>`
      : !remote && active(job) ? `<div class="load end">${pulling(key, job)}<button type="button" class="chip" id="go" data-cancel="${esc(key)}">Cancel</button></div>`
      : ready(m.id) ? S.kind !== "transcription" ? `<button type="button" class="get end" id="go" data-act="${S.kind === "speech" ? "speak" : "create"}">${icon("send")}${verb}${matchMedia("(pointer:fine)").matches ? ' <kbd aria-hidden="true">Enter</kbd>' : ""}</button>` : `<button type="button" class="get end" id="go" data-act="record">${icon("record")}Record</button>`
      : p.available && !p.needs_conversion ? `<button type="button" class="get end" id="go" data-act="pull-go">${icon("save")}${load(p)}</button>` : "";
  const cloudRun = `<button type="button" class="get" id="cloud-run" data-act="cloud-run" aria-label="Run in KittenML Cloud" title="Run in KittenML Cloud">${icon("cloud")}${run ? "" : "Run in Cloud"}</button>`;
  swap(bar, chip("model", `<span>${esc(m.name)}</span>${cloud.opened ? `<em class="tag">${remote || cloudRecording ? "Cloud" : "Runs here"}</em>` : ""}${icon("down")}`) + voice
    + (queue ? '<button type="button" class="chip" id="queue-speech" data-act="speak">Queue speech</button>' : "")
    + (split ? `<div class="split end">${run}${cloudRun}</div>` : run));
  if (inside && document.activeElement === document.body) {
    const target = $("#go") ?? (focus.id === "queue-speech" ? box : null);
    target?.focus({preventScroll: true});
    if (focus.id === "queue-speech") target?.scrollIntoView({block: "nearest", inline: "nearest"});
  }
  const elsewhere = otherDevice(S.models.get(m.id)), hint = elsewhere ? `Choose ${deviceName(elsewhere)} under Run on, in Settings.` : `See: multimodal show ${m.id}`;
  const failed = S.problem ?? (remote ? null : job?.state === "failed" ? job.error : needsSetup(m.id, p) ? {message: "This model cannot be downloaded here.", hint} : null), warn = !remote && !failed && !ready(m.id) && !active(job) && advice(S.models.get(m.id));
  const suggestion = !remote && !failed && !active(job) && modelSuggestion(S.kind);
  const alert = $("#alert"), html = failed ? problem(failed) : suggestion ? `<div class="suggestion"><p class="warn">${esc(short(S.models.get(m.id), p))}</p><button type="button" class="chip" id="suggest-try" data-suggest="${esc(suggestion.id)}">Try ${esc(suggestion.name)}</button><button type="button" class="chip" id="suggest-dismiss" data-act="suggest-dismiss" aria-label="Dismiss suggestion">Dismiss</button></div>` : warn ? `<p class="warn">${esc(warn)}</p>` : "";
  if (alert.innerHTML !== html) swap(alert, html);
  drawCloud();
}
// A Cloud click is for one job. Keep its screen local, including drops, queued speech and the Enter shortcut.
const cloudDialog = $("#cloud-dialog"), suggested = new Set();
function runOnce() {
  const ticket = S[S.kind].once ??= Symbol();
  if (S.kind === "speech") speak(undefined, ticket);
  else if (S.kind === "transcription") record(ticket);
  else create(ticket);
}
function offerCloud(local = "") {
  const {model} = S, input = box.value, m = S.manifests[model];
  if (S.kind === "transcription" && (translates(m) && S.values[model]?.translate || value(m, "diarizer"))) {
    S.problem = {message: "Translation and speaker labels work only on this computer.", hint: "Turn them off in Settings to record in Cloud."};
    return drawDock();
  }
  if (S.kind !== "transcription" && !input.trim()) return box.focus();
  if (!local && cloudReady() && cloud.models.has(model)) return runOnce();
  const form = $("form", cloudDialog), field = $("#cloud-once-key"), submit = $("[type=submit]", form), message = $("#cloud-message");
  // A file chosen before the dialog opened can finish decoding while we check the key.
  const {kind} = S, files = () => kind === "speech" ? [S.ref, S.refText] :
    Object.entries(S[kind].refs).flatMap(([role, refs]) => [role, ...refs]);
  const selected = files();
  function current() {
    if (!cloudDialog.open || form.onsubmit !== confirm) return false;
    const now = files();
    if (kind === S.kind && model === S.model && input === box.value && !S.job && !inCloud(model) &&
        now.length === selected.length && now.every((item, i) => item === selected[i])) return true;
    cloudDialog.close();
    note("The inputs changed. Review them and try again.");
    return false;
  }
  function confirm(event) { event.preventDefault(); if (!submit.disabled && current()) check(true); }
  async function check(confirmed) {
    submit.disabled = true;
    message.textContent = "Checking your key…";
    if (!field.disabled) await saveKey(field.value);
    else if (!cloud.status) await openCloud();
    if (!current()) return;
    const missing = cloud.status && !cloud.models.has(model);
    if (confirmed && cloud.status && !missing && !cloudReady()) {
      message.textContent = "Starting Cloud…";
      await deploy();
      if (!current()) return;
    }
    if (!missing && !cloud.problem && cloudReady()) {
      cloudDialog.close();
      return runOnce();
    }
    message.textContent = missing ? "This model is not available in Cloud." : [cloud.problem?.message, cloud.problem?.hint].filter(Boolean).join(" ");
    field.disabled = field.parentElement.hidden = !!cloud.key;
    submit.disabled = !!missing;
    if (!cloud.key) field.focus();
  }
  field.disabled = field.parentElement.hidden = !!(cloud.key || store.get("cloud-key"));
  field.value = "";
  $("#cloud-reason").textContent = local || "Use Cloud if this model is too demanding for your computer.";
  $("#cloud-local").hidden = !local;
  $("#cloud-local").textContent = $("#go")?.dataset.act === "pull-go" ? "Download here" : "Run here";
  message.textContent = "";
  submit.disabled = false;
  form.onsubmit = confirm;
  $("#cloud-local").onclick = () => {
    const go = current() ? $("#go") : null;
    cloudDialog.close();
    go?.click();
  };
  cloudDialog.showModal();
  if (!local && field.disabled && !cloud.status) check(false); // a saved key: run directly only if already deployed
}
// One suggestion per model and precision per tab. Job timing starts after the download and queue.
function suggestCloud() {
  if (!$("#cloud-run") || S.kind === "transcription" || !box.value.trim()) return false;
  const key = keyOf(S.model), device = S.runOn[S.model];
  if (suggested.has(key)) return false;
  const local = t => t.key === key && !t.cloud && t.device === device && t.done && !t.failed;
  const last = S.takes.findLast(local);
  const settings = params(S.manifests[S.model], true);
  const slow = last?.took >= 60000 && (S.kind === "speech" ? !last.cast && box.value.trim().length >= last.text.length
    : ["width", "height", "steps", "frames"].every(name => !last.set[name] || settings[name] >= last.set[name]));
  const m = S.models.get(S.model), p = precisionOf(S.model);
  // A small test tells us little about a full-size run. Distilled has a fixed step count.
  const large = s => S.kind === "image" ? s.width * s.height >= 1024 * 1024 && s.steps >= 9
    : S.kind === "video" && s.width * s.height >= 768 * 448 && s.frames >= 9 && (s.steps == null || s.steps >= 6);
  const firstLarge = placeOf(m, p) === "cpu" && large(settings) && !S.takes.some(t => local(t) && t.set && large(t.set));
  const reason = short(m, p) || (slow && `Your last local run of this model took ${clock(last.took / 1000)}. Try Cloud for this run?`) ||
    (firstLarge && (S.kind === "image" ? "An image" : "A video") + " this size can take several minutes on a CPU. Cloud uses a GPU.");
  if (!reason) return false;
  suggested.add(key);
  offerCloud(reason);
  return true;
}
$("#cloud-cancel").onclick = () => cloudDialog.close();
cloudDialog.onclose = () => { $("#cloud-once-key").value = ""; };

// Above a model that runs in Cloud: that the input leaves this computer, and what Cloud needs before it can run.
let cloudShown = "", asking = false;
function drawCloud() {
  const el = $("#cloud"), m = S.manifests[S.model], remote = !!m && inCloud(m.id), {key, status, problem: wrong} = cloud;
  el.hidden = !(remote || cloud.url && asking);
  if (el.hidden) return;
  const button = (act, text) => `<button type="button" class="chip" id="${act}" data-act="${act}">${text}</button>`;
  const starting = status?.state === "starting", here = remote && usable(S.models.get(m.id)).length > 0;
  const body = !key ? `<form id="cloud-form"><label for="cloud-key">Your KittenML API key</label><input type="password" id="cloud-key" autocomplete="off" required placeholder="Paste your key"><button type="submit" class="get">Save key</button></form><p class="dim">No key yet? Get one at platform.kittenml.com. Saved in this browser.</p>`
    : !status ? (wrong ? "" : `<p role="status">Checking your key…</p>`)
    : !status.deployed ? `<button type="button" class="get" id="cloud-deploy" data-act="cloud-deploy">Deploy<small>First week free, then billed to your KittenML account per second of GPU time</small></button>`
    : starting ? `<p><span role="status">Cloud is starting. This can take a few minutes.</span> <span id="cloud-waited"></span></p>`
    : status.state === "unavailable" ? `<p>Cloud cannot run anything right now. Try again later.</p>`
    : `<p class="dim">${Date.parse(status.free_until) > Date.now() ? `Free until ${new Date(status.free_until).toLocaleDateString("en", {day: "numeric", month: "long"})}, then billed` : "Billed"} to your KittenML account per second of GPU time.</p>`;
  const actions = !remote ? button("cloud-later", "Not now") : (!key || starting) && here ? button("cloud-here", "Run on this computer") : "";
  const html = `<h2>${remote ? "Runs in KittenML Cloud: your input leaves this computer" : "KittenML Cloud"}</h2>${body}${wrong ? problem(wrong) : ""}<div class="chips">${actions}${key ? button("cloud-forget", "Remove key") : ""}</div>`;
  if (html !== cloudShown) swap(el, cloudShown = html);
  waited();
}
function waited() {
  const el = $("#cloud-waited");
  if (el && cloud.since) el.textContent = clock((Date.now() - cloud.since) / 1000);
}
setInterval(waited, 1000);
cloud.allows = take => !!take?.cloud && (take.singleCloud ? !!take[once] && take[once] === S[take.kind].once : S[take.kind].cloud);
cloud.changed = () => {
  if (!cloud.key) for (const kind in FIRST_MODEL) delete S[kind].once;
  // A model that Cloud does not list runs here.
  for (const kind in FIRST_MODEL) if (S[kind].cloud && cloud.models.size && !cloud.models.has(S[kind].model)) S[kind].cloud = false;
  if (S.page === "models") drawRows();
  else if (S.manifests[S.model]) {
    drawDock();
    if (S.kind in PICTURES) swap($("#voices"), drawShapes(S.manifests[S.model])); // previews run only here
    drawSettings();
    drawEmpty();
  }
  if (S.menu === "model") openMenu("model", true);
  if (S.kind === "transcription" && S.files.cloud && S.files.length && !S.job && inCloud(S.model) && cloudReady()) useFiles(S.files);
};
// The key is saved: the model on screen moves to Cloud, or else the first one of its kind that Cloud has.
async function useKey(key) {
  // Saving the key can outlast "Not now" or a change of model.
  const {model, page} = S, choice = asking = Symbol();
  await saveKey(key);
  if (asking !== choice || S.model !== model || S.page !== page) return;
  const id = cloud.models.has(S.model) ? S.model : list(S.kind).find(m => cloud.models.has(m.id))?.id;
  if (!cloud.key || !id) return;
  asking = false;
  where(id, true);
  await pickModel(id);
  drawBox();
  drawEmpty();
}
function drawVoices() {
  if (S.kind === "transcription") { drawDrop(); swap($("#voices"), ""); swap($("#transcripts"), history()); return showTools(); }
  const m = S.manifests[S.model], all = m ? voices(m) : [];
  if (S.kind in PICTURES) { if (m) { drawRefs(m); swap($("#voices"), drawShapes(m)); } return; }
  swap($("#voices"), (m ? drawCopy(m) : "") + (all.length ? `<div class="head"><h2>${all.length} voices</h2>${all.length > 12 ? `<input type="search" id="voice-find" placeholder="Search voices" aria-label="Search voices">` : ""}</div><div class="cards">${all.map((x, i) => { const [name, region] = voiceName(x); return `<button type="button" data-voice="${esc(x)}" data-tone="${i % TONES}" aria-pressed="${x === value(m, "voice")}"><span><b${vietnamese(name)}>${esc(name)}</b><small>${region}</small></span>${glyph(x)}</button>`; }).join("")}</div><p class="dim" id="voice-none" hidden>No voice matches.</p>` : ""));
  drawCast();
}
const voiceLabel = m => S.ref && refRole(m) ? "Your recording" : copied(m) || (value(m, "voice") ? voiceName(value(m, "voice"))[0] : refRequired(m) ? "Choose a voice" : "Voice");
function drawCast() { // who will read the text
  const el = $("#cast"), m = S.manifests[S.model];
  drawLineMode(m);
  el.hidden = S.kind !== "speech" || !m || names(m).size < 2;
  if (el.hidden) return;
  const lines = cast(box.value, names(m));
  el.textContent = lines.length ? `${readers(m, lines)} will read this.` : `For several voices, start lines with a name, like “${voices(m).length ? voiceName(voices(m)[0])[0] : S.saved[0]}: Hello.” [pause:2s] makes a pause.`;
}
function drawLineMode(m) {
  const button = $("#line-mode");
  button.hidden = S.kind !== "speech" || !m || inCloud(m.id) || !ready(m.id) || !box.value.trim().includes("\n");
  button.disabled = !!S.speech.job;
}
const drawBox = () => { drawDock(); drawVoices(); drawSettings(); };
// Its ids are those of the Models rows too, so it is empty while that screen shows.
function drawSettings() {
  const m = S.manifests[S.model], shown = m && S.page !== "models";
  $("#settings").hidden = !shown;
  swap($("#fields"), shown ? settingsHTML(m) : "");
}
const menu = $("#menu");
const MENU = {
  model() {
    const all = list(S.kind).filter(m => m.pulled || usable(m).length || otherDevice(m)), item = m => `<button type="button" data-pick="${esc(m.id)}" aria-pressed="${m.id === S.model && !inCloud(m.id)}"><b>${esc(m.name)}</b><small>${m.pulled ? cloud.opened ? "Runs here" : "" : otherDevice(m) ? esc(deviceName(otherDevice(m))) : listedSize(precisionOf(m.id))}</small></button>`;
    const part = (name, models) => models.length ? `<h2>${name}</h2>${models.map(item).join("")}` : "";
    const there = list(S.kind).filter(m => cloud.models.has(m.id)).map(m => `<button type="button" data-pick="${esc(m.id)}" data-cloud="on" aria-pressed="${inCloud(m.id)}">${icon("cloud")}<b>${esc(m.name)}</b><small>Cloud</small></button>`).join("");
    const remote = !cloud.url ? "" : there ? `<h2>Runs in KittenML Cloud</h2>${there}` : `<h2>KittenML Cloud</h2><button type="button" data-act="cloud-open">Use KittenML Cloud</button>`;
    return part("On this computer", all.filter(m => m.pulled)) + remote + (cloud.key && !inCloud(S.model) ? '<button type="button" data-act="cloud-forget">Remove key</button>' : "") + part("Download first", all.filter(m => !m.pulled)); // above the long list
  },
  code() {
    const take = current(), m = S.manifests[take.model];
    return `<div class="cmd"><div>${["Command", "API"].map(view => `<button type="button" data-view="${view}" aria-pressed="${view === S.view}">${view}</button>`).join("")}<button type="button" data-act="copy">Copy</button></div><pre tabindex="0">${esc(command(take, m))}</pre></div>`;
  },
  memory() {
    const {models} = S.loaded, several = models.length > 1; // then each copy can be unloaded by itself
    const row = x => {
      const [id, precision] = x.id.split(":"), known = S.models.get(id)?.name;
      const name = !known ? x.id : models.filter(other => other.id.split(":")[0] === id).length > 1 ? `${known} ${precision}` : known;
      const held = `<small>${esc(deviceName(x.device))}, ${x.ram_gb ? size(x.ram_gb * 1e9) : esc(x.state)}</small>`;
      if (!several) return `<p>${esc(name)}${held}</p>`;
      // A busy copy keeps its button, so that the keyboard does not land on another one. Pressing it says why not.
      return `<p class="held"><span>${esc(name)}${held}</span><button type="button" class="chip" id="${esc(`u-${x.id} ${x.device}`)}" data-unload="${esc(x.id)}" data-device="${esc(x.device)}" aria-label="Unload ${esc(name)} on ${esc(deviceName(x.device))}"${x.state === "idle" ? "" : ' aria-disabled="true"'}>Unload</button></p>`;
    };
    return `<div class="fields">${models.length ? `<h2>Main memory in use</h2>${models.map(row).join("")}<p class="dim">A graphics card's own memory is not counted. A model you stop using unloads by itself.</p>` : "<p>No model is loaded. One loads when you use it.</p>"}${models.some(x => x.state === "idle") ? `<button type="button" class="chip" id="unload-idle" data-act="unload">Unload${models.length > 1 ? " idle models" : ""}</button>` : ""}</div>`;
  },
  save: saveMenu,
  go: () => `<input type="text" role="combobox" id="go-to" autocomplete="off" aria-expanded="true" aria-controls="places" placeholder="Go to a screen, model, voice" aria-label="Go to a screen, model, voice or saved settings"><div id="places" role="listbox" aria-label="Results">${drawPlaces("")}</div>`,
};
function settingsHTML(m) {
  const entry = S.models.get(m.id), remote = inCloud(m.id), names = Object.keys(m.params).filter(name => name !== "voice" && name !== SOUND_ONLY && !isRefText(m.params[name]) && !fixed(m.params[name]) && name !== "frames" && (!remote || cloudTakes(m, name)));
  const saved = presetsHere(), set = Object.keys(S.values[m.id] ?? {}).some(name => name !== "voice");
  return `<div class="fields">${saved.length ? `<h2>Saved settings</h2><div class="chips">${saved.map(p => `<button type="button" class="chip" data-preset="${esc(p.name)}" aria-pressed="${p.name === S.preset}">${esc(p.name)}</button>`).join("")}</div>` : ""}${[...FIRST.filter(name => names.includes(name)), ...names.filter(name => !FIRST.includes(name) && !LAST.includes(name)), ...LAST.filter(name => names.includes(name))].map(name => field(m, name)).join("")}${translates(m) && !remote ? `<label class="check"><input type="checkbox" id="f-translate" data-param="translate" ${S.values[m.id]?.translate ? "checked" : ""}> Translate to English</label>` : ""}${remote ? "" : `<label>Precision${precisions(entry)}</label>`}${remote ? "" : runOn(entry) && `<label>Run on${runOn(entry)}</label><p class="dim">The next request loads the model there. A copy loaded on other hardware stays in memory until it unloads.</p>`}${S.kind === "transcription" || formats(m).length < 2 ? "" : `<label>File type<select id="format">${formats(m).map(f => `<option value="${f}" ${f === formatOf(m) ? "selected" : ""}>${f.toUpperCase()}</option>`).join("")}</select></label>`}${S.kind === "speech" || S.kind === "transcription" ? `<label class="check" id="stream-row" ${streamShown(m) ? "" : "hidden"}><input type="checkbox" id="stream" ${S[S.kind].stream ? "checked" : ""}> ${S.kind === "speech" ? "Play while it is made" : "Show words as they come"}</label>` : ""}<div class="name"><input type="text" id="preset" maxlength="40" autocomplete="off" aria-label="Name of these settings" placeholder="Name these settings" value="${esc(S.preset ?? "")}"><button type="button" class="chip" data-act="preset-keep">Save</button></div>${set || saved.some(p => p.name === S.preset) ? `<div class="chips">${set ? `<button type="button" class="chip" data-act="defaults">Use the defaults</button>` : ""}${saved.some(p => p.name === S.preset) ? `<button type="button" class="chip" data-act="preset-delete">Delete ${esc(S.preset)}</button>` : ""}</div>` : ""}</div>`;
}
// Ctrl+K: every screen, model, voice and saved set of settings by its name.
const pageOf = kind => Object.keys(PAGES).find(page => PAGES[page][1] === kind);
const use = async (id, remote = false) => { where(id, remote); await pickModel(id); location.hash = pageOf(S.models.get(id).kind); };
let places = [];
function drawPlaces(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean), models = [...S.models.values()].filter(m => m.kind in FIRST_MODEL), speech = S.manifests[S.speech.model];
  places = [
    ...pages().map(([page, [name]]) => [name, "Screen", () => location.hash = page]),
    ...presets().map(p => [p.name, "Saved settings", async () => { if (await restore(p, true)) { S.preset = p.name; location.hash = pageOf(p.kind); drawSettings(); } }]),
    ...models.filter(m => m.pulled).map(m => [m.name, KIND[m.kind], () => use(m.id)]),
    ["Light or dark look", "Page", () => theme(true)],
    // The rest shows once something is typed.
    ...words.length ? [
      ...(speech ? voices(speech) : []).map(x => [voiceName(x)[0], "Voice of " + S.models.get(speech.id).name, () => { (S.values[speech.id] ??= {}).voice = x; location.hash = "create"; if (S.kind === "speech") drawBox(); }]),
      ...models.filter(m => !m.pulled && (usable(m).length || otherDevice(m))).map(m => [m.name, "Download", () => { S.find = m.name; S.filter = "all"; $("#models").innerHTML = ""; if (S.page === "models") drawModels(); else location.hash = "models"; }]),
    ] : [],
  ].filter(([name, about]) => words.every(word => `${name} ${about}`.toLowerCase().includes(word)));
  return places.map(([name, about], i) => `<button type="button" role="option" tabindex="-1" id="place-${i}" data-place="${i}" aria-selected="${!i}"><b>${esc(name)}</b><small>${esc(about)}</small></button>`).join("") || "<p>Nothing has that name.</p>";
}
function markPlace(step) {
  const all = $$("#places button"), at = all.findIndex(el => el.ariaSelected === "true"), next = all[(at + step + all.length) % all.length];
  for (const el of all) el.ariaSelected = String(el === next);
  next?.scrollIntoView({block: "nearest"});
  $("#go-to").setAttribute("aria-activedescendant", next?.id ?? "");
}
function goTo(i) { const place = places[i]; if (place) { closeMenu("go"); place[2](); } }
const ram = models => models.reduce((sum, m) => sum + (m.ram_gb ?? 0), 0) * 1e9;
const opener = kind => $(`[data-menu="${kind}"]`);
function openMenu(kind, again) { // `again`: a redraw, which leaves the keyboard to its caller
  S.menu = kind;
  menu.innerHTML = MENU[kind]();
  menu.className = kind;
  menu.setAttribute("aria-label", {model: "Choose a model", memory: "Memory", code: "Command and API request", save: "Save", go: "Go to"}[kind]);
  if (!menu.matches(":popover-open")) menu.showPopover();
  const from = opener(kind).getBoundingClientRect(), low = from.top > innerHeight / 2;
  menu.style.left = Math.max(12, Math.min(from.left, innerWidth - menu.offsetWidth - 12)) + "px";
  menu.style.top = low ? "auto" : from.bottom + 8 + "px";
  menu.style.bottom = low ? innerHeight - from.top + 8 + "px" : "auto";
  menu.style.maxHeight = (low ? from.top : innerHeight - from.bottom) - 20 + "px";
  for (const el of $$("[data-menu]")) el.setAttribute("aria-expanded", el.dataset.menu === kind);
  menu.scrollTop = 0;
  $('[aria-pressed="true"]', menu)?.scrollIntoView({block: "nearest"});
  // On a touch screen, a focused field would open the keyboard over the menu.
  if (!again && (kind === "go" || matchMedia("(pointer:fine)").matches)) ($("input,select", menu) ?? $('[aria-pressed="true"]', menu) ?? $("button", menu))?.focus({preventScroll: true});
}
function closeMenu(focus) {
  if (!S.menu) return;
  const from = opener(S.menu);
  S.menu = null;
  menu.hidePopover();
  from?.setAttribute("aria-expanded", "false");
  if (focus) (S.back ?? from)?.focus();
  S.back = null;
}

// Models
// Offered when the model can run anywhere but where the server puts it by itself.
const runOn = (m, say = "") => m.devices.some(d => d !== m.device) ? `<select id="d-${esc(m.id)}" data-run-on="${esc(m.id)}" aria-label="Run ${esc(m.name)} on"><option value="">${say}Automatic</option>${m.devices.map(d => `<option value="${esc(d)}" ${d === S.runOn[m.id] ? "selected" : ""}>${esc(deviceName(d))}</option>`).join("")}</select>` : "";
const loadedOn = () => (S.loaded?.models ?? []).map(x => `${x.id} ${x.device}`).join();
const placesOf = m => (S.loaded?.models ?? []).filter(x => x.id.split(":")[0] === m.id).map(x => `${x.id.split(":")[1]} on ${deviceName(x.device)}`).join(", ");
const precisions = m => usable(m).length ? `<select id="p-${esc(m.id)}" data-precision="${esc(m.id)}" aria-label="Precision of ${esc(m.name)}">${usable(m).map(p => `<option value="${esc(p.id)}" ${p.id === tagOf(m.id) ? "selected" : ""}>${esc(p.id)}${p.download_bytes ? ", " + size(p.download_bytes) : ""}</option>`).join("")}</select>` : "<span></span>";
function modelRow(m) {
  const tag = tagOf(m.id), key = keyOf(m.id), p = precisionOf(m.id), job = S.pulls[key], k = esc(key);
  const part = !active(job) && !has(m.id, tag) && p.partial_bytes; // left by a download that stopped
  const acts = active(job) ? `${pulling(key, job)}<button type="button" id="b-${k}" data-cancel="${k}">Cancel</button>`
    : S.asking === key ? `Delete ${part ? size(part) : p.download_bytes ? size(p.download_bytes) : esc(tag)}? <button type="button" id="b-${k}" class="danger" data-delete="${k}">Delete</button><button type="button" data-act="keep">Keep</button>`
    : has(m.id, tag) ? `<button type="button" class="quiet" id="b-${k}" data-ask="${k}">Delete</button>${m.kind in FIRST_MODEL ? `<button type="button" data-open="${esc(m.id)}">Use</button>` : ""}`
    : (part ? `<button type="button" class="quiet" id="x-${k}" data-ask="${k}">Delete</button>` : "") + (p.available && !p.needs_conversion ? `<button type="button" id="b-${k}" data-pull="${k}">${part ? "Resume" : "Download"}</button>`
    : `<span>${otherDevice(m) ? `Choose ${esc(deviceName(otherDevice(m)))} under Run on` : !p.available || usable(m).length || !p.needs_conversion ? "Not for this device" : `In a terminal: <code>multimodal pull ${esc(m.id)}</code>`}</span>`);
  const about = [KIND[m.kind], m.license, p.memory_gb && `about ${p.minimum_memory_gb ? p.minimum_memory_gb.toFixed(1) + " to " : ""}${p.memory_gb.toFixed(1)} GB of memory`, m.gated && "needs approval on Hugging Face"].filter(Boolean).join(", ");
  const warn = usable(m).length ? advice(m) : "", elsewhere = placeOf(m, p) === "cpu" && S.computer && S.computer.device.id !== "cpu" ? ", runs on the processor" : "";
  const loaded = placesOf(m), there = cloud.models.has(m.id), tags = !cloud.opened ? "" : (has(m.id, tag) ? ' <em class="tag">Runs here</em>' : "") + (there ? ' <em class="tag">Cloud</em>' : "");
  const remote = there && m.kind in FIRST_MODEL ? `<button type="button" data-open="${esc(m.id)}" data-cloud="on">Use in cloud</button>` : "";
  return `<li><i>${icon(m.kind)}</i><div><b>${esc(m.name)}${tags}</b><span>${esc(about + elsewhere)}</span>${part ? `<span>Downloaded in part: ${size(part)}</span>` : ""}${loaded ? `<span>Loaded: ${esc(loaded)}</span>` : ""}${warn ? `<span class="warn">${esc(warn)}</span>` : ""}</div><div class="picks">${precisions(m)}${runOn(m, "Run on: ")}</div><div class="acts">${acts}${remote}</div>${job?.state === "failed" ? problem(job.error) : ""}</li>`;
}
function rows() {
  const find = S.find.toLowerCase(), shown = [...S.models.values()].filter(m => (S.filter === "all" || m.kind === S.filter) && [m.name, m.id, m.license, KIND[m.kind]].join(" ").toLowerCase().includes(find));
  const mine = shown.filter(m => m.pulled), coming = shown.filter(m => !m.pulled && active(S.pulls[keyOf(m.id)])), rest = shown.filter(m => !mine.includes(m) && !coming.includes(m));
  const part = (name, models) => models.length ? `<h2>${name}</h2><ul class="rows">${models.map(modelRow).join("")}</ul>` : "";
  return part("Downloading", coming) + part("On this computer", mine) + part("Available", rest) || `<h2>No model matches "${esc(S.find)}".</h2>`;
}
const swap = (el, html) => { const id = document.activeElement?.id; el.innerHTML = html; if (id) document.getElementById(id)?.focus({preventScroll: true}); };
const drawRows = () => { if ($("#rows")) swap($("#rows"), rows()); };
function drawComputer() {
  const c = S.computer, gb = n => size(n * 1e9), facts = c && [["Models run on", c.device.name + (c.device.memory_gb ? `, ${gb(c.device.memory_gb)}` : "")], ["Main memory", c.ram_gb && gb(c.ram_gb)], ["Models on disk", [c.models_gb, c.disk_free_gb].map((n, i) => n === undefined ? "" : gb(n) + (i ? " free" : "")).filter(Boolean).join(", ")]];
  if (c && $("#computer")) $("#computer").innerHTML = facts.filter(([, fact]) => fact).map(([name, fact]) => `<div><dt>${name}</dt><dd>${esc(fact)}</dd></div>`).join("");
}
function drawModels() {
  if ($("#rows")) return drawRows();
  $("#models").innerHTML = `<div class="page"><div class="head"><div><p class="eyebrow">Library</p><h1>Models</h1><p class="about">Download and delete models, and choose their precision and where they run.</p></div></div><dl id="computer" class="card"></dl><div class="find"><input type="search" id="find" value="${esc(S.find)}" placeholder="Search models" aria-label="Search models">${[["all", "All"], ...Object.entries(KIND).filter(([kind]) => list(kind).length)].map(([k, name]) => `<button type="button" data-filter="${k}" aria-pressed="${k === S.filter}">${name}</button>`).join("")}</div><div id="rows">${rows()}</div><details id="requests" class="card"><summary>Recent requests</summary><ul></ul></details></div>`;
  drawComputer();
}
let lastRequests = "";
async function drawRequests() { // from this page and from every app that uses the server
  const box = $("#requests");
  if (!box?.open || S.page !== "models" || document.hidden) return;
  const text = await api("/v1/requests").then(r => r.text()).catch(() => lastRequests), reply = text === lastRequests ? null : JSON.parse(lastRequests = text), took = ms => ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
  if (reply) $("ul", box).innerHTML = reply.data.map(r => `<li><time>${new Date(r.time).toLocaleTimeString()}</time><div><code>${esc(r.method)} ${esc(r.path)}</code><small>${esc(r.model ?? "")}${r.loaded ? ", loaded the model first" : ""}</small>${r.error ? `<small class="warn">${esc(r.error)}</small>` : ""}</div><span>${took(r.ms)}</span><b ${r.error || r.status >= 400 ? 'class="warn"' : ""}>${r.status}</b></li>`).join("") || "<li>None yet. What apps and this page ask for is listed here until the server stops. Texts, sounds and pictures are not kept.</li>";
}

// The frame around it
const PAGES = {create: ["Speech", "speech"], transcribe: ["Transcribe", "transcription"], images: ["Images", "image"], video: ["Video", "video"], models: ["Models", "models"]};
// An install can have no model of a kind (the Kitten package has no pictures): its screen is left out unless it has results.
const offered = kind => kind === "models" || !S.models.size || list(kind).length > 0 || S.takes.some(t => t.kind === kind);
const pages = () => Object.entries(PAGES).filter(([, [, kind]]) => offered(kind));
const ASK = {speech: "What should it say?", image: "Describe the picture", video: "Describe the scene and how it moves"};
const narrow = matchMedia("(max-width:860px)");
function side(toggled) { // collapsed to icons on a wide window, opened as a drawer on a narrow one
  document.body.classList.toggle("side", toggled);
  $("#side").setAttribute("aria-expanded", narrow.matches === toggled);
}
const TALK = {create: "Text to speech", transcribe: "Speech to text"};
const talking = () => Object.entries(TALK).filter(([page]) => offered(PAGES[page][1]));
const here = page => page === S.page ? ' aria-current="page"' : "";
function drawTabs() {
  const n = Object.values(S.pulls).filter(active).length, shown = pages().map(([page]) => page), talk = talking();
  const item = (page, symbol, name, about, more = "", id = `to-${page}`, at = here(page)) => `<a class="item" href="#${page}" id="${id}" title="${name}"${at}><i>${icon(symbol)}</i><span><b>${name}</b><small>${about}</small></span>${more}</a>`;
  swap($("#tabs"), `<p class="sec">Create</p>` + (talk.length ? item(talk[0][0], "speech", "Playground", "Speech and transcription", "", "to-playground", S.page in TALK ? ' aria-current="true"' : "")
      + `<div class="sub">${talk.map(([page, name]) => `<a href="#${page}" id="to-${page}"${here(page)}>${name}</a>`).join("")}</div>` : "")
    + (shown.includes("images") ? item("images", "image", "Images", "Pictures from words") : "") + (shown.includes("video") ? item("video", "video", "Video", "Short clips") : "")
    + `<p class="sec">Models</p>` + item("models", "models", "Models", "Download and delete", n ? `<em aria-label="${n} downloading">${n}</em>` : ""));
}
function drawMemory() {
  const {models} = S.loaded, used = ram(models);
  $("#memory b").textContent = used ? size(used) : models.some(m => m.state === "loading") ? "Loading" : models.length ? "In use" : "0 MB";
  if (S.menu !== "memory") return;
  // The keyboard stays on its button. When that one is gone it goes to the menu itself, so that Enter unloads nothing.
  const on = menu.contains(document.activeElement) && (document.activeElement.id || "menu");
  openMenu("memory", true);
  if (on) (document.getElementById(on) ?? menu).focus({preventScroll: true});
}
function theme(flip) {
  const dark = matchMedia("(prefers-color-scheme:dark)").matches, own = store.get("theme"), now = own || (dark ? "dark" : "light"), next = flip ? now === "dark" ? "light" : "dark" : now;
  if (flip) store.set("theme", next === (dark ? "dark" : "light") ? "" : next); // the computer's own setting needs no memory
  document.documentElement.dataset.theme = next;
  $("#theme").setAttribute("aria-label", next === "dark" ? "Switch to light" : "Switch to dark");
  $("#theme").title = $("#theme").getAttribute("aria-label");
  $("meta[name=theme-color]").content = getComputedStyle($("nav")).backgroundColor;
}
function drawPulls() { drawTabs(); drawRows(); drawDock(); }
const TITLE = {speech: ["Create with speech", "Generate speech or transcribe audio one job at a time.", "Script"],
  transcription: ["Create with speech", "Generate speech or transcribe audio one job at a time.", "Audio"],
  image: ["Create images", "Describe a picture, or add one to change it.", "Input"], video: ["Create video", "Describe a short clip, or start it from a picture.", "Input"]};
function layout(kind) {
  const [title, about, input] = TITLE[kind], picture = kind in PICTURES, studio = $(".studio");
  $(".head h1").textContent = title;
  $(".head .about").textContent = about;
  $("#left h2").textContent = input;
  swap($("#switch"), S.page in TALK && talking().length > 1 ? talking().map(([page, name]) => `<a href="#${page}" id="at-${page}"${here(page)}>${name}</a>`).join("") : "");
  if (studio.dataset.kind !== kind) $("#settings").open = !picture && !narrow.matches;
  studio.dataset.kind = kind;
  studio.classList.toggle("io", picture);
  studio.classList.toggle("play", !picture);
  if (kind === "speech") sheet.append($("#voices")); else { sheet.togglePopover(false); $("#bar").before($("#voices")); }
  // Beside the work for sound; with the rest of what you give for a picture, above its button.
  if (picture) $("#bar").before($("#settings")); else studio.append($("#settings"));
  $("#stage").dataset.empty = kind === "video" ? "Your clip appears here" : "Your picture appears here";
  if (picture) $("#output").append($("#player"));
  else (kind === "speech" ? $("#bar") : $("#paper")).before($("#player"));
}
function show(kind) { // every kind shares one layout
  if (S.kind !== kind) hush();
  S.kind = kind;
  for (const el of $$("[data-for]")) el.hidden = !el.dataset.for.split(" ").includes(kind);
  if (S.typing !== kind) { if (S.typing) S[S.typing].text = box.value; S.typing = kind; box.value = S[kind].text ?? ""; }
  box.placeholder = ASK[kind] ?? "";
  box.setAttribute("aria-label", box.placeholder);
  openLibrary();
  if (kind in PICTURES) drawTiles();
  $("#create").setAttribute("aria-label", PAGES[S.page][0]);
  layout(kind);
  grow();
  drawBox();
  select(current(), kind);
  tick();
}
function route() {
  asking = false;
  const page = location.hash.slice(1);
  S.page = page in PAGES && offered(PAGES[page][1]) ? page : pages()[0][0];
  S.asking = null;
  closeMenu();
  if (lineEditor.open) lineEditor.close();
  if (cloudDialog.open) cloudDialog.close();
  if (S.page !== "create") { quiet(); stopMic(); }
  if (S.page !== "video") $("#stage video")?.pause();
  document.title = `${PAGES[S.page][0]} | Multimodal.cpp`;
  $("#create").hidden = S.page === "models";
  $("#models").hidden = S.page !== "models";
  $("#where").textContent = S.page in TALK ? "Playground" : PAGES[S.page][0];
  if (narrow.matches) side(false);
  if (S.page === "models") { sheet.togglePopover(false); document.body.append($("#player")); drawSettings(); drawModels(); drawPlayer(); } else show(PAGES[S.page][1]);
  drawTabs();
}
const hush = () => { audio.pause(); endLive(); quiet(); };
const note = text => { const el = $("#note"); el.textContent = text; clearTimeout(note.timer); note.timer = setTimeout(() => el.textContent = "", 3000); };
const only = (query, button) => { for (const el of $$(query)) el.setAttribute("aria-pressed", el === button); };
async function restore(take, edit) { // the model and settings a result was made with
  const {voice} = take.values;
  if (!S.models.has(take.model)) return note("That model is not in this version.");
  if (take.cloud && !cloud.opened && !(edit && take.singleCloud)) return note("Open KittenML Cloud from the model list first.");
  if (micOpen()) return note("Stop the recording first.");
  if (!edit && take.ref && !sameSound(take)) return note(lostSound(take));
  if (S.ref && S.saved.includes(voice)) return note("Save the new recording first, or remove it.");
  S.picked[take.model] = take.key.slice(take.model.length + 1);
  S.values[take.model] = {...take.values};
  if (take.kind === "speech" && !take.cast) S.format = take.format; // a play is always WAV
  where(take.model, !!take.cloud && !take.singleCloud);
  const moved = !take.cloud && await useDevice(take.model, take.device);
  await choose(take.model);
  if (S.manifests[take.model]) tidy(S.manifests[take.model]);
  const lost = S.manifests[take.model] && [voice, ...(take.cast ?? []).map(line => line.voice)].find(name => gone(S.manifests[take.model], name));
  if (lost) { if (lost === voice) delete S.values[take.model].voice; note(`The voice ${lost} was deleted.${moved ? " " + moved : ""}`); }
  drawBox();
  return edit || !lost;
}
const fileName = (name, type) => `${name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "result"}.${type}`;
function download(blob, name, type) {
  const a = document.createElement("a"), url = a.href = URL.createObjectURL(blob);
  a.download = fileName(name, type);
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
async function useTool(take, tool) {
  if (take.kind in PICTURES && usePicture(take, tool)) return;
  if (tool === "play") { if (S.on !== take.id) select(take); toggle(take); }
  else if (tool === "select") select(take);
  else if (tool === "star") favour(take);
  else if (take.kind === "transcription" && tool === "again") again(take);
  else if (take.kind === "transcription" && tool === "edit") { S.editing = S.editing ? null : take.id; drawPaper(); drawPlayer(); if (S.editing) $("#paper [data-line]").focus({preventScroll: true}); }
  else if (tool === "copy") navigator.clipboard.writeText(take.lines.map(transcriptLine).join("\n")).then(() => note("Copied."), () => note("The browser did not allow copying."));
  else if (take.kind === "transcription" && tool === "save") { if (S.menu === "save") closeMenu("save"); else openMenu("save"); }
  else if (tool === "again" && !S.job && await restore(take) && S.model === take.model && inCloud(take.model) === (!!take.cloud && !take.singleCloud)) { // unless moved meanwhile
    if (take.singleCloud) {
      if (!cloudReady() || !cloud.models.has(take.model)) return note("Open KittenML Cloud from the model list first.");
      speak(take.text, S.speech.once ??= Symbol());
    }
    else if (!ready(S.model, !!take.cloud)) { box.value = take.text; grow(); $("#go")?.focus(); }
    else if (take.lineEdit) speakEditable(take.text, {lines: take.cast, tail: take.lineEdit.tail});
    else speak(take.text);
  }
  else if (tool === "edit") { if (await restore(take, true)) { location.hash = "create"; box.value = take.text; grow(); box.focus(); } }
  else if (tool === "save") {
    if (emptyLines(take)) return;
    const sound = await soundOf(take).catch(() => null);
    if (!sound) return note("This sound is no longer in the browser.");
    download(sound, take.text.slice(0, 40), take.format);
  }
  else if (tool === "code") { if (S.menu === "code") return closeMenu("code"); try { await manifest(take.model); openMenu("code"); } catch (error) { note(error.message); } }
  else if (tool === "bin" || tool === "keep") { S.asking = tool === "bin" ? take.id : null; drawPlayer(); $(tool === "bin" ? "#tool-keep" : "#tool-bin").focus(); }
  else if (tool === "delete") discard([take]);
}
function discard(gone) {
  for (const take of gone) {
    if (now.take === take) setSound(null, null);
    if (live.take === take) endLive();
    if (S.speech.job?.take === take) S.speech.job.stop.abort();
    unsaved.delete(take.id);
    row(take)?.remove();
  }
  const open = gone.includes(current());
  S.takes = S.takes.filter(t => !gone.includes(t));
  if (open) select(S.takes.findLast(t => t.kind === S.kind), S.kind);
  drawEmpty();
  if (S.kind === "transcription") drawVoices(); // the count of transcripts
  erase(gone).catch(() => {});
}

document.addEventListener("click", async event => {
  const spot = event.target.closest("[data-at]"), button = event.target.closest("button");
  if (spot && getSelection().isCollapsed) return play(current(), Number(spot.dataset.at)); // a word or a line of a transcript
  if (!button) return;
  const d = button.dataset, el = button.closest("[id^='t-']"), take = el ? S.takes.find(t => "t-" + t.id === el.id) : d.tool && current();
  if (d.library) useLibrary(d.library);
  else if (el && take && chooseTake(take)) return;
  else if (take) useTool(take, d.tool);
  else if (d.lineAction) {
    const open = current();
    if (open?.lineEdit && button.getAttribute("aria-disabled") !== "true") useEditableLine(open, Number(d.lineId), d.lineAction);
  }
  else if (d.queueAction) useSpeechQueue(Number(d.queueId), d.queueAction);
  else if (d.save) { closeMenu("save"); save(current(), d.save); }
  else if (d.view) { S.view = d.view; openMenu("code"); }
  else if (d.menu) { if (S.menu === d.menu) closeMenu(d.menu); else if (d.menu !== "memory" || S.loaded) openMenu(d.menu); }
  else if (d.voice) { (S.values[S.model] ??= {}).voice = d.voice; only("[data-voice]", button); sheet.togglePopover(false); drawDock(); $("#c-voice")?.focus(); }
  else if (d.pick) { where(d.pick, !!d.cloud); await pickModel(d.pick); closeMenu(); drawBox(); drawEmpty(); $("#c-model").focus(); }
  else if (d.suggest) { if (modelSuggestion(S.kind)?.id === d.suggest) await pickModel(d.suggest); drawBox(); $("#c-model")?.focus(); }
  else if (d.act === "suggest-dismiss") { S[S.kind].suggestionDismissed = true; drawDock(); $("#c-model")?.focus(); }
  else if (d.open) use(d.open, !!d.cloud);
  else if (d.filter) { S.filter = d.filter; only("[data-filter]", button); drawRows(); }
  else if (d.pull) pull(d.pull);
  else if (d.cancel) { S.after = null; pull(d.cancel, true); }
  else if (d.ask) { S.asking = d.ask; drawRows(); document.getElementById("b-" + d.ask).focus(); }
  else if (d.delete) { button.disabled = true; remove(d.delete); }
  else if (d.act === "keep") { const key = S.asking; S.asking = null; drawRows(); (document.getElementById("x-" + key) ?? document.getElementById("b-" + key))?.focus(); }
  else if (d.act === "cloud-run") offerCloud();
  else if (button.id === "go" && suggestCloud()) return;
  else if (d.act === "cloud-open") {
    await openCloud();
    if (!cloud.key || cloud.problem) { asking = true; closeMenu(); drawCloud(); $("#cloud-key")?.focus(); }
    else $("#menu [data-cloud]")?.focus(); // the menu was drawn again, with Cloud's models
  }
  else if (d.act === "cloud-deploy") deploy(); // safe to ask twice
  else if (d.act === "cloud-forget") { closeMenu(); asking = false; forgetKey(); stopCloud(); for (const kind in FIRST_MODEL) S[kind].cloud = false; cloud.changed(); }
  else if (d.act === "cloud-later") { asking = false; drawCloud(); $("#c-model")?.focus(); }
  else if (d.act === "cloud-here") { asking = false; stopCloud(S.kind); S[S.kind].cloud = false; cloud.changed(); }
  else if (d.act === "speak") speak();
  else if (d.act === "speak-lines") speakEditable();
  else if (d.act === "create") create();
  else if (d.act === "cancel-all") { cancelAll(); if (matchMedia("(pointer:fine)").matches) box.focus(); }
  else if (d.shape) pickSize(S.manifests[S.model], d);
  else if (d.unref) { const [role, i] = d.unref.split(" "); unref(S.kind, role, Number(i)); drawBox(); $("#refs input")?.focus(); }
  else if (d.act === "record") record();
  else if (d.act === "stop") S.job?.stop.abort();
  else if (d.act === "pull-go") { S.problem = null; S.after = keyOf(S.model); if (S.kind === "speech") openLive(S.manifests[S.model].outputs.sample_rate); pull(S.after); }
  else if (d.copy) pickVoice(d.copy, S.manifests[S.model]);
  else if (d.voices) useVoices(d.voices, S.manifests[S.model]);
  else if (d.unload) unload(d.unload, d.device).catch(error => note(error.message));
  else if (d.act === "unload") Promise.all(S.loaded.models.filter(m => m.state === "idle").map(m => unload(m.id))).catch(error => note(error.message));
  else if (d.act === "theme") theme(true);
  else if (d.act === "side") side(!document.body.classList.contains("side"));
  else if (d.place) goTo(d.place);
  else if (d.preset) usePreset(d.preset);
  else if (d.act === "preset-keep" || d.act === "preset-delete") keepPreset(d.act === "preset-delete");
  else if (d.act === "defaults") { const {voice} = S.values[S.model]; S.values[S.model] = voice ? {voice} : {}; S.preset = ""; drawBox(); $("#preset")?.focus({preventScroll: true}); }
  else if (d.act === "earlier") { S.shown += 50; drawTakes(); }
  else if (d.act === "copy") navigator.clipboard.writeText($("pre", menu).textContent).then(() => note("Copied."), () => note("Select the text to copy it."));
});
document.addEventListener("input", ({target: el}) => {
  const name = el.dataset.param;
  if (el === box) grow();
  else if (el.dataset.line) correct(el);
  else if (el.id === "volume") setVolume(Number(el.value) / 100);
  else if (el.id === "look") search(el.value);
  else if (el.id === "find") { S.find = el.value; drawRows(); }
  else if (el.id === "go-to") { $("#places").innerHTML = drawPlaces(el.value); markPlace(0); }
  else if (el.id === "voice-find") { const find = el.value.toLowerCase(); for (const b of $$("[data-voice]")) b.hidden = !(b.dataset.voice + b.textContent).toLowerCase().includes(find); $("#voice-none").hidden = $$("[data-voice]").some(b => !b.hidden); }
  else if (el.id === "ref-text") S.refText = el.value;
  else if (el.id === "voice-name") S.ref.title = el.value;
  else if (name) {
    (S.values[S.model] ??= {})[name] = el.type === "checkbox" ? el.checked : el.type === "range" ? Number(el.value) : el.value;
    const shown = $("output", el.parentNode);
    if (shown) shown.textContent = el.value;
  }
});
// A number that the model does not take would be refused when it is used, so it moves to the nearest one that it takes.
function fit(el) {
  const typed = Number(el.value), step = Number(el.step) || 0, from = Number(el.min); // a step of "any" is none
  const near = step ? from + Math.round((typed - from) / step) * step : typed;
  const fits = Math.min(Number(el.max || Infinity), Math.max(Number(el.min || -Infinity), near));
  if (fits !== typed) el.value = (S.values[S.model] ??= {})[el.dataset.param] = String(fits);
}
document.addEventListener("change", ({target: el}) => {
  if (el.type === "number" && el.dataset.param && el.value !== "") fit(el);
  if (el.id === "ref" && el.files[0]) useRecording(el.files[0]);
  else if (el.id === "file" && el.files[0]) { const files = [...el.files]; el.value = ""; useFiles(files); }
  else if (el.id === "format") S.format = el.value;
  else if (el.id === "image-preview" || el.id === "video-preview") setPreview(el.checked);
  else if (el.id === "speed") { audio.defaultPlaybackRate = audio.playbackRate = Number(el.value); store.set("speed", el.value); handOver(); } // the default one stays for the next take
  else if (el.id === "stream") { S[S.kind].stream = el.checked; store.set(S.kind + "-stream", el.checked ? "" : "off"); }
  else if (el.dataset.ref && el.files.length) takeFiles([...el.files], el.dataset.ref);
  else if (["size", "frames", "count"].includes(el.id)) pickSize(S.manifests[S.model], {[el.id]: el.value});
  else if (S.kind in PICTURES && ["fps", "height", "width"].includes(el.dataset.param)) drawVoices(); // Shape, Size and Length follow; redrawing Create would eat the click that ends the typing
  else if (el.dataset.precision) { S.picked[el.dataset.precision] = el.value; drawPulls(); }
  else if (el.dataset.runOn) changeDevice(el.dataset.runOn, el.value, !!el.closest("#fields"));
  const choice = $("#stream-row"); // the file type and the precision decide whether it shows
  if (choice) choice.hidden = !streamShown(S.manifests[S.model]);
});
async function changeDevice(id, device, beside) { // `beside`: chosen in the settings panel
  await useDevice(id, device);
  drawPulls();
  if (beside) { drawSettings(); $("#fields [data-run-on]")?.focus(); }
  note(`${S.models.get(id).name} loads ${device ? "on " + deviceName(device) : "on the server's own choice of hardware"} with the next request.`);
}
$("form", lineEditor).addEventListener("submit", event => {
  event.preventDefault();
  const draft = lineDraft, text = lineText.value.replace(/\s*\n\s*/g, " ").trim();
  if (!text) {
    lineText.setCustomValidity("Enter the words for this line.");
    return lineText.reportValidity();
  }
  lineEditor.close();
  if (draft && current() === draft.take) useEditableLine(draft.take, draft.id, "redo", text);
});
lineText.addEventListener("input", () => lineText.setCustomValidity(""));
$("#speech-line-cancel").addEventListener("click", () => lineEditor.close());
lineEditor.addEventListener("close", () => {
  if (lineEditor.open) return;
  const control = document.activeElement;
  if (lineDraft && current() === lineDraft.take && control?.id === lineButton(lineDraft, "edit")) revealLineFocus(control);
  lineDraft = null;
  lineText.value = "";
});
document.addEventListener("submit", event => {
  event.preventDefault();
  if (event.target.id === "cloud-form") useKey($("#cloud-key").value);
});
document.addEventListener("toggle", ({target}) => { if (target.id === "requests") drawRequests(); }, true);
document.addEventListener("pointerdown", event => {
  if (S.menu && !menu.contains(event.target) && !event.target.closest("[data-menu]")) closeMenu();
});
narrow.addEventListener("change", () => side(false));
document.addEventListener("pointerup", event => {
  const el = event.target.closest(".wave"), take = el && current();
  if (!take?.done) return;
  const {left, width} = el.getBoundingClientRect();
  play(take, Math.max(0, Math.min(.999, (event.clientX - left) / width)) * take.seconds);
});
document.addEventListener("keydown", event => {
  if (cloudDialog.open) return;
  if (event.key === "Enter" && event.target.id === "preset") return keepPreset(false);
  if (event.key.toLowerCase() === "k" && (event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey) { event.preventDefault(); if (S.menu === "go") return closeMenu("go"); S.back = document.activeElement; return openMenu("go"); }
  if (event.target.id === "go-to" && event.key === "Enter" && !event.isComposing) { event.preventDefault(); return goTo($$("#places button").findIndex(el => el.ariaSelected === "true")); }
  if (event.target.id === "go-to" && ["ArrowDown", "ArrowUp"].includes(event.key)) { event.preventDefault(); return markPlace(event.key === "ArrowDown" ? 1 : -1); }
  const slider = event.target.closest?.(".wave"), by = {ArrowLeft: -2, ArrowRight: 2}[event.key];
  if (event.key === "Escape" && S.menu) closeMenu(S.menu);
  else if (event.key === "Escape" && narrow.matches && document.body.classList.contains("side")) { side(false); $("#side").focus(); }
  else if (event.target.id === "voice-name" && event.key === "Enter") { event.preventDefault(); $("#voice-save").click(); }
  else if (event.target.id === "voice-new-name" && event.key === "Enter" && !event.isComposing) { event.preventDefault(); $("#voice-rename").click(); }
  else if (event.target.id === "voice-new-name" && event.key === "Escape") { event.preventDefault(); $("[data-voices=keep]").click(); } // the sheet stays open
  else if (slider && by) { const take = current(); event.preventDefault(); if (take?.done) play(take, Math.max(0, Math.min(take.seconds - .05, position(take) + by))); }
  // Enter sends and Shift+Enter starts a line. A phone keyboard has no Shift+Enter, so there Enter starts a line.
  // Enter only sends: a download can be tens of GB, so it takes the button itself.
  else if (event.target === box && event.key === "Enter" && !event.shiftKey && !event.isComposing && matchMedia("(pointer:fine)").matches) { event.preventDefault(); const go = $("#queue-speech") ?? $("#go"); if (["speak", "create"].includes(go?.dataset.act)) go.click(); }
});
// A recording can be dropped anywhere. Any other drop is ignored, so that the browser does not leave the page to open it.
for (const type of ["dragover", "dragleave", "drop"]) document.addEventListener(type, event => {
  const m = S.manifests[S.model], file = event.dataTransfer.types.includes("Files"), sound = event.dataTransfer.files[0];
  if (file) event.preventDefault();
  if (cloudDialog.open) return;
  $("#left").classList.toggle("over", type === "dragover" && file);
  if (type !== "drop" || !sound || !m || S.page === "models") return;
  if (S.kind in PICTURES) takeFiles([...event.dataTransfer.files]); else if (S.kind === "transcription") useFiles([...event.dataTransfer.files]); else if (refRole(m)) useRecording(sound);
});
document.addEventListener("paste", ({clipboardData: {files}}) => { if (!cloudDialog.open && S.kind in PICTURES && S.page !== "models" && files.length) takeFiles([...files]); });
// The keyboard of a phone changes the size too, and must not close the menu someone types in.
addEventListener("resize", () => { if (S.menu && (matchMedia("(pointer:fine)").matches || !menu.contains(document.activeElement))) closeMenu(); grow(); });
const sheet = $("#voice-sheet");
sheet.addEventListener("toggle", ({newState}) => {
  if (newState === "open") $('#voices [aria-pressed="true"]')?.scrollIntoView({block: "nearest"});
  else { stopMic(); quiet(); } // a microphone does not go on where nobody sees it
});
addEventListener("hashchange", route);
// Speech or a transcript being made lives in this page only, so the browser asks before a reload or a closed tab loses it.
addEventListener("beforeunload", event => { if (S.speech.job || speechQueue.length || S.transcription.job) event.preventDefault(); });
// A browser allows six connections to one server. A tab nobody looks at gives its event stream back.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return follow();
  events?.close();
  events = null;
  store.set("settings", JSON.stringify([S.values, S.format, S.picked, S.runOn, S.before]));
});

theme();
side(false);
matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => theme());
const restored = records("readonly", takes => takes.getAll()).catch(() => []).then(kept => {
  S.takes = kept;
  for (const kind in FIRST_MODEL) S[kind].on = kept.findLast(t => t.kind === kind)?.id;
  if (!kept.some(t => t.kind === "speech")) S.speech.text = "The kettle is on. Come sit down, and tell me about your trip.";
});
await Promise.all([refresh(), restored]);
drawTakes();
route();
setInterval(drawRequests, 2000);
if (S.page === "models") show(S.kind);
follow();
export {$, $$, S, TONES, WORDLESS, amend, api, base64, choose, clock, curlJson, current, decode, discard, download, drawBox, drawDock, drawEmpty, drawPlayer, drawTake, drawTakes, drawVoices, drop, esc, eventsOf, fields, fileName, giveBack, glyph, grow, has, hush, icon, isCold, isRefText, keep, keyOf, letters, list, loadPictures, manifest, measure, meterOf, note, params, path, play, problem, quote, said, ready, records, refRequired, refRole, renameVoice, select, soundOf, squeeze, tagOf, tick, tool, useDevice, value, wavHeader, who};
