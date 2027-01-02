// The page of `multimodal serve`. Settings are drawn from the model catalog, so a new model needs no code here.
import {setupLanguage, t} from "./i18n.js";
import {again, cancelOpening, copyText, correct, drawDrop, drawPaper, drawRecorder, followText, history, micOpen, precisionChosen, record, recordingNow, save, saveMenu, transcriptCommand, unhold, useFiles} from "./transcribe.js";
import {PICTURES, addBox, addRefs, boxList, cancelAll, cancelCloud, create, cutsOut, drawRefs, drawShapes, drawStage, drawTiles, endDrag, fromVideo, heightLimit, layBoxes, leaveBox, lengthOf, ltr, moveDrag, needs, pickModel, pickSize, pictureCommand, pictureFacts, pictureTools, picturesAsked, picturesBusy, removeBox, resetPreview, sameDraftAfterDownload, sentBoxes, setBox, setPreview, source, startDrag, unref, usePicture, useSettings} from "./pictures.js";
import {choose as chooseTake, drawList, favour, listed, openLibrary, search, showTools, star, useLibrary} from "./library.js";
import {assembleLines, builtIn, cast, clipPCM, editableLines, editLine, joined, lineWav, placeEmotion, plain, strangers, wavHeader} from "./cast.js";
import {designChip, drawDesign, keepable, keepVoice} from "./design.js";
import {hearsLive, redoes, speechOptions, switchOn, switchShown, watching} from "./stream.js";
import {compose, copyCodes, drawSong, musicCommand, useCodes} from "./music.js";
import {leavesOutSilence} from "./transcribe.js";
import {cloud, cloudFetch, cloudReady, cloudRequest, cloudSet, cloudTakes, deploy, forgetKey, openCloud, saveKey} from "./cloud.js";
import {captureVoiceTokens, checkVoiceTokens, copied, drawCopy, dropCopy, findVoices, gone, linkQueuedReference, lostSound, pickVoice, quiet, sameSound, stopMic, trackReference, useRecording, useVoices} from "./voices.js";
import {drawUndoOpen, isTextFile, openText} from "./textfile.js";
import "./dictate.js";
const $ = (query, root = document) => root.querySelector(query), $$ = query => [...document.querySelectorAll(query)];
const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const KIND = {speech: t("Speech"), transcription: t("Transcription"), image: t("Image"), video: t("Video"), music: t("Music"), upscale: t("Upscaling")};
const ICON = {
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5M12 8v.2",
  cloud: "M7 19a5 5 0 0 1-.9-9.9A6.5 6.5 0 0 1 18.7 11A4 4 0 0 1 18 19Z",
  speech: "M4 12h2m3-5v10m3-13v16m3-12v8m3-4h2", transcription: "M5 7h14M5 12h14M5 17h9", image: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4", video: "M4 6h11v12H4zM15 10l5-3v10l-5-3z", upscale: "M4 14h6v6H4zM4 10V4h16v16h-6M14 10l4-4m0 0h-4m4 0v4", cutout: "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M9 10a3 3 0 1 0 6 0a3 3 0 1 0-6 0M7 18c1-3 3-3.5 5-3.5s4 .5 5 3.5",
  music: "M9 18V6l11-2v12M9 18a3 2.5 0 1 1-6 0a3 2.5 0 1 1 6 0M20 16a3 2.5 0 1 1-6 0a3 2.5 0 1 1 6 0",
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
  media: "image", // the screen that upscaling was opened from
  sanoPullDevices: {},
  before: {}, // by model, the size from before a picture set another
};
// Every kind has a chosen model, a running job, an open result and a problem. S.model is the one on screen.
const FIRST_MODEL = {speech: "kokoro", transcription: "kitten-asr-tiny", image: "flux-3-image-klein", video: "wan2.2-ti2v-5b", music: "ace-step-1.5", upscale: "real-esrgan-x4plus"};
for (const kind in FIRST_MODEL) S[kind] = {model: store.get(kind + "-model"), stream: store.get(kind + "-stream") !== "off", cloud: false, job: null, on: null, problem: null, refs: {}};
for (const name of ["model", "job", "problem"]) Object.defineProperty(S, name, {get: () => S[S.kind][name], set: value => { S[S.kind][name] = value; }});
// Upscaling is done on Images and on Video: the screen's results, with the open one, stay while its form changes.
Object.defineProperty(S, "screen", {get: () => S.kind === "upscale" ? S.media : S.kind});
Object.defineProperty(S, "on", {get: () => S[S.screen].on, set: value => { S[S.screen].on = value; }});
// The screen that lists a result. One upscaled by an earlier version goes by what it is.
const screenOf = take => take.kind !== "upscale" ? take.kind : take.screen ?? (take.film ? "video" : "image");
const KEEP = 500; // results kept in this browser, and every favourite

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options.body instanceof FormData ? {...options, method: "POST"} : options.body ? {...options, method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(options.body)} : options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw {message: t("The server is not answering."), hint: t("Start it again with multimodal serve.")};
  }
  if (response.ok) { local.set(response, options.body instanceof FormData ? options.body.get("model") : options.body?.model); return response; }
  const {error} = await response.json().catch(() => ({}));
  if (error?.code === "model_not_pulled") throw await deletedSince(error, options.body instanceof FormData ? options.body.get("model") : options.body?.model);
  throw error ? plainly(error) : {message: t("The server answered HTTP {0}.", response.status), hint: ""};
}
// No event says that a model was deleted, in a terminal or another browser. When a request for it is refused, the page
// looks again, so that it offers the download, and says that in its own words.
async function deletedSince(error, key) {
  await refresh();
  drawPulls();
  const [id, tag] = String(key).split(/[:+]/);
  return S.models.has(id) && !has(id, tag) ? {...error, message: t("Download that model again first."), hint: ""} : error;
}

const local = new WeakMap(); // the answers of this server, not those of KittenML Cloud, and their models
// An engine that the server starts again, in the words of the page. Any other error keeps its own.
const plainly = error => error.code === "runner_out_of_memory" ? {...error, message: t("The engine ran out of memory. The next request starts it again.")}
  : error.code === "runner_unavailable" ? {...error, message: t("The engine stopped while it worked. The next request starts it again."), hint: ""} : error;
// A part of an answer, which breaks off when the engine ends while it works. The server's list of requests says why.
const partOf = (response, part) => part.catch(async error => {
  if (!(error instanceof TypeError) || !local.has(response)) throw error;
  await api("/health"); // or the server itself has ended
  const {data} = await api("/v1/requests").then(reply => reply.json()).catch(() => ({data: []}));
  const last = data.find(request => request.model === local.get(response) && request.status === 200 && request.error);
  throw plainly({code: last ? last.code : "runner_unavailable", message: last?.error, hint: last?.hint ?? ""});
});

// The events of a streamed answer
async function* eventsOf(response) {
  let line = "";
  for (const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();;) {
    const {value, done} = await partOf(response, reader.read());
    if (done) return;
    const [first, ...more] = value.split("\n");
    line += first;
    for (const next of more) {
      if (line.startsWith("data:")) {
        const event = JSON.parse(line.slice(5));
        yield event.error && local.has(response) ? {...event, error: plainly(event.error)} : event;
      }
      line = next;
    }
  }
}

// The model of a screen runs in KittenML Cloud. Each visit starts on this computer: the user opens Cloud again.
export const inCloud = id => { const at = S[S.models.get(id)?.kind]; return cloud.opened && !!at?.cloud && at.model === id; };
export const where = (id, remote) => {
  asking = false;
  S[S.models.get(id).kind].cloud = remote;
};

// Sano voice inventory is scoped to the device used for the request.
const sanoFamily = device => (device ?? "").split(":")[0];
const sanoSupports = (row, device) => !device || !!row.devices?.includes(sanoFamily(device));
const sanoVoiceId = voice => !voice || voice === "default" ? "amy" : voice;
const sanoVoice = (voices, id) => voices.find(voice => voice.id === sanoVoiceId(id));
const sanoVoiceReady = (voices, id, device = "") => {
  const voice = sanoVoice(voices, id);
  return !!voice && voice.status === "available" && voice.pulled === true && sanoSupports(voice, device);
};
const sanoVoiceKey = (model, voice) => {
  const id = sanoVoiceId(voice);
  return id === "amy" ? model : `${model} --voice ${id}`;
};
function sanoVoicePull(model, device, voice, voices) {
  const id = sanoVoiceId(voice), row = sanoVoice(voices, id);
  if (!row || row.status !== "available" || !sanoSupports(row, device)) return null;
  return {model, ...device && {device}, ...id !== "amy" && {voice: id}};
}
// Plan before sending any speech: every voice must already be ready on this device.
function sanoSpeechPlan(voices, chosen, lines, device) {
  const wanted = [...new Set((lines.length ? lines.map(line => line.voice || chosen) : [chosen]).map(sanoVoiceId))];
  const rows = wanted.map(id => ({id, row: sanoVoice(voices, id)}));
  for (const {id, row} of rows) {
    if (!row || row.status !== "available" || !sanoSupports(row, device)) return {error: "unavailable", voice: id};
    if (!row.pulled) return {error: "missing", voice: id};
    if (!Number.isInteger(row.sample_rate) || row.sample_rate <= 0) return {error: "rate", voice: id};
  }
  const rates = new Set(rows.map(({row}) => row.sample_rate));
  return {rate: rows[0].row.sample_rate, mixed: rates.size > 1};
}
function sanoSpeechProblem(plan) {
  if (plan.error === "missing") return {message: t("Download voice {0} before using it.", plan.voice), hint: t("Choose it in the voice list and press Download.")};
  if (plan.error === "rate") return {message: t("The sample rate for voice {0} is unknown.", plan.voice), hint: ""};
  return {message: t("Voice {0} is not available on this device.", plan.voice), hint: ""};
}
async function checkSanoSpeech(chosen, lines, device, expectedRate, signal) {
  const query = new URLSearchParams({model: "sano", ...device && {device}});
  const {voices} = await (await api("/v1/audio/voices?" + query, {signal})).json();
  const plan = sanoSpeechPlan(Array.isArray(voices) ? voices : [], chosen, lines, device);
  if (plan.error) throw sanoSpeechProblem(plan);
  if (expectedRate != null && plan.rate !== expectedRate) throw sanoSpeechProblem({error: "rate", voice: chosen});
  return plan;
}
let sanoInventory = null, sanoInventoryVersion = 0;
// Only pass an explicitly chosen device. Automatic voice routing belongs to the server, which can use a CPU-only pack
// even when this model's general default device is a GPU.
const sanoDevice = () => S.runOn.sano ?? "";
async function refreshSano() {
  const version = ++sanoInventoryVersion, device = sanoDevice();
  try {
    const query = new URLSearchParams({model: "sano", ...device && {device}});
    const reply = await (await api("/v1/audio/voices?" + query)).json();
    if (version === sanoInventoryVersion && device === sanoDevice()) sanoInventory = Array.isArray(reply.voices) ? reply.voices : null;
  } catch { if (version === sanoInventoryVersion) sanoInventory = null; }
}
const sanoChosen = () => sanoVoiceId(S.values.sano?.voice);
// The selected local voice owns its language; the server supplies its matching default.
const catalogVoiceLanguage = (m, voice) => {
  if (m.id !== "sano" || inCloud(m.id)) return "";
  const code = sanoVoice(sanoInventory ?? [], voice)?.language?.replaceAll("_", "-").toLowerCase() ?? "";
  return code.split("-")[0] === "en" ? "" : code.split("-")[0];
};
const sanoEnglishVoice = (m, voice) => m.id === "sano" && !inCloud(m.id) && /^en(?:[_-]|$)/i.test(sanoVoice(sanoInventory ?? [], voice)?.language ?? "");
// Models and precisions
const list = kind => [...S.models.values()].filter(m => m.kind === kind);
const precisionAt = (id, tag) => S.models.get(id).precisions.find(p => p.id === tag);
// Some image models can load a smaller text encoder. The choice is kept with the settings of its model. Nothing here
// for the encoder that this server loads by itself, and for a precision that has no choice.
const encoderOf = (id, tag, encoder = S.values[id]?.text_encoder) => {
  const p = precisionAt(id, tag);
  return encoder !== p?.text_encoder && p?.text_encoders?.[encoder] ? encoder : "";
};
const withEncoder = (id, p) => {
  const encoder = p && encoderOf(id, p.id);
  return encoder ? {...p, partial_bytes: 0, minimum_memory_gb: undefined, ...p.text_encoders[encoder], encoder} : p;
};
// For a request and a command. A terminal has the encoder of the catalog by itself, whatever this server was started with.
const encoderField = id => {
  const m = S.manifests[id], tag = tagOf(id), own = precisionAt(id, tag)?.text_encoder, encoder = encoderOf(id, tag) || own;
  return encoder && (encoder !== own || !m.precisions[tag].files.includes(m.text_encoders[encoder].file)) ? {text_encoder: encoder} : {};
};
const has = (id, tag, encoder) => (encoder = encoderOf(id, tag, encoder)) ? precisionAt(id, tag).text_encoders[encoder].pulled : S.models.get(id).pulled_precisions?.includes(tag) ?? false;
const needsSetup = (id, p) => !p.available || (p.needs_conversion && !has(id, p.id));
const usable = m => m.precisions.filter(p => p.available && !p.needs_conversion);
// The Precision list has those that must be converted in a terminal too: the page says how.
const offerable = m => m.precisions.filter(p => p.available);
// The device that runs a model which the server's own choice of hardware cannot: the processor beside an old card, say.
const otherDevice = m => m.precisions.some(p => p.available) ? undefined : m.devices[0];
const copyTags = m => m.inputs?.[refRole(m)]?.precisions; // the precisions that copy a voice, where not every one does
// Those, while the chosen speech model has a voice to copy: a recording, a saved voice, or a line of the text that names one.
function copying(id) {
  const m = S.kind === "speech" && S.model === id ? S.manifests[id] : null, only = m && copyTags(m);
  if (!only) return null;
  const known = new Map([...Object.values(m.precisions).flatMap(p => p.voices ?? []), ...S.saved].map(x => [plain(x), x]));
  return S.ref || copied(m) || cast(box.value, known).some(line => S.saved.includes(line.voice)) ? only : null;
}
// The same for one line of a result that was made without a copied voice.
const copyKey = (m, key) => { const only = copyTags(m); return !only || only.includes(key.slice(m.id.length + 1)) ? key : `${m.id}:${only[0]}`; };
function tagOf(id) {
  const only = copying(id);
  if (only) return only.find(tag => tag === S.picked[id]) ?? only[0];
  const m = S.models.get(id), open = tag => m.precisions.some(p => p.id === tag && p.available), picked = open(S.picked[id]) ? S.picked[id] : undefined;
  // A precision that the server puts on the processor beside the GPU is not picked over one that runs on the GPU.
  const here = tag => m.precisions.some(p => p.id === tag && p.available && p.device !== "cpu");
  // The server's default can be one that does not run here: a GPU's, when the GPU could not be asked about itself.
  const runs = open(m.default_precision);
  const first = runs ? m.default_precision : (usable(m).find(p => p.device !== "cpu") ?? usable(m)[0] ?? m.precisions.find(p => p.available))?.id ?? m.default_precision;
  return picked ?? (first && m.pulled_precisions?.includes(first) ? first : [m.precision, ...m.pulled_precisions ?? []].find(tag => m.pulled_precisions?.includes(tag) && here(tag)) ?? (runs ? undefined : m.pulled_precisions?.find(open)) ?? first) ?? m.precisions[0].id;
}
// The hardware: what the server chose by itself, unless the user chose for this model.
const deviceField = id => S.runOn[id] ? {device: S.runOn[id]} : {};
// Save graphics memory: a part of the model waits in main memory. The server says with which size, for models where it helps.
const saves = (id, p) => S.values[id]?.offload === true && p.offload || "";
const offloadField = (id, offload = saves(id, precisionOf(id))) => offload ? {offload} : {};
// CPU threads, chosen under Settings for this browser, as `--threads`. None for a server that does not say how many it has,
// which is one that others reach, nor for a count that it does not have. The server's own count needs no saying.
const threadCount = () => { const n = Number(store.get("threads")), c = S.computer; return Number.isInteger(n) && n >= 1 && n <= c?.max_threads && n !== c.threads ? n : 0; };
// A precision whose engine has no count, as Turbo's on an NVIDIA card, says so in the model list: none is named for it.
const threadField = id => threadCount() && precisionOf(id)?.threads !== false ? {threads: threadCount()} : {};
function deviceName(id) {
  if (id === "cpu") return t("Processor");
  const all = S.computer?.devices ?? [], d = all.find(x => x.id === id) ?? (S.computer?.device.id === id ? S.computer.device : null), same = all.filter(x => x.id !== "cpu" && x.name === d?.name); // a Mac's chip is both
  const name = d?.name.replace(/^(NVIDIA|AMD)( GeForce| Radeon)? /, ""); // a short list cuts off the rest
  return !d ? id : same.length > 1 ? `${name} (${same.indexOf(d) + 1})` : name;
}
const blocked = p => p?.available === false || p?.prepared === false;
const ready = (id, there = inCloud(id)) => there ? cloudReady() : id === "sano" ? !!sanoInventory && sanoVoiceReady(sanoInventory, sanoChosen(), sanoDevice()) && !blocked(precisionOf(id)) : has(id, tagOf(id)) && !blocked(precisionOf(id));
const setupLabel = p => p.missing_runner ? t("Engine not installed") : !p.available ? t("Not for this device") : t("Setup needed");
const prepareCommand = (m, p) => `multimodal pull ${keyOf(m.id)} --device ${placeOf(m, p)}`;
const keyOf = id => `${id}:${tagOf(id)}`;
const precisionOf = id => withEncoder(id, precisionAt(id, tagOf(id)));
// The name that the server gives a download
const jobOf = (id, p = precisionOf(id)) => { const key = `${id}:${p.id}${p.encoder ? "+" + p.encoder : ""}`; return id === "sano" ? sanoVoiceKey(key, sanoChosen()) : key; };
const size = bytes => bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : (bytes && Math.max(1, Math.round(bytes / 1e6))) + " MB";
// One figure for a memory size in GB, the same wherever it is shown: one decimal below 10 GB, else whole.
const gbFigure = n => n.toFixed(n < 10 ? 1 : 0);
const listedSize = p => p.download_bytes ? size(p.download_bytes) : ""; // the server leaves it out when it cannot tell
// Where the server runs this precision by itself: a precision that only the processor can run has its own device.
const placeOf = (m, p) => p.device ?? m.device;
// Metal is not one of them until it is measured.
const onCard = id => /^(cuda|rocm)/.test(placeOf(S.models.get(id), precisionOf(id) ?? {}));
// Why this precision may not work here, or "". The memory figures are estimates, so a near miss passes.
function short(m, p, memoryOnly = false) {
  const c = S.computer, key = jobOf(m.id, p);
  if (!c) return "";
  const bytes = Math.min(p.missing_bytes ?? 0, (p.download_bytes ?? 0) - (S.pulls[key]?.done ?? 0)), gb = n => gbFigure(n) + " GB";
  const at = placeOf(m, p), card = (c.devices?.find(d => d.id === at) ?? (at === c.device.id ? c.device : null))?.memory_gb, have = card || c.ram_gb, all = p.minimum_memory_gb ?? p.memory_gb ?? (p.download_bytes ?? 0) / 1e9, need = card && saves(m.id, p) ? Math.min(all, parseFloat(p.offload)) : all;
  if (have && need > have * 1.05 && !(card && at !== "metal" && c.offload)) return at === "metal" ? t("Needs about {0} of memory, and the GPU of this Mac can use {1}.", gb(need), gb(have)) : card
    ? t("Needs about {0} of memory, and this graphics card has {1}.", gb(need), gb(have))
    : t("Needs about {0} of memory, and Multimodal.cpp can use {1} here.", gb(need), gb(have));
  return !memoryOnly && bytes > c.disk_free_gb * 1e9 ? t("The download needs {0} of disk space, and {1} are free.", gb(bytes / 1e9), gb(c.disk_free_gb)) : "";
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
  if (!selected || !known(selected) || !hasMemory(model, selected) || !short(model, selected, true)) return;
  const candidates = list(kind).filter(m => m.id !== model.id && !WORDLESS.includes(m.id) && m.precisions?.length)
    .map(m => ({model: m, precision: precisionOf(m.id)}))
    .filter(({model: m, precision: p}) => p && p.available && !p.needs_conversion && known(p) && hasMemory(m, p) && !short(m, p));
  const first = (all, size) => all.sort((a, b) => Number(has(b.model.id, b.precision.id)) - Number(has(a.model.id, a.precision.id)) || size(a.precision) - size(b.precision))[0]?.model;
  // A Mac first gets a model that fits whole. One that reads weights from its files comes after that, and only with the
  // 16 GB that such a model was tried with.
  const whole = ({model: m, precision: p}) => placeOf(m, p) !== "metal" || !short(m, {...p, minimum_memory_gb: undefined}, true);
  return first(candidates.filter(whole), memory) ?? (S.computer.ram_gb > 16 ? first(candidates, p => p.memory_gb) : undefined);
}
function advice(m) {
  // Never a larger download than the one that does not fit, unless it streams its weights or both figures were measured.
  const why = short(m, precisionOf(m.id)), other = fitting(m);
  return other ? t("{0} {1} should fit.", why, other.id) : why;
}
// The precision that the advice names, if there is one to switch to.
function fitting(m) {
  const p = precisionOf(m.id), only = copying(m.id);
  return short(m, p) ? usable(m).filter(x => placeOf(m, x) === placeOf(m, p) && only?.includes(x.id) !== false && !short(m, x) && (x.streams || x.memory_measured && p.memory_measured || !(x.download_bytes > p.download_bytes))).sort((a, b) => (b.download_bytes ?? 0) - (a.download_bytes ?? 0))[0] : undefined;
}
const load = (p, name) => !p.download_bytes ? t("Download") : name ? t("Download {0}, {1}", name, size(p.missing_bytes || p.download_bytes)) : t("Download {0}", size(p.missing_bytes || p.download_bytes));
const manifest = async id => S.manifests[id] ??= tidy(await (await api("/v1/models/" + encodeURIComponent(id))).json());
// Sounds and voices, not words, words that are already known, and a picture model that takes no words: never a screen's default or suggestion.
const WORDLESS = ["ast-audioset", "nemotron-3-diarization", "pyannote-community-1", "wespeaker-resnet34-lm", "qwen3-forced-aligner", "birefnet-lite"];
let refreshing = null;
const refresh = () => refreshing ??= (async () => {
  try {
    const computer = S.computer ? null : api("/v1/system").then(reply => reply.json()).catch(() => null);
    const {data} = await (await api("/v1/models")).json();
    await restored; // fetch in parallel, but install the saved take snapshot before exposing controls
    const initial = new Map(data.map(m => [m.id, m])), listings = new Map([["", initial]]);
    // Keep the previous catalog and its overrides together until every listing is ready.
    const models = new Map(initial), runOn = {...S.runOn};
    for (const [id, device] of Object.entries(runOn)) if (!initial.get(id)?.devices.includes(device)) delete runOn[id];
    for (const device of new Set(Object.values(runOn))) {
      const {data} = await (await api("/v1/models?device=" + encodeURIComponent(device))).json();
      listings.set(device, new Map(data.map(m => [m.id, m])));
    }
    for (const [id, device] of Object.entries(runOn)) {
      const m = listings.get(device).get(id);
      if (m?.device === device && m.precisions.some(p => p.available)) models.set(id, m);
      else delete runOn[id];
    }
    S.models = models;
    S.runOn = runOn;
    S.modelListings = listings;
    // Without a model of the user's own, a screen starts with a downloaded one, or with one that fits this computer.
    const unset = kind => S.models.get(S[kind].model)?.kind !== kind;
    // A chosen thread count is sent only to a server that has that many, so it waits for that answer too.
    if (store.get("threads") || Object.keys(FIRST_MODEL).some(unset)) S.computer ??= await computer;
    for (const [kind, first] of Object.entries(FIRST_MODEL)) {
      const best = [S.models.get(first), ...list(kind).filter(m => !WORDLESS.includes(m.id))].filter(Boolean);
      // Turbo comes before the other Whisper sizes, which sort ahead of it by name.
      const turbo = best.findIndex(m => m.id === "whisper-turbo"), sizes = best.findIndex(m => m.id.startsWith("whisper-"));
      if (turbo > sizes) best.splice(sizes, 0, ...best.splice(turbo, 1));
      if (unset(kind)) {
        const previous = S[kind].model, pulled = best.find(m => m.pulled)?.id;
        S[kind].model = pulled ?? best[0]?.id;
        if (!pulled) S[kind].model = modelSuggestion(kind)?.id ?? S[kind].model;
        if (kind in PICTURES && previous !== S[kind].model) resetPreview(kind);
      }
      if (S[kind].model) await manifest(S[kind].model);
    }
    await findVoices(S.manifests[S.speech.model]);
    if (S.models.has("sano")) await refreshSano();
    $("#offline").hidden = true;
    api("/v1/system").then(reply => reply.json()).then(found => { S.computer = found; drawComputer(); drawRows(); drawDock(); const other = $("#other-server"); other.hidden = !found.other_server; other.textContent = found.other_server ? t("Another multimodal server runs on port {0}. Your history is there.", found.other_server) : ""; if (found.cloud) { cloud.url = found.cloud; if (S.menu === "model") openMenu("model", true); } }, () => {});
  } catch { $("#offline").hidden = false; }
  refreshing = null;
})();
const changingDevice = id => !!id && S.deviceChange?.id === id;
// A saved result can name hardware that has gone since. It is then made again on Automatic.
const sentDevice = take => ({...S.models.get(take.model)?.devices?.includes(take.device) ? {device: take.device} : {}, ...take.offload && {offload: take.offload}, ...take.threads && {threads: take.threads}});
async function useDevice(id, device, wanted = () => true) {
  S.deviceChange?.controller.abort();
  if (device && !S.models.get(id).devices.includes(device)) device = ""; // a saved result can name hardware that has gone since
  if (S.runOn[id] === (device || undefined)) return;
  const controller = new AbortController(), {signal} = controller, hash = location.hash, model = S.model;
  S.deviceChange = {id, controller};
  const current = () => !signal.aborted && location.hash === hash && S.model === model && wanted();
  try {
    drawPulls();
    const query = device ? "?device=" + encodeURIComponent(device) : "";
    const {data} = await (await api("/v1/models" + query, {signal})).json();
    // A background refresh may still be reading the previous device's precisions.
    while (refreshing && current()) await refreshing;
    if (!current()) return false;
    const listing = new Map(data.map(m => [m.id, m])), m = listing.get(id);
    if (!m?.precisions.length || (device && (m.device !== device || !m.devices.includes(device) ||
        !m.precisions.some(p => p.available && placeOf(m, p) === device)))) throw new Error(t("Device unavailable."));
    // Commit the device and matching precision metadata in the same turn.
    S.modelListings.set(device || "", listing);
    S.models.set(id, m);
    if (device) S.runOn[id] = device; else delete S.runOn[id];
    if (id === "sano") { sanoInventory = null; await refreshSano(); if (!current()) return false; }
    const said = t("Run on is now {0} for {1}.", device ? deviceName(device) : t("Automatic"), m.name);
    note(said);
    return said;
  } catch {
    if (current()) note(t("Could not switch hardware. Your previous choice is unchanged."));
    return false;
  } finally {
    if (S.deviceChange?.controller === controller) {
      S.deviceChange = null;
      drawPulls();
    }
  }
}
async function choose(id, wanted = () => true) {
  S.deviceChange?.controller.abort();
  const {kind} = S.models.get(id), at = S[kind];
  at.cloud &&= !cloud.models.size || cloud.models.has(id); // a model that Cloud does not list runs here
  // Both the model picker and Ctrl+K reach here before waiting for a device or manifest.
  if (kind === "transcription" && at.opening && (at.model !== id || !at.opening.wanted())) {
    cancelOpening();
    drawBox();
  }
  // A model picked that only another device runs goes to that one, and the page says so.
  const elsewhere = !at.cloud && otherDevice(S.models.get(id));
  if (elsewhere && await useDevice(id, elsewhere, wanted) === false) return false;
  if (!wanted()) return;
  at.problem = null;
  try { await findVoices(await manifest(id)); } catch (error) { if (wanted()) at.problem = error; return; }
  if (!wanted()) return;
  if (kind in PICTURES && at.model !== id) resetPreview(kind);
  // A background remover takes no words: the model that does is kept for the way back, and for the next start.
  const wordless = kind === "image" && WORDLESS.includes(id);
  if (wordless && !WORDLESS.includes(at.model)) at.words = at.model;
  at.model = id;
  if (id === "sano") { await refreshSano(); if (!wanted() || at.model !== id) return false; }
  at.chosen = true;
  if (!wordless) store.set(kind + "-model", id);
  if (kind === "speech" && !refRole(S.manifests[id])) stopMic();
}

// Background removal is offered where a picture is, as upscaling is: a button under each picture, and Remove a
// background for a file of your own, both on Images.
const remover = () => list("image").find(m => WORDLESS.includes(m.id))?.id; // the only picture models without words
const writer = () => [S.image.words, ...list("image").filter(m => m.pulled).map(m => m.id)].find(id => S.models.has(id) && !WORDLESS.includes(id));
// To the Images screen with this model. A remover starts with the new files only: what was attached for a model with
// words waits, and comes back with such a model (pickModel).
async function imagesWith(id, files) {
  const from = S.image.model, remove = WORDLESS.includes(id);
  openHash("images");
  where(id, false);
  await pickModel(id);
  if (remove && S.image.model === id) {
    if (!WORDLESS.includes(from)) [S.image.kept, S.image.refs] = [S.image.refs, {}];
    else if (files.length) for (const role in S.image.refs) while (S.image.refs[role].length) unref("image", role, 0);
  }
  drawBox();
  drawEmpty();
  if (S.kind !== "image" || S.model !== id) return;
  if (files.length) await addRefs(files, "image");
  $($("#text").hidden ? "#go" : "#text")?.focus();
}

// Downloads and loaded models belong to the server. This only follows them, so a reload or a second tab shows the same.
let events = null, awake;
function follow() {
  events?.close();
  events = new EventSource("/v1/events");
  let lost = false;
  events.onopen = async () => {
    const {model} = S;
    S.pulls = {}; // the server sends its downloads next, and a restarted one has none
    for (const kind in FIRST_MODEL) if (S[kind].problem?.message === t("The server is not answering.")) S[kind].problem = null; // it answers again
    if (lost) S.after = null;
    lost = false;
    await refresh();
    if (S.model !== model || !$("#voices").firstChild) drawBox();
    drawPulls();
  };
  events.onerror = () => { lost = true; $("#offline").hidden = false; };
  events.onmessage = async ({data}) => {
    const event = JSON.parse(data);
    // Edge puts a tab to sleep after 15 minutes out of sight, and its timers with it, unless the tab holds a lock.
    if (event.type === "temporary") awake ??= navigator.locks?.request("page", {mode: "shared"}, () => new Promise(() => {}));
    if (event.type === "loaded") {
      const before = loadedOn();
      S.loaded = event;
      if (loadedOn() !== before) drawRows(); // only then: a redraw closes an open list of choices
      return drawMemory();
    }
    if (event.type !== "pull") return;
    event.speed = speed(event);
    const before = S.pulls[event.model];
    S.pulls[event.model] = event;
    if (before?.state === event.state) return progress(event);
    const asked = !active(event) && event.model === S.after?.key ? S.after : null; // read before the wait: a press during it is for the next try
    if (asked) S.after = null;
    if (!active(event)) {
      await refreshing; await refresh(); // what is on disk changed, however it ended
      if (S.page === "create" && S.kind === "speech" && event.model.split(":")[0] === S.model) syncVoicePreviews();
    }
    drawPulls();
    if (S.model === "sano" && S.page === "create" && event.model.startsWith("sano:")) syncSanoCards();
    if (event.state !== "done" || !asked && S.after?.key !== event.model) return;
    const request = asked || S.after;
    if (S.after?.key === event.model) S.after = null;
    // Another task is open now than the one it was asked for on: nothing starts there, and it is said.
    if (request.kind && S.kind !== request.kind) return note(request.kind === "transcription" ? t("Download complete. Open Transcribe to continue.") : request.kind === "upscale" ? t("Download complete. Review your changes and press Upscale.") : t("Download complete. Review your changes and press Generate."));
    if (S.job || !S.model || changingDevice(S.model) || jobOf(S.model) !== event.model || S.model === "sano" && !ready(S.model) || request.device !== undefined && request.device !== (S.runOn.sano ?? "")) return;
    // What was asked for with the download was asked of this computer: it never starts in Cloud.
    if (S.kind === "transcription") { if (S.files.length && !S.files.cloud) useFiles(S.files); }
    else if (!S[S.kind].cloud) {
      if (S.kind === "speech") speak();
      else if (S.kind === "music") { if (box.value.trim()) compose(); }
      else if (S.kind in PICTURES && ready(S.model, false) && request.sameDraft) {
        if (S.page === pageOf(S.kind) && request.sameDraft()) create();
        else note(S.kind === "upscale" ? t("Download complete. Review your changes and press Upscale.") : t("Download complete. Review your changes and press Generate."));
      }
    }
  };
}
const seen = {}; // by download: where it stood in the last few seconds
function speed(pull, now = performance.now()) { // bytes in a second, once a second of it has been seen
  if (pull.state !== "downloading" || pull.retrying) return void delete seen[pull.model];
  const past = seen[pull.model] ??= [];
  past.push([now, pull.done]);
  while (past.length > 2 && past[1][0] <= now - 3000) past.shift();
  const [at, done] = past[0];
  return now - at >= 1000 && pull.done > done ? (pull.done - done) / (now - at) * 1000 : undefined;
}
const active = pull => pull && ["queued", "downloading", "cancelling"].includes(pull.state);
const share = pull => pull.total ? pull.done / pull.total : 0;
const percent = pull => Math.floor(share(pull) * 100) + "%";
const got = pull => pull.state === "queued" ? t("Waiting") : pull.state === "cancelling" ? t("Stopping") : pull.retrying ? t("No connection, trying again") : !pull.total ? size(pull.done) : pull.done >= pull.total ? t("Checking") : t("{0} of {1}", size(pull.done), size(pull.total)) + (pull.speed >= 1e5 ? ` · ${(pull.speed / 1e6).toFixed(pull.speed < 1e7 ? 1 : 0)} MB/s` : "");
const pullProblem = ({error}) => error.code === "no_connection" ? {message: t("No connection to the download server."), hint: t("Check the connection to the internet, and try again.")} : error;
const pulling = (key, job) => `<progress data-pull-of="${esc(key)}" value="${share(job)}" aria-label="${t("Download")}"></progress><span data-pull-of="${esc(key)}">${got(job)}</span>`;
function progress(pull) {
  for (const el of $$("[data-pull-of]")) {
    if (el.dataset.pullOf !== pull.model) continue;
    if (el.tagName === "PROGRESS") el.value = share(pull); else el.textContent = el.dataset.percent === undefined ? got(pull) : percent(pull);
  }
}
// A model that is not for business use asks once, before its first download from this page.
async function agreed(id) {
  const m = S.models.get(id), ok = (store.get("noncommercial-ok") || "").split(" ");
  if (m?.license_terms !== "noncommercial" || m.pulled || ok.includes(id)) return true;
  const url = (await manifest(id).catch(() => {}))?.license_url, dialog = $("#license-ask");
  if (dialog.open) return false;
  $("#license-ask-model").textContent = m.name;
  $("#license-ask-use").textContent = t(m.license_use);
  $("#license-ask-link").innerHTML = /^https:\/\//.test(url) ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(m.license)}</a>` : esc(m.license);
  dialog.showModal();
  // Its buttons and Escape answer. Not its "close" event: a browser may send that one late, into the next question.
  return new Promise(resolve => {
    const answer = yes => {
      dialog.onclick = dialog.oncancel = null;
      dialog.close();
      if (yes) store.set("noncommercial-ok", [...ok, id].join(" ").trim());
      resolve(yes);
    };
    dialog.onclick = event => { const button = event.target.closest("button"); if (button) answer(button.value === "download"); };
    dialog.oncancel = () => answer(false);
  });
}
async function pull(key, cancel) {
  S.refused = null;
  const [baseKey, voice] = key.split(" --voice ");
  const [name, settings] = baseKey.split(" --extras"), extras = settings === undefined ? undefined : settings ? JSON.parse(settings) : true;
  const [model, text_encoder] = name.split("+"), [id] = model.split(":");
  if (!cancel && changingDevice(id)) return;
  if (!cancel && !await agreed(id)) { // nothing is downloaded, and nothing is made after it
    if (S.after?.key === key) { S.after = null; endLive(); }
    return;
  }
  const device = id === "sano" && cancel ? S.sanoPullDevices[key] : S.runOn[id];
  if (id === "sano" && !cancel) {
    if (!sanoVoicePull(model, device || sanoDevice(), voice, sanoInventory ?? [])) return;
    if (active(S.pulls[key]) && (S.sanoPullDevices[key] ?? "") !== (device ?? "")) { note(t("Wait for the current task or download to finish before switching hardware.")); return; }
    S.sanoPullDevices[key] = device ?? "";
  }
  try {
    const reply = await (await api("/v1/models/pull" + (cancel ? "/cancel" : ""), {body: {model, ...text_encoder && {text_encoder}, ...extras && {extras}, ...voice && {voice}, ...device && {device}}})).json(), now = S.pulls[key];
    // The event stream may already have reported something newer than this reply.
    if (cancel ? active(now) : !(now?.attempt >= reply.attempt)) S.pulls[key] = reply;
  } catch (error) {
    if (cancel) return; // it had just ended
    if (S.after?.key === key) S.after = null;
    S.pulls[key] = {model: key, state: "failed", error};
  }
  drawPulls();
}
async function unload(key, device) {
  const {busy} = await (await api("/v1/models/unload", {body: {model: key, ...device && {device}}})).json();
  if (busy.length) throw {message: t("This model is still working."), hint: t("Stop it or wait, then try again.")};
}
async function remove(key) {
  S.refused = null;
  const path = "/v1/models/" + encodeURIComponent(key);
  try {
    await api(path, {method: "DELETE"}).catch(async error => {
      if (error.code !== "model_loaded") throw error;
      await unload(key);
      await api(path, {method: "DELETE"});
    });
    for (const job in S.pulls) if (job.split("+")[0] === key) delete S.pulls[job];
    tabs?.postMessage("models");
    note(t("Deleted {0}.", key));
  } catch (error) { S.refused = {key, error}; } // shown in the row of the model until that page is left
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
    if (m.id === "sano" && name === "voice") continue; // its values arrive from the device-scoped voice endpoint
    if (p?.values && !(name === "voice" && refRole(m)) && !(name === "voice" ? hasVoice(m, set) : p.values.some(v => String(v) === String(set))) || set > p?.max || set < p?.min) delete S.values[m.id][name];
  }
  const set = S.values[m.id];
  if (set?.language && speaks(m, value(m, "voice"))) { // kept by 0.1.7, which sent it beside the voice
    set.voice = speaker(m, set.language) ?? value(m, "voice");
    delete set.language;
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
  } catch { stored = new Map(); note(t("The browser could not keep this change.")); }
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
  if (presetsHere().some(p => p.name === name) === remove) return note(t("The browser could not keep this change."));
  S.preset = remove ? "" : name;
  note(remove ? t("{0} is deleted.", name) : t("{0} is saved.", name));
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
const LABEL = {timestamps: "Times for every", vad: "Leave out silence and noise", cfg_scale: "Guidance", top_p: "Top p", top_k: "Top k", guidance_scale: "Guidance", negative: "Leave out", negative_prompt: "Leave out", fps: "Frames per second", output_resolution: "Side of an added picture", embed_settings: "Keep these settings in the picture", sigmas: "Noise levels", num_speakers: "Number of speakers", min_speakers: "Fewest speakers", max_speakers: "Most speakers", exclusive: "One speaker at a time", speaker_embeddings: "Speaker embeddings",
  // ACE-Step
  vocal_language: "Lyrics language", duration: "Length in seconds", bpm: "Tempo (BPM)", keyscale: "Key", timesignature: "Time signature", shift: "Schedule shift", timesteps: "Timesteps",
  sampler_mode: "Sampler", infer_method: "Inference method", dcw_enabled: "DCW correction", dcw_mode: "DCW mode", dcw_scaler: "DCW strength", dcw_high_scaler: "DCW strength, high band",
  velocity_norm_threshold: "Velocity limit", velocity_ema_factor: "Velocity smoothing", latent_shift: "Latent shift", latent_rescale: "Latent scale", thinking: "Write audio codes first",
  use_cot_metas: "Let the model choose tempo, key and length", use_cot_caption: "Let the model write a longer description", use_cot_language: "Let the model choose the language",
  use_constrained_decoding: "Keep the plan in its fields", lm_temperature: "Planner temperature", lm_cfg_scale: "Planner guidance", lm_top_k: "Planner top k", lm_top_p: "Planner top p",
  lm_repetition_penalty: "Planner repetition penalty", lm_negative_prompt: "Planner: leave out", audio_codes: "Audio codes", enable_normalization: "Set the peak level",
  normalization_db: "Peak level in dB", fade_in_duration: "Fade in, seconds", fade_out_duration: "Fade out, seconds",
  // Upscalers
  outscale: "Scale", tile: "Tile size", tile_pad: "Tile overlap", pre_pad: "Border", repeats: "Times to run the model", alpha_upsampler: "Transparency", denoise_strength: "Noise removal"};
const FIRST = ["language", "speed", "instructions", "preset", "steps", "seed", "outscale", "tile"], LAST = ["width", "height", "sigmas", "boxes"]; // the shape and size set the first two
const REGION = {a: "American", b: "British", e: "Spanish", f: "French", h: "Hindi", i: "Italian", j: "Japanese", p: "Portuguese", z: "Chinese"};
// A Kokoro voice speaks one language, which the first letter of its name tells: another language is another voice.
const SPEAKS = {a: "en-US", b: "en-GB", e: "es", f: "fr", h: "hi", i: "it", j: "ja", p: "pt-BR", z: "zh"};
const speaks = (m, voice) => m.id === "kokoro" ? SPEAKS[voice[0]] : undefined;
// The first voice of a language: the chosen one if it speaks it. The language is written as the engine takes it: "es", "PT-BR", "fr-fr" or "e".
function speaker(m, language) {
  const all = [value(m, "voice"), m.params.voice.default, ...voices(m)], asked = language.trim().toLowerCase();
  const tag = voice => speaks(m, voice).toLowerCase(), short = tag => tag.split("-")[0];
  return all.find(voice => asked === tag(voice) || asked === voice[0]) ?? all.find(voice => short(asked) === short(tag(voice)));
}
const label = name => t(LABEL[name] ?? title(name).replaceAll("_", " "));
const voiceName = (voice, display = true) => { if (voice.includes("+")) return [partsOf(voice).map(x => voiceName(x)[0]).join(" + "), voiceName(partsOf(voice)[0], display)[1]]; const m = /^([a-z])([fm])_(.+)$/.exec(voice); return m && REGION[m[1]] ? [title(m[3]), display ? t(REGION[m[1]]) : REGION[m[1]]] : [voice.split("_").filter(Boolean).map(title).join(" "), ""]; };
// Some models mix voices: their names are joined with "+", and each may have its weight in parentheses.
const partsOf = voice => String(voice).split("+").map(part => part.replace(/\(.*\)$/, ""));
const blends = m => m.features?.voice_blending === "now" && !inCloud(m.id);
const hasVoice = (m, voice) => presetVoices(m).includes(voice) || blends(m) && partsOf(voice).every(part => presetVoices(m).includes(part));
// Some models name no default voice: the first one is chosen, and its card shows it.
// Transcripts have times, so that they can play in step with their sound: for every word where the model gives them freely.
const value = (m, name) => (name === "voice" && m.params.voice?.values && !refRole(m) && !hasVoice(m, S.values[m.id]?.voice)
  ? undefined : chosen(m, name)) ?? (name === "seed" && S.models.get(m.id).kind in PICTURES ? "" : name === "timestamps" ? m.params[name].default && m.params[name].values.includes("segment") ? "segment" : m.params[name].values[0] : usual(m, name)) ?? (name === "voice" ? voices(m)[0] : undefined) ?? "";
// Settings that have one possible value, that another setting covers, or that belong to a video to change, which has them beside it.
const fixed = p => p.type === "array" && !["sigmas", "boxes", "timesteps"].includes(p.server) || p.type === "size" || p.status === "planned" || p.min != null && p.min === p.max || Boolean(p.server?.startsWith("retake_"));
const isRefText = param => param.server === "reference_text";
const refRole = m => Object.keys(m.inputs).find(role => m.inputs[role].server === "reference_audio_b64");
const refRequired = m => !m.tasks.includes("tts");
// Qwen3-TTS needs the words spoken in the recording, or this setting, which copies the sound of the voice alone.
const SOUND_ONLY = "x_vector_only";
const soundOnly = m => SOUND_ONLY in m.params && S.ref && !S.refText;
// The other models that take the words cannot copy a voice without them, unless the recording's entry says so.
const needsWords = m => !!refRole(m) && m.inputs[refRole(m)].needs_words !== false && !(SOUND_ONLY in m.params) && [...Object.values(m.params), ...Object.values(m.inputs)].some(isRefText);
// What is missing to copy a voice, or null.
function copyProblem(m, lines) {
  if (!refRole(m) || lines.length && lines.every(line => line.voice)) return null;
  if (!S.ref) return copied(m) || !refRequired(m) ? null : {message: t("This model copies a voice."), hint: t("Press Choose a voice to record one, or to pick a file of 5 to 30 seconds.")};
  if (!needsWords(m) || S.refText.trim()) return null;
  return {message: t("This model needs the words spoken in your recording."), hint: S.ref.listening ? t("They are being written down. Try again in a moment.") : t("Press Your recording and type them.")};
}
// Only one precision of Kokoro has the dictionary that its Japanese voices need.
const JAPANESE = "f32-multilingual";
const presetVoices = m => (m.id === "sano" && sanoInventory ? sanoInventory.map(v => v.id) : m.precisions?.[tagOf(m.id)]?.voices ?? m.params.voice?.values ?? []).filter(voice => speaks(m, voice) !== "ja" || tagOf(m.id) === JAPANESE);
const voices = m => m.id === "sano" ? presetVoices(m) : presetVoices(m).length > 1 ? presetVoices(m) : [];
// "partial": the model often answers in the language it heard, so the page does not offer it.
export const translates = m => m.tasks.includes("translate") && m.features.translation === "now";
function diarizers(m, device = S.runOn[m.id] ?? "") {
  // A transcript can come from a device that was chosen before a reload: the list for Automatic still knows its files.
  const models = S.modelListings?.get(device) ?? S.modelListings?.get("");
  return m.params.diarizer.values.map(id => models?.get(id)).filter(model => model?.precisions.some(p => p.available && (!p.needs_conversion || p.prepared)));
}
// The downloaded precision that runs here, first the one that the server takes for the name alone.
const downloaded = model => [model.precision, ...model.pulled_precisions].find(tag =>
  model.pulled_precisions.includes(tag) && model.precisions.some(p => p.id === tag && p.available));
// When the names of the speakers come: after Stop, or during the talk too.
const labelsLive = m => m.features.live_speakers === "now" && !inCloud(m.id) && onCard(m.id)
  && value(m, "diarizer") !== "pyannote-community-1"; // it names the speakers of a whole recording
const labelsWhen = m => labelsLive(m) ? t("Speaker labels appear beside finished sentences.") : t("Speaker labels appear when the recording is finished.");
export function diarizerKey(m, id, device) {
  const tag = diarizers(m, device).filter(model => model.id === id).map(downloaded)[0];
  return tag ? `${id}:${tag}` : id;
}
// A model that only times the words of a given text cannot run without one.
export const onlyTimes = m => Boolean(m?.features?.alignment && !m.features.transcription);
export function settingsProblem(m) {
  if (onlyTimes(m) && !String(value(m, "align_text")).trim()) return {message: t("This model needs the words of the recording."), hint: t("Paste them under Align text in Settings.")};
  if (!m.params.diarizer) return;
  const id = value(m, "diarizer");
  if (!id) return;
  const model = diarizers(m).find(model => model.id === id);
  if (!model) return {message: t("Speaker labels are unavailable on this device."), hint: t("Choose another device in Settings, or turn off Speaker labels.")};
  if (!downloaded(model)) return {message: t("{0} is not downloaded.", model.name), hint: t("Download it from Models first, or turn off Speaker labels in Settings.")};
}
const languageNames = () => Intl.DisplayNames && new Intl.DisplayNames(document.documentElement.lang, {type: "language"});
// KittenASR accepts names and codes. Offer its canonical_language codes, while keeping free entry for other spellings.
const kittenLanguages = "ar cs da de el en es fa fi fil fr hi hu id it ja ko mk ms nl pl pt ro ru sv th tr vi yue zh".split(" ");
function transcriptLanguage(m, p, v, at) {
  const codes = p.values ?? (["kitten-asr-tiny", "kitten-asr-small-enhanced", "kitten-asr-medium-enhanced"].includes(m.id) ? kittenLanguages : null);
  if (!codes) return `<label>${t("Language")}<input type="text" ${at} value="${esc(v)}" placeholder="${esc(t(p.placeholder ?? "Automatic, or enter a language code"))}"></label>`;
  const names = languageNames();
  const options = codes.map(code => {
    let name;
    if (code === "auto") return {code, text: t("Automatic")};
    try { name = names?.of(code); } catch {} // Some models use their own identifiers.
    return {code, text: name && name !== code ? `${name} (${code})` : code};
  }).sort((a, b) => a.text.localeCompare(b.text, document.documentElement.lang))
    .map(({code, text}) => `<option value="${esc(code)}" ${code === v ? "selected" : ""}>${esc(text)}</option>`);
  if (!p.default) options.unshift(`<option value="">${t("Automatic")}</option>`);
  const custom = !p.values && v && !codes.includes(v);
  if (!p.values) options.push(`<option value="" data-custom ${custom ? "selected" : ""}>${t("Enter a language code…")}</option>`);
  return `<label>${t("Language")}<select ${at}>${options.join("")}</select></label>`
    + (p.values ? "" : `<label ${custom ? "" : "hidden"}>${t("Language code")}<input type="text" id="language-code" data-param="language" value="${esc(custom ? v : "")}" placeholder="${t("Automatic")}"></label>`);
}
// Before a person chooses, the microphone leaves out silence and a file is sent whole.
const micOnly = (m, name) => name === "vad" && S.values[m.id]?.vad === undefined && !inCloud(m.id) && leavesOutSilence(m);
function fieldInput(m, name) {
  if (!usesSetting(m, name) && !micOnly(m, m.params[name].needs)) return "";
  const p = onDevice(m, m.params[name]), v = value(m, name), at = `id="f-${name}" data-param="${name}"`;
  if (name === "diarizer") {
    const models = diarizers(m);
    if (!models.length && !v) return "";
    const options = models.map(model => `<option value="${esc(model.id)}" ${model.id === v ? "selected" : ""}>${esc(model.name)}</option>`);
    if (v && !models.some(model => model.id === v)) options.push(`<option value="${esc(v)}" selected disabled>${t("Unavailable")}</option>`);
    // Only what the choice needs: the chosen model, or with none chosen and none here, any of them.
    const needed = v ? models.filter(model => model.id === v) : models.some(downloaded) ? [] : models;
    const missing = needed.filter(model => !downloaded(model)).map(model => model.name);
    return `<label>${t("Speaker labels")}<select ${at} aria-describedby="diarizer-help"><option value="">${t("Off")}</option>${options.join("")}</select></label>`
      + `<p class="dim" id="diarizer-help">${missing.length ? esc(t("Download {0} from Models first.", missing.join(t(" or ")))) + " " : ""}${labelsWhen(m)}</p>`;
  }
  const voiceLanguage = name === "language" && catalogVoiceLanguage(m, value(m, "voice"));
  if (voiceLanguage) return `<label>${t("Language")}<select id="f-language" disabled><option value="${esc(voiceLanguage)}">${esc(voiceLanguage)}</option></select></label>`;
  if (p.values?.length === 1) return "";
  if (name === "language" && speaks(m, value(m, "voice"))) {
    const names = languageNames(), spoken = speaks(m, value(m, "voice"));
    const options = [...new Set(voices(m).map(voice => speaks(m, voice)))].map(code => `<option value="${code}" ${code === spoken ? "selected" : ""}>${esc(names?.of(code) ?? code)}</option>`);
    return `<label>${t("Language")}<select id="f-language" data-speaks>${options.join("")}</select></label>`;
  }
  if (m.kind === "transcription" && name === "language") return transcriptLanguage(m, p, v, at);
  if (p.type === "bool") return `<label class="check"><input type="checkbox" ${at} ${v ? "checked" : micOnly(m, name) ? 'checked aria-describedby="mic-only"' : ""}> ${esc(label(name))}</label>${micOnly(m, name) ? `<p class="dim" id="mic-only">${t("On for the microphone, not for files.")}</p>` : ""}`;
  if (p.values) {
    const option = x => `<option value="${esc(x)}" ${x === v ? "selected" : ""}>${esc(typeof x === "string" && name !== "voice" ? t(x) : x)}</option>`;
    return `<label>${esc(label(name))}<select ${at}>${v === "" ? `<option value="">${t("Automatic")}</option>` : ""}${p.values.map(option).join("")}</select></label>`;
  }
  if (p.type === "float" && p.default != null && p.min != null && p.max <= 10) {
    const step = [.05, .01, .005].find(step => Number.isInteger(+((p.default - p.min) / step).toFixed(6))) ?? "any"; // the default is one of the steps
    return `<label><span>${esc(label(name))} <output>${v}</output></span><input type="range" ${at} aria-label="${esc(label(name))}" min="${p.min}" max="${p.max}" step="${step}" value="${v}"></label>`;
  }
  if (p.type === "int" || p.type === "float") return `<label>${esc(label(name))}<input type="number" ${at} step="${p.type === "int" ? p.step ?? 1 : "any"}" min="${p.min ?? ""}" max="${p.max > Number.MAX_SAFE_INTEGER ? Number.MAX_SAFE_INTEGER : p.max ?? ""}" value="${v}" placeholder="${name === "seed" && m.id !== "kokoro" ? t("A new one every time") : t("Automatic")}"></label>`;
  if (name === "boxes") return boxList(m);
  if (name === "timesteps") return `<label>${esc(label(name))}<input type="text" ${at} value="${esc(v)}" placeholder="${t("Automatic")}" dir="ltr" aria-describedby="timesteps-help"></label><p class="dim" id="timesteps-help">${t("For example {0}. They replace Steps and Schedule shift.", ltr("1, 0.6, 0.2"))}</p>`;
  if (name === "audio_codes") return `<label>${esc(label(name))}<textarea ${at} rows="3" dir="ltr" placeholder="${t("Automatic")}" aria-describedby="codes-help">${esc(v)}</textarea></label><p class="dim" id="codes-help">${t("Codes of an earlier song, to make it again from them.")}</p>`;
  if (name === "align_text") return `<label>${esc(label(name))}<textarea ${at} rows="4" dir="auto" placeholder="${esc(onlyTimes(m) ? t("The words of the recording (required)") : t("Optional"))}">${esc(v)}</textarea></label>`;
  if (name === "sigmas") return `<label>${t("Noise levels")}<input type="text" ${at} value="${esc(v)}" placeholder="${t("Automatic")}" dir="ltr" aria-describedby="sigmas-help"></label><p class="dim" id="sigmas-help">${t("For example {0}. Their count replaces Steps.", ltr("1, 0.6, 0.2"))}</p>`;
  return `<label>${esc(label(name))}<input type="text" ${at} value="${esc(v)}" placeholder="${esc(t(p.placeholder ?? (name !== "language" ? "Optional" : "Automatic")))}"></label>`;
}
// Some values of a setting need files that the model's download leaves out. The setting then offers them.
const extrasOf = m => [...S.models.get(m.id)?.extras ?? [], ...precisionOf(m.id)?.extras ?? []];
function extraNote(m, name) {
  const set = inCloud(m.id) ? [] : extrasOf(m).filter(x => x.param === name && x.missing_bytes && [x.value].flat().includes(value(m, name)));
  if (!set.length) return "";
  const key = jobOf(m.id) + " --extras " + JSON.stringify({[name]: value(m, name)}), job = S.pulls[key];
  return `<p class="dim">${esc(t("This setting needs a download of {0}.", size(set.reduce((all, x) => all + x.missing_bytes, 0))))}</p>${job?.state === "failed" ? problem(pullProblem(job)) : ""}<div class="load">`
    + (active(job) ? `${pulling(key, job)}<button type="button" class="chip" data-cancel="${esc(key)}">${t("Cancel")}</button>` : `<button type="button" class="chip" data-pull="${esc(key)}">${t("Download")}</button>`) + "</div>";
}
const field = (m, name) => fieldInput(m, name) + extraNote(m, name);
// A setting with the limits of the engine too, also of the one for the hardware that the model runs on. "page" is for a
// range of which a part works with some voices only.
const onDevice = (m, p) => {
  const entry = S.models.get(m.id), own = entry && !inCloud(m.id) && p.$backend?.[placeOf(entry, precisionOf(m.id) ?? entry)?.split(":")[0]];
  const more = [p.engine, p.page, own].filter(Boolean);
  if (!more.length) return p;
  const numbers = (...all) => all.filter(Number.isFinite), limits = [p, ...more];
  const min = numbers(...limits.map(x => x.min), ...more.map(x => x.above + .001)), max = numbers(...limits.map(x => x.max));
  return {...p, ...own, min: min.length ? Math.max(...min) : undefined, max: max.length ? Math.min(...max) : undefined};
};
const otherSide = {width: "height", height: "width"};
// What the person chose. What only the engine for other hardware takes waits for that hardware, and an emptied number is the default.
const chosen = (m, name) => {
  const v = S.values[m.id]?.[name], p = m.params[name], takes = (p, v) => p.values ? p.values.includes(v) : !(v < p.min || v > p.max);
  if (v === "" && ["int", "float"].includes(p?.type)) return name === "seed" ? v : undefined;
  const waits = name => { const v = S.values[m.id]?.[name], p = m.params[name]; return p && v != null && v !== "" && takes(p, v) && !takes(onDevice(m, p), v); };
  return waits(name) || otherSide[name] && (waits("width") || waits("height")) ? undefined : v; // both sides, or the shape changes
};
const usual = (m, name) => m.params[name] && onDevice(m, m.params[name]).default;
const usesSetting = (m, name) => !fixed(onDevice(m, m.params[name])) && onDevice(m, m.params[name]).status !== "unsupported" && (!m.params[name].needs || Boolean(value(m, m.params[name].needs)));
// The settings of a play's line with a voice of its own: the words of a loaded recording belong to that recording.
const withoutReference = (m, set) => Object.fromEntries(Object.entries(set).filter(([name]) => name !== SOUND_ONLY && !isRefText(m.params[name] ?? {})));
const lineSet = (m, set, voice, englishPreference) => {
  const result = {...withoutReference(m, set), voice};
  if (catalogVoiceLanguage(m, voice)) delete result.language;
  else if (sanoEnglishVoice(m, voice) && result.language === undefined && ["en", "en-us"].includes(englishPreference)) result.language = englishPreference;
  return result;
};
// The names that a line of a play can start with. Of two voices with the same name, one of the chosen voice's region goes first.
function names(m) {
  const all = new Map(), add = (name, x) => all.has(plain(name)) || all.set(plain(name), x), region = x => voiceName(x, false)[1];
  if (refRole(m)) for (const x of S.saved) add(x, x);
  for (const x of voices(m)) add(x, x);
  for (const near of [true, false]) for (const x of voices(m)) if ((region(x) === region(value(m, "voice"))) === near) add(voiceName(x)[0], x);
  return all;
}
const formats = m => m.outputs.formats.filter(f => f !== "pcm");
const formatOf = m => formats(m).includes(S.format) ? S.format : formats(m)[0];
function streamShown(m, lines) {
  if (m.params.diarizer && value(m, "diarizer")) return hearsLive(m); // a file waits for its speakers, the microphone does not
  return switchShown(m, tagOf(m.id), (lines ?? cast(box.value, names(m))).length ? "wav" : formatOf(m)); // a play is always WAV
}
// Whether "Play while it is made" is ticked for this model.
const streamOn = m => switchOn(m, value(m, "retry_badcase"), store.get("stream-" + m.id), S[m.kind].stream);
// Noise levels as they are typed, or with the brackets of the command line
const levels = text => String(text).split(/[\s,;\[\]،，、]+/).filter(Boolean).map(Number);
// What the user set, by parameter name. With `all`, the catalog defaults too, as `multimodal run` sends them.
function params(m, all) {
  const out = {};
  for (const [name, p] of Object.entries(m.params)) {
    if (!usesSetting(m, name) || ["sigmas", "boxes"].includes(name) && inCloud(m.id) && !cloudTakes(m, name)) continue; // Cloud goes by Steps
    if (m.kind in PICTURES && needs(m, name) || name === "language" && (speaks(m, value(m, "voice")) || catalogVoiceLanguage(m, value(m, "voice")))) continue;
    const v = isRefText(p) ? S.ref && S.refText : value(m, name);
    if (v === "" || v == null || v === false && !p.default || (!all && v === p.default && !(name === "timestamps" && v === "word"))) continue; // without word times asked for, the reply has none
    out[name] = p.type === "int" || p.type === "float" ? Number(v) : v;
  }
  if (out.boxes && !(out.boxes = sentBoxes(out.boxes)).length) delete out.boxes;
  if (out.sigmas && (out.sigmas = levels(out.sigmas)).length) delete out.steps; else delete out.sigmas; // as `multimodal run` sends them
  if (out.timesteps && (out.timesteps = levels(out.timesteps)).length) { delete out.steps; delete out.shift; } else delete out.timesteps;
  if (soundOnly(m)) out[SOUND_ONLY] = true;
  if (copied(m)) out.voice = copied(m); else if (refRole(m) && (S.ref || !builtIn(m, out.voice))) delete out.voice; // a recording takes its place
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
// hold in both: a quote is doubled, and control characters become spaces, because cmd would run the next line as a command
// and complete a file name at a tab. A leading "-" is quoted too: PowerShell splits a bare one at its dot.
const windows = () => navigator.userAgent.includes("Windows"), curl = () => windows() ? "curl.exe" : "curl"; // "curl" alone is something else in PowerShell 5.1
const quote = text => /^(?!-)[\w.:/+-]+$/.test(text) ? text
  : windows() ? `"${String(text).replace(/[\x00-\x1f\x7f]+/g, " ").replaceAll('"', '""')}"`
  : `'${String(text).replaceAll("'", "'\\''")}'`;
// The two still read some signs inside quotes differently, and Windows PowerShell 5.1 loses a quote inside an argument.
// Every PowerShell passes what follows "--%" on to cmd as it is, and cmd skips the "--%" itself, so this form holds in both.
// A "%" stands outside the quotes, so that no %NAME% is left, and a "\" is doubled before a quote. Curly quotes become
// straight ones: PowerShell counts them as quotes, and the classic console straightens them as it pastes.
function inShell(line) {
  if (!windows() || !/""|[`$\u201c\u201d\u201e]|\\"|%.*%/.test(line)) return line;
  return "cmd --% /c " + line.replace(/[\u201c\u201d\u201e]/g, '""').replaceAll("%", '"%"').replace(/\\+(?=")/g, "$&$&");
}
// A text that starts with "-" goes last, after "--": before it, multimodal would read it as an option. So does one that
// starts with a longer dash, because the classic console of Windows shortens it as it pastes.
const said = (text, options) => /^[-\u2013\u2014]/.test(text) ? [...options, "--", quote(text)] : [quote(text), ...options];
// JSON for a copied command. On Windows its escapes replace what a shell there reads in its own way.
function jsonText(data) {
  const json = JSON.stringify(data), escape = c => "\\u" + c.at(-1).charCodeAt().toString(16).padStart(4, "0");
  return windows() ? json.replace(/\\["\\]|[\x7f\u201c\u201d\u201e]/g, escape) : json;
}
const curlJson = (path, body, origin = location.origin, extra = "") =>
  `${curl()} ${origin}${path}${extra} -H "Content-Type: application/json" -d ${quote(jsonText(body))}`;
// Cloud has no command line: the curl command of its request, without the user's key.
function cloudCommand(take, m) {
  const auth = ' -H "Authorization: Bearer YOUR_KITTENML_KEY"';
  if (take.kind === "transcription") return [`${curl()} ${cloud.url}/v1/audio/transcriptions${auth}`, `-F model=${take.model}`, `-F file=@${quote(take.voice)}`,
    ...Object.entries(take.set).map(([name, v]) => `-F ${quote(`${m.params[name]?.server || name}=${v}`)}`)].join(" ");
  const inputs = Object.fromEntries(take.ref ? [[refRole(m), "..."]] : Object.keys(take.refs ?? {}).map(role => [role, "..."]));
  const speech = take.kind === "speech", [path, body] = cloudRequest(m, {prompt: take.text, params: take.set, inputs});
  return curlJson(path, {...body, ...speech && {response_format: take.format}, ...take.kind === "video" && {stream: true}}, cloud.url, auth) + (speech ? ` -o speech${take.part ?? ""}.${take.format}` : "");
}
function command(take, m) {
  if (take.cast) return take.cast.map(({voice, text}, i) => command({...take, cast: null, part: `-${i + 1}`, text, ...voice && {set: lineSet(m, take.set, voice, take.values?.language), ref: ""}}, m)).join("\n");
  return inShell(commandOf(take, m));
}
function commandOf(take, m) {
  if (take.cloud) return cloudCommand(take, m);
  if (take.kind === "transcription") return transcriptCommand(take, m, S.view);
  if (take.kind === "music") return musicCommand(take, m, S.view);
  if (take.kind in PICTURES) return pictureCommand(take, m, S.view);
  if (S.view === "Command") {
    const options = Object.entries(take.set).map(([name, v]) => name === "voice" ? `--voice ${quote(v)}` : m.params[name]?.flag ? `${m.params[name].flag} ${quote(v)}` : `--set ${name}=${quote(v)}`);
    if (take.ref) options.push(`--in ${refRole(m)}=${quote(take.ref)}`);
    if (sentDevice(take).device) options.push(`--device ${take.device}`);
    if (take.threads) options.push(`--threads ${take.threads}`);
    return ["multimodal run", take.key, ...said(take.text, [...options, "-o", `speech${take.part ?? ""}.${take.format}`])].join(" ");
  }
  const body = {model: take.key, ...sentDevice(take), input: take.text, response_format: take.format, ...fields(m, take.set)};
  if (take.ref) body.reference_audio_b64 = "...";
  return `${curlJson("/v1/audio/speech", body)} -o speech${take.part ?? ""}.${take.format}`;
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
function forgetUnsaved(take) {
  unsaved.delete(take.id);
  unsaved.delete(-take.id);
  unsaved.delete(`inputs:${take.id}`);
}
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
      if (result?.star && !t.star) stay.push(t); else { takes.delete(t.id); sounds.delete(t.id); sounds.delete(-t.id); }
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
  if (stored?.comparisonInputs) {
    const inputs = await Promise.all(stored.comparisonInputs.map(read));
    kept.comparisonInputs = inputs.every(Boolean) ? inputs : undefined;
  }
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
  const {comparisonInputs, ...visible} = kept;
  Object.assign(take, visible);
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
    takes.get(take.id).onsuccess = ({target: {result}}) => { if (result) takes.put({...result, ...kept, ...fields}); else note(t("This result is no longer stored in the browser.")); };
  });
}, () => note(t("The browser could not keep this change.")));
async function keep(take, sound, reply, inputs) { // `reply`: what a speaker model answered, whole. It stays on disk, under the negative of the id.
  const old = S.takes.filter(t => t.done && !t.star).slice(0, -KEEP);
  S.takes = S.takes.filter(t => !old.includes(t));
  for (const t of old) row(t)?.remove();
  try {
    await erase(old, (takes, sounds) => { sounds.put(sound, take.id); if (reply) sounds.put(reply, -take.id); takes.put(inputs ? {...take, comparisonInputs: inputs} : take); });
    tabs?.postMessage("results");
  } catch { unsaved.set(take.id, sound); if (reply) unsaved.set(-take.id, reply); if (inputs) unsaved.set(`inputs:${take.id}`, inputs); note(t("The browser could not keep this result. Save it if you need it.")); }
  finally { for (const t of old) if (!S.takes.includes(t)) forgetUnsaved(t); }
}
const soundOf = async take => take.lineEdit ? editableSound(take) : unsaved.get(take.id) ?? await records("readonly", (_, sounds) => sounds.get(take.id));
export const inputsOf = async take => unsaved.get(`inputs:${take.id}`) ?? (await records("readonly", takes => takes.get(take.id)))?.comparisonInputs;
export const replyOf = async take => unsaved.get(-take.id) ?? await records("readonly", (_, sounds) => sounds.get(-take.id));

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
  const request = take.kind === "transcription" ? (now.pending = {}) : null;
  const sound = await soundOf(take).catch(() => null);
  if (request && now.pending !== request) return false; // cleared or changed transcript while loading
  if (request) now.pending = null;
  if (now.take === take && !now.line) return true; // another call put it in meanwhile: loading it again would stop its start
  if (!sound) { missing(take, t("This sound is no longer in the browser.")); return false; }
  setSound(take, sound);
  return true;
}
async function play(take, at = 0, paused = false) {
  if (micOpen()) return note(t("Stop the recording first, then play it."));
  if (take.lineEdit && !take.cast.length) return;
  now.pending = null;
  endLive();
  quiet();
  if ((now.take !== take || now.line) && !await loadSound(take)) return; // a press reaches play() directly if it is loaded
  if (at !== audio.currentTime) audio.currentTime = at;
  if (paused) return mark(take);
  audio.play().catch(error => { if (error.name === "NotSupportedError") note(t("This browser cannot play {0}. Save the file instead.", take.format.toUpperCase())); });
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
  else note(t("It can play again when it is finished."));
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

const voiceOf = m => copied(m) || (refRole(m) && S.ref ? `Voice from ${S.ref.name}` : presetVoices(m).length && !refRole(m) || voices(m).length ? voiceName(value(m, "voice"))[0] : "");
const readers = (m, lines) => [...new Set(lines.map(({voice}) => !voice ? voiceOf(m) || m.name : voices(m).includes(voice) ? voiceName(voice)[0] : voice))].join(", ");
const nextSpeechTakeId = () => Math.max(Date.now(), (S.takes.at(-1)?.id ?? 0) + 1);
function speechTake(m, key, text, lines, format) {
  const role = refRole(m), voice = lines.length ? readers(m, lines) : voiceOf(m), first = lines[0]?.voice || !(role && S.ref) && m.params.voice && value(m, "voice");
  const tone = (hasVoice(m, first) ? voices(m).indexOf(partsOf(first)[0]) : letters(lines[0]?.voice || copied(m) || (role && S.ref ? S.ref.name : m.id))) % TONES;
  return {
    kind: "speech", tone,
    text, key, model: m.id, ...placed(m, params(m)), voice,
    values: {...S.values[m.id], ...role && !voices(m).includes(S.values[m.id]?.voice) && {voice: copied(m) || undefined}},
    ref: role && S.ref ? S.ref.name : "", format, rate: m.outputs.sample_rate,
    seconds: 0, bars: [], done: false, ...lines.length && {cast: lines},
  };
}
// What a result remembers of where it was made: the hardware here, or Cloud and only the settings it takes.
export {threadCount}; // for voices.js
// Where a job goes is settled when the user starts it: a caller that waits for something first says it in `there`.
export const placed = (m, set, there = inCloud(m.id)) => there
  ? {cloud: true, name: m.name + " (Cloud)", set: cloudSet(m, set)}
  : {name: m.name, set, ...deviceField(m.id), ...encoderField(m.id), ...offloadField(m.id), ...threadField(m.id)};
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
  const prompt = line.text, sent = line.voice ? {...body, prompt, params: lineSet(m, body.params, line.voice, take?.values?.language), inputs: undefined} : {...body, prompt};
  if (!body.cloud) return api("/v1/generate", {body: sent, signal});
  const [path, there] = cloudRequest(m, sent);
  return cloudFetch(path, {body: there, signal, take});
}
// The text stays after Generate, selected: typing replaces it. On a touch screen a selection would raise the keyboard.
export const keepText = () => { if (matchMedia("(pointer:fine)").matches) box.select(); };
const speechQueue = [];
let speechQueueId = 0;
// The saved voices that a text is read with
const savedVoices = (m, lines, chosen) => refRole(m) ? [...new Set((lines.length ? lines.map(line => line.voice || chosen) : [chosen])
  .filter(voice => voice && !builtIn(m, voice)))] : [];

function speak(replay, borrowed) { // borrowed: a sample of the page's own, never put into the script box
  const text = replay ?? box.value.trim();
  const at = S.speech, m = S.manifests[at.model];
  if (!m) return;
  if (micOpen()) return note(t("Stop the recording first."));
  const key = keyOf(m.id), role = refRole(m), lines = cast(text, names(m)), format = lines.length ? "wav" : formatOf(m);
  if (!text) return box.focus();
  at.problem = copyProblem(m, lines);
  if (at.problem) return drawDock();
  const sanoPlan = m.id === "sano" && !inCloud(m.id) ? sanoSpeechPlan(sanoInventory ?? [], sanoChosen(), lines, sanoDevice()) : null;
  if (sanoPlan?.error) { at.problem = sanoSpeechProblem(sanoPlan); return drawDock(); }
  const tag = tagOf(m.id), options = speechOptions(m, tag, sanoPlan?.mixed ? false : streamOn(m), format);
  const take = speechTake(m, key, text, lines, format);
  if (sanoPlan) take.rate = sanoPlan.rate;
  const usesReference = !!role && !!S.ref && (!lines.length || lines.some(line => !line.voice));
  if (!usesReference) {
    take.ref = "";
    take.set = withoutReference(m, take.set);
    take.values = withoutReference(m, take.values);
  }
  const body = take.cloud ? {cloud: true, params: {...params(m), ...options}} : {model: key, ...sentDevice(take), params: {...params(m, true), ...options}};
  if (!usesReference) body.params = withoutReference(m, body.params);
  const saved = savedVoices(m, lines, body.params.voice);
  const item = {id: ++speechQueueId, m, take, body, borrowed, lines, saved, ...sanoPlan && {sanoVoice: sanoChosen(), sanoDevice: sanoDevice()}, voiceTokens: captureVoiceTokens(saved), stream: options.stream, watch: watching(m, tag, streamOn(m)), reference: usesReference ? S.ref : null, ...usesReference && {referenceText: S.refText}};
  if (replay === undefined) keepText();
  if (!at.job) return runSpeech(item, true);
  speechQueue.push(item);
  drawSpeechQueue();
  drawDock();
  note(t("Speech queued."));
}

async function checkSavedVoices(m, voices, signal) {
  if (!voices.length) return;
  const reply = await api("/v1/audio/voices?model=" + encodeURIComponent(m.id), {signal});
  const available = (await reply.json()).voices;
  const missing = voices.find(voice => !available.some(saved => saved.saved && saved.id === voice));
  if (missing) throw Error(t("The voice {0} was deleted.", missing));
  await checkVoiceWords(m, voices, signal);
}
async function checkVoiceWords(m, voices, signal) {
  for (const voice of needsWords(m) ? voices : []) {
    // A server that does not show its voices can still speak with them.
    const {text} = await api("/v1/audio/voices/" + encodeURIComponent(voice), {signal}).then(reply => reply.json()).catch(() => ({}));
    if (text?.trim() === "") throw {message: t("The voice {0} was saved without its words.", voice), hint: t("This model needs them. Save the voice again, with the words spoken in it.")};
  }
}

async function runSpeech(item, foreground = false) {
  const {m, lines, stream, reference, referenceText} = item, at = S.speech;
  const take = {...item.take, id: nextSpeechTakeId(), set: {...item.take.set}, values: {...item.take.values}};
  const body = {...item.body}, watch = foreground && item.watch;
  const {rate, text} = take, stop = new AbortController(), began = performance.now();
  const meter = meterOf(rate, 50), parts = [], piecewise = stream || lines.length > 0;
  at.job = {stop, began, take, doing: t("Making speech")};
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
    if (parts.length === 1) { select(take); renderSpeechProgress(); } else if (S.on === take.id) wave(take);
  };
  try {
    if (foreground) {
      hush();
      openLive(rate); // create the audio context while the user's gesture is still active
      if (piecewise && watch) { live.take = take; live.next = 0; }
    }
    if (item.sanoVoice) {
      const plan = await checkSanoSpeech(item.sanoVoice, lines, item.sanoDevice, rate, stop.signal);
      if (plan.mixed && stream) throw sanoSpeechProblem({error: "rate", voice: item.sanoVoice});
    }
    if (foreground) {
      await checkVoiceWords(m, item.saved, stop.signal);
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
      if (!stream) { mix.hear((await decode(await partOf(response, response.blob()), rate)).pcm); continue; }
      let odd = new Uint8Array(0);
      for (const reader = response.body.getReader();;) {
        const {value: bytes, done} = await partOf(response, reader.read());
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
      const response = await request({text});
      sound = await partOf(response, response.blob());
      try {
        const heard = await new OfflineAudioContext(1, 1, rate).decodeAudioData(await sound.arrayBuffer());
        meter.every = Math.round(heard.sampleRate / 50);
        measure(meter, heard.getChannelData(0));
        take.seconds = heard.duration;
        take.bars = squeeze(meter.heights);
      } catch { take.bars = [0]; } // a file type this browser cannot open can still be saved
    }
    if (!sound.size || piecewise && !meter.count) throw {message: t("The model returned no sound."), hint: t("Try a longer text.")};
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
    if (foreground && !item.borrowed) giveBack("speech", text);
    if (!stop.signal.aborted && error.name !== "AbortError") {
      const failure = error.message ? error : {message: String(error), hint: ""};
      if (foreground && (item.borrowed || holds("speech") === text)) at.problem = failure;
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

async function makeLine(m, body, line, rate, signal, take) {
  const response = await requestSpeech(m, body, line, signal, take);
  return clipPCM((await decode(await partOf(response, response.blob()), rate)).pcm, rate);
}

async function lineTakeFields(result, rate, parts) {
  const meter = meterOf(rate, 50), chunk = 262144;
  for (let at = 44; at < result.sound.size; at += chunk) {
    const pcm = new Int16Array(await result.sound.slice(at, at + chunk).arrayBuffer());
    if (parts) {
      if (pcm.byteLength !== Math.min(chunk, result.sound.size - at)) throw Error(t("Could not read the whole recording."));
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
  if (micOpen()) return note(t("Stop the recording first."));
  const {lines, tail} = previous ?? editableLines(text, names(m)), reference = S.ref, referenceText = S.refText;
  if (lines.length < (previous ? 1 : 2)) return note(t("Write at least two spoken lines."));
  const missing = copyProblem(m, lines);
  if (missing) { at.problem = missing; return drawDock(); }
  const sanoPlan = m.id === "sano" ? sanoSpeechPlan(sanoInventory ?? [], sanoChosen(), lines, sanoDevice()) : null;
  if (sanoPlan?.error) { at.problem = sanoSpeechProblem(sanoPlan); return drawDock(); }
  const take = speechTake(m, keyOf(m.id), text, lines, "wav"), all = params(m, true);
  if (sanoPlan) take.rate = sanoPlan.rate;
  take.id = nextSpeechTakeId();
  if (lines.every(line => line.voice)) take.ref = "";
  take.lineEdit = {revision: 0, tail, params: all, reference: !!take.ref, defaultVoice: voiceOf(m) || m.name};
  const stop = new AbortController(), began = performance.now(), clips = new Map();
  at.problem = null;
  at.job = {stop, began, take, doing: t("Making line {0}", 1)};
  S.takes.push(take);
  if (take.ref) reference.takes.push(take);
  hush();
  addTake(take);
  drawDock();
  isCold(at.job);
  try {
    if (sanoPlan) await checkSanoSpeech(sanoChosen(), lines, sanoDevice(), take.rate, stop.signal);
    await checkVoiceWords(m, savedVoices(m, lines, all.voice), stop.signal);
    const inputs = take.ref ? await speechInputs(m, reference, referenceText) : undefined;
    const body = {model: take.key, ...sentDevice(take), params: {...all, response_format: "wav"}, inputs};
    for (const [index, line] of lines.entries()) {
      at.job.doing = t("Making line {0} of {1}", index + 1, lines.length);
      clips.set(line.id, await makeLine(m, body, line, take.rate, stop.signal, take));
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
    if (error.name !== "AbortError") {
      const failure = {message: error.message || String(error), hint: error.hint || ""};
      // Lines cannot be run again from the queue, so that row only keeps the words and what went wrong.
      if (holds("speech") === text) at.problem = failure;
      else { speechQueue.push({id: ++speechQueueId, take, error: failure, once: true}); drawSpeechQueue(); }
    }
  } finally {
    finishSpeech();
  }
}

const isCold = job => job.take.cloud || api("/v1/models/loaded").then(r => r.json()).then(({data}) => {
  const {key, model} = job.take, m = S.models.get(model);
  if (!m) return;
  const place = sentDevice(job.take).device ?? placeOf(m, m.precisions.find(p => `${m.id}:${p.id}` === key) ?? m);
  const held = data.find(x => x.id === key && x.device === place && x.offload === job.take.offload && x.threads === job.take.threads);
  if (!["loading", "busy"].includes(held?.state)) job.cold = held?.state !== "idle"; // else it is for another request, and nobody says when this one starts
}, () => {});
// The live list says when the load has ended. Until it has the model, the answer above stands.
function isLoading({take, cold}) {
  if (take.cloud) return false;
  const model = S.models.get(take.model);
  const device = sentDevice(take).device ?? model?.precisions?.find(p => `${take.model}:${p.id}` === take.key)?.device ?? model?.device;
  const loaded = S.loaded?.models?.find(m => m.id === take.key && m.device === device && m.offload === take.offload && m.threads === take.threads);
  return loaded ? loaded.state === "loading" : cold;
}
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
// Keep generated reference labels in the saved recording unchanged when the language changes.
const readerLabel = (take, voice) => take.ref && voice === `Voice from ${take.ref}` ? t("Voice from {0}", take.ref) : voice;
const lineButton = (line, action) => `speech-line-${line.id}-${action}`;
const revealLineFocus = control => control.scrollIntoView({block: "nearest", inline: "nearest"});
async function editableSound(take) {
  if (unsaved.has(take.id)) return unsaved.get(take.id);
  let revision;
  const sound = await records("readonly", (takes, sounds) => {
    takes.get(take.id).onsuccess = ({target: {result}}) => { revision = result?.lineEdit?.revision; };
    return sounds.get(take.id);
  });
  if (!sound || revision !== take.lineEdit.revision) throw Error(t("This recording changed in another tab. Open it again after reloading the page."));
  return sound;
}

async function playEditableLine(take, line) {
  if (micOpen()) return note(t("Stop the recording first, then play it."));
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
    if (now.pending === request) note(error.name === "NotAllowedError" ? t("Press Play again to hear this line.") : error.message);
  } finally {
    if (now.pending === request) now.pending = null;
  }
}

async function remakeLine(take, line, signal) {
  const m = await manifest(take.model);
  if (!line.voice && take.ref && !sameSound(take)) throw Error(lostSound(take));
  const voice = line.voice || take.set.voice || take.lineEdit.params.voice;
  const routing = sentDevice(take);
  if (m.id === "sano") await checkSanoSpeech(voice, [], routing.device ?? "", null, signal);
  const copies = voice && refRole(m) && !builtIn(m, voice);
  if (copies) await checkSavedVoices(m, [voice], signal);
  let set = take.lineEdit.params;
  if (take.lineEdit.reference && !take.ref && take.set.voice) set = lineSet(m, set, take.set.voice);
  const inputs = !line.voice && take.ref ? await speechInputs(m, S.ref, S.refText) : undefined;
  const body = {model: copies || inputs ? copyKey(m, take.key) : take.key, ...routing, params: {...set, response_format: "wav"}, inputs};
  return makeLine(m, body, line, take.rate, signal, take);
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
    if (!saved) throw Error(t("This recording changed in another tab. Reload to edit it again."));
  }
  Object.assign(take, fields);
  if (now.take === take) setSound(null, null);
  drawTake(take);
  if (current() === take) drawPlayer();
}

function openLineEditor(take, line, ordinal) {
  closeMenu();
  lineDraft = {take, id: line.id};
  $("#speech-line-editor-title").textContent = t("Edit line {0}", ordinal);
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
  if (redo) at.job = {stop, began: performance.now(), take, doing: t("Redoing line {0}", ordinal)};
  drawLines(take);
  drawDock();
  try {
    const sound = await editableSound(take);
    const result = await editLine(take.rate, take.cast, take.lineEdit.tail, sound, id, action, item => remakeLine(take, item, stop.signal), text);
    if (!result) return;
    await storeLineEdit(take, result, stop.signal);
    if (redo) note(t("Line {0} is ready.", ordinal));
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
  status.textContent = redoing ? S.speech.job.doing : take.cast.length ? "" : t("No lines in this recording.");
  list.innerHTML = take.cast.map((line, i) => {
    const ordinal = i + 1, reader = speechLineVoice(take, line);
    const button = (action, label, description, edge = false) => {
      const waiting = action !== "play" && (busy || (action === "redo" || action === "edit") && S.speech.job);
      const disabled = edge ? "disabled" : waiting ? 'aria-disabled="true"' : "";
      const editor = action === "edit" ? 'aria-haspopup="dialog"' : "";
      return `<button type="button" class="chip" id="${lineButton(line, action)}" data-line-action="${action}" data-line-id="${line.id}" aria-label="${esc(description)}" ${editor} ${disabled}>${label}</button>`;
    };
    const controls = button("play", t("Play"), t("Play line {0}", ordinal)) + button("redo", t("Redo"), t("Redo line {0}", ordinal))
      + button("edit", t("Edit text"), t("Edit text line {0}", ordinal)) + button("up", t("Move up"), t("Move up line {0}", ordinal), !i)
      + button("down", t("Move down"), t("Move down line {0}", ordinal), i === take.cast.length - 1) + button("remove", t("Remove"), t("Remove line {0}", ordinal));
    return `<li><div class="speech-line"><span class="dim">${ordinal}. ${esc(line.voice ? reader : readerLabel(take, reader))}</span>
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
    const playing = now.take === take && now.line?.id === line.id && !audio.paused;
    button.textContent = playing ? t("Pause") : t("Play");
    button.setAttribute("aria-label", playing ? t("Pause line {0}", index + 1) : t("Play line {0}", index + 1));
  }
}

// Results: a list, and one player for the chosen one
const clock = s => `${s < 3600 ? "" : Math.floor(s / 3600) + ":"}${String(Math.floor(s / 60) % 60).padStart(s < 3600 ? 1 : 2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const path = bars => bars.map((v, i) => { const h = Math.max(.5, Math.min(1, v * 1.25) * 18); return `M${i * 4 + 2} ${20 - h}V${20 + h}`; }).join("");
const secs = ms => t("{0} s", (ms / 1000).toFixed(ms < 10 ? 3 : ms < 1000 ? 2 : 1)); // a fast model is not "0.0 s"
const facts = take => [take.first && t("first sound {0}", secs(take.first)), take.took && t("made in {0}", secs(take.took))].filter(Boolean).join(", ");
const who = take => [readerLabel(take, take.voice), take.name].filter(Boolean).join(", ");
const row = take => document.getElementById("t-" + take.id);
const current = () => S.takes.find(t => t.id === S.on);
const face = take => take.bars.length ? icon(playing(take) ? "pause" : "play") : glyph(who(take));
const emptyLines = take => take.lineEdit && !take.cast.length;
const takeHTML = take => `<button type="button" class="round" data-tool="play" aria-label="${t("Play")}" ${take.bars.length && !emptyLines(take) ? "" : "disabled"}>${face(take)}</button><button type="button" class="pick" data-tool="select"><span${vietnamese(take.text)}>${emptyLines(take) ? t("Empty recording") : esc(take.text)}</span><small${vietnamese(who(take))}>${star(take)}${esc(who(take))}</small></button><time>${take.done ? clock(take.seconds) : ""}</time>`;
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
    const day = ago === 0 ? t("Today") : ago === 1 ? t("Yesterday") : new Date(at).toLocaleDateString(document.documentElement.lang === "en" ? [] : document.documentElement.lang || [], {dateStyle: "long"});
    li.dataset.day = day === last ? "" : day;
    last = day;
  }
}
// Speech and music share the list, which shows one of them.
const otherList = take => (take.kind === "music") !== (S.kind === "music");
function addTake(take, reveal = true) {
  if (otherList(take)) return;
  $("#takes").prepend(element(take));
  dayNames();
  drawEmpty();
  tick();
}
function drawTakes() {
  const all = listed(S.kind === "music" ? "music" : "speech"), shown = all.slice(0, S.shown);
  $("#takes").replaceChildren(...shown.map(element));
  dayNames();
  $("#earlier").hidden = shown.length === all.length;
  drawEmpty();
}
// The model on the Images screen takes no words: the text box is away, and its pictures are what it works on.
const bare = () => S.kind === "image" && cutsOut(S.manifests[S.model]);
function drawEmpty() {
  $("#empty").hidden = S.takes.some(t => screenOf(t) === S.screen);
  $("#results").hidden = S.kind in PICTURES && !$("#empty").hidden;
  showTools();
  $("#empty h2").textContent = bare() ? t("Add a picture and see it without its background") : PICTURES[S.kind] ?? (S.kind === "speech" ? t("Type something and hear it") : S.kind === "music" ? t("Describe a song and hear it") : t("Drop a recording and read it"));
  $("#empty p").textContent = inCloud(S.model) ? t("It runs in KittenML Cloud.") : t("Everything runs on this computer.");
}
const holds = kind => ((S.typing === kind ? box.value : S[kind].text) ?? "").trim(); // what is in a screen's box
// The words of something that failed or was cancelled go back, if nothing new was typed: the box is empty, or holds
// only words that were sent.
function giveBack(kind, text, sent = []) {
  if (holds(kind) && !sent.includes(holds(kind))) return;
  if (S.typing !== kind) S[kind].text = text;
  else { box.value = text; grow(); }
}
function drop(take) {
  forgetUnsaved(take);
  S.takes = S.takes.filter(t => t !== take);
  row(take)?.remove();
  dayNames();
  const at = screenOf(take);
  if (S[at].on === take.id) select(S.takes.findLast(t => screenOf(t) === at), at);
  drawEmpty();
}
function select(take, kind = take ? screenOf(take) : S.screen, fresh) {
  if (kind === "transcription" && take?.id !== S.transcription.on) S.transcription.retry = null;
  S[kind].on = take?.id;
  if (kind !== S.screen) return;
  if (lineEditor.open && lineDraft?.take !== take) lineEditor.close();
  now.pending = null;
  S.asking = S.editing = null;
  for (const el of $$("[aria-current=true]")) el.removeAttribute("aria-current");
  if (take) { row(take)?.setAttribute("aria-current", "true"); if (kind === "speech" || kind === "music") drawTake(take); }
  drawEmpty();
  if (kind === "transcription") drawPaper(); else if (kind in PICTURES) drawStage(fresh); else if (kind === "music") drawSong(take);
  drawLines(take);
  drawPlayer();
}
const tool = (name, text, more = "") => `<button type="button" id="tool-${name}" data-tool="${name}" title="${esc(text)}" aria-label="${esc(text)}" ${more}>${icon(name)}</button>`;
function drawPlayer() {
  const take = current(), el = $("#player");
  const seen = take?.kind in PICTURES;
  const beside = S.page === "models"; // there it only shows a sound that goes on; a picture's bar is its own screen's
  el.hidden = !(seen || take?.bars.length) || take.kind !== "speech" && !take.done || beside && !underWay(take);
  el.classList.toggle("seen", seen);
  if (el.hidden) return;
  const menuOf = kind => `data-menu="${kind}" aria-haspopup="dialog" aria-expanded="${S.menu === kind}"`;
  el.dataset.tone = take.tone;
  const noLines = emptyLines(take) ? "disabled" : "";
  const line = `<svg viewBox="0 0 ${(take.done ? take.bars.length : BARS) * 4} 40" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke" d="${path(take.bars)}"/></svg>`;
  swap(el, (seen ? `<b>${esc(take.text)}</b>` : `<button type="button" class="round" id="tool-play" data-tool="play" ${noLines}></button><div class="wave" id="seek" role="slider" tabindex="${noLines ? -1 : 0}" aria-label="${t("Position")}" aria-valuemin="0" aria-valuemax="${take.seconds.toFixed(1)}">${line}${line}</div><time></time>${take.done ? `<select id="speed" aria-label="${t("Playback speed")}" title="${t("Playback speed")}">${SPEEDS.map(speed => `<option value="${speed}"${speed === audio.defaultPlaybackRate ? " selected" : ""}>${speed}×</option>`).join("")}</select>` : "<span></span>"}`)
    + (seen ? "" : `<label class="volume">${t("Volume")} <input id="volume" type="range" min="0" max="100" value="${Math.round(volume * 100)}" aria-label="${nativeVolume ? t("Playback volume") : t("Live playback volume; use device controls for saved sound")}">${nativeVolume ? "" : `<span>${t("Use device controls for saved sound")}</span>`}</label>`)
    + (beside ? `<div class="tools">${tool("close", t("Close"))}</div>` : !take.done ? `<div class="tools"></div>` : S.asking === take.id ? `<div class="tools"><span>${t("Delete it?")}</span><button type="button" class="chip danger" data-tool="delete">${t("Delete")}</button><button type="button" class="chip" id="tool-keep" data-tool="keep">${t("Keep")}</button></div>`
      : `<div class="tools">${seen ? pictureTools(take) : take.kind === "speech" ? tool("again", t("Say it again"), noLines) + tool("edit", t("Edit the text"), noLines) + tool("save", t("Save {0}", take.format.toUpperCase()), noLines) + (keepable(take) ? `<button type="button" class="chip" id="tool-voice" data-tool="voice">${t("Keep this voice")}</button>` : "")
        : take.kind === "music" ? tool("again", t("Make it again")) + tool("edit", t("Edit the description and lyrics")) + tool("save", t("Save {0}", "WAV"))
        : tool("again", t("Transcribe again")) + (take.lines.length ? (take.compared ? "" : tool("edit", t("Correct the text"), `aria-pressed="${S.editing === take.id}"`)) + tool("copy", t("Copy the text")) : "") + tool("save", t("Save"), menuOf("save"))}${tool("star", take.star ? t("Remove from favourites") : t("Keep in favourites"), `aria-pressed="${!!take.star}"`)}${tool("code", t("Command and API request"), menuOf("code"))}${tool("bin", t("Delete"))}</div>`)
    + `<p${vietnamese(who(take))}>${seen ? esc(pictureFacts(take)) : `${esc(who(take))}<span>${facts(take) && ", " + facts(take)}</span>`}</p>`);
  if (!seen) mark(take);
}
const underWay = take => live.take === take || now.take === take && !audio.ended && (!audio.paused || audio.currentTime > 0); // or stopped in the middle
function mark(take) { // the parts that change when it starts or stops
  const small = row(take)?.querySelector(".round");
  if (small) { small.innerHTML = face(take); small.setAttribute("aria-label", playing(take) ? t("Pause") : t("Play")); }
  if (S.on === take.id && S.page === "models" && $("#player").hidden === underWay(take)) drawPlayer();
  else if (S.on === take.id && !$("#player").hidden) { const big = $("#tool-play"); big.innerHTML = face(take); big.setAttribute("aria-label", playing(take) ? t("Pause") : t("Play")); place(take); }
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
  const {job} = S, wait = job?.take.kind === "transcription" && $("#status");
  if (wait) { const text = `${isLoading(job) ? t("Loading the model") : t(job.doing)}, ${clock((performance.now() - job.began) / 1000)}`; if (wait.textContent !== text) wait.textContent = text; }
  const take = live.take ?? now.take;
  if (take) place(take);
  if (wait || take && playing(take)) tick();
}

// The box
const box = $("#text");
let clearedScript = ""; // Undo stays available until the next edit or a change of screen.
function drawScript(m) {
  if (box.value || S.kind !== "speech") clearedScript = "";
  drawUndoOpen(box.value);
  if (S.kind !== "speech") return;
  let count = 0;
  for (const _ of box.value) ++count; // Count a surrogate pair once.
  $("#script-count").textContent = count === 1 ? t("1 character") : t("{0} characters", count);
  $("#script-clear").textContent = clearedScript ? t("Undo clear") : t("Clear");
  $("#script-clear").disabled = !count && !clearedScript;
  $("#script-pause").hidden = !m || inCloud(m.id);
  $("#script-pause").disabled = !box.value.trim();
}
// The directions that a model takes in its text: [an emotion], <a sound> and emphasis. A click adds one. Another word in the same brackets may be spoken.
const EMPHASIS = "(((word)))";
const unknownTags = (tags, text) => [...new Set(text.match(/\[[a-z][a-z -]*\]|<[a-z]+>/gi))].filter(tag => !tags.includes(tag.toLowerCase()));
function drawTags(m) {
  const menu = $("#tags"), note = $("#unknown-tags"), tags = m && !inCloud(m.id) && m.text_tags || [];
  menu.hidden = !tags.length;
  if (tags.length && menu.dataset.model !== m.id) {
    menu.dataset.model = m.id;
    $(".chips", menu).innerHTML = tags.map(tag => {
      const word = tag === EMPHASIS ? "emphasis" : tag.slice(1, -1), meaning = t(word);
      return `<button type="button" class="chip" data-tag="${esc(tag)}"><bdi>${esc(tag)}</bdi>${tag.includes(meaning) ? "" : `<small>${esc(meaning)}</small>`}</button>`;
    }).join("");
  }
  const unknown = tags.length ? unknownTags(tags, box.value) : [];
  const known = m && names(m), nobody = known?.size > 1 ? strangers(box.value, known) : [], some = nobody.slice(0, 3).join(", ") + (nobody.length > 3 ? ", …" : "");
  note.textContent = [unknown.length && t("{0} has no tag {1} and may read it aloud.", m.name, unknown.join(", ")),
    nobody.length && t("{0} has no voice named {1}. The name is read aloud.", m.name, some)].filter(Boolean).join(" ");
  note.hidden = !note.textContent;
}
$("#script-clear").addEventListener("click", () => {
  if (S.kind !== "speech") return;
  [box.value, clearedScript] = [clearedScript, box.value];
  grow();
  box.focus();
});
// Through the browser's own editing, so that its Undo takes the change back.
export function insert(words, from, to, cursor = from + words.length) {
  box.focus();
  box.setSelectionRange(from, to);
  if (!document.execCommand("insertText", false, words)) box.setRangeText(words, from, to, "end");
  box.setSelectionRange(cursor, cursor);
  grow();
}
function addMark(mark, inside) { // the cursor goes behind it, or to a place inside
  const at = box.selectionEnd; // Keep selected words, putting the mark after them.
  const before = at && !/\s/.test(box.value[at - 1]) ? " " : "";
  const after = at < box.value.length && /\s/.test(box.value[at]) ? "" : " ";
  insert(before + mark + after, at, at, inside && at + before.length + inside);
}
$("#script-pause").addEventListener("click", () => { if (S.kind === "speech" && !inCloud(S.model)) addMark("[pause:1s]"); });
$("#tags").addEventListener("click", event => {
  const tag = event.target.closest("[data-tag]")?.dataset.tag, m = S.manifests[S.model];
  if (!tag) return;
  const {value, selectionStart, selectionEnd} = box;
  if (tag === EMPHASIS) {
    const words = value.slice(selectionStart, selectionEnd).trim(), at = value.indexOf(words, selectionStart), end = at + words.length;
    if (value.slice(0, at).endsWith("(((") && value.startsWith(")))", end)) return box.focus(); // has it already
    return /^[^()\n]{1,80}$/.test(words) ? insert(`(((${words})))`, at, end) : addMark("((()))", 3);
  }
  if (!tag.startsWith("[")) return addMark(tag); // a sound goes where the cursor is
  const {from, to, words} = placeEmotion(value, selectionStart, tag, m.text_tags.filter(x => x.startsWith("[")), names(m));
  insert(words, from, to, from + words.length + Math.max(0, selectionEnd - to));
});
function grow() {
  box.style.flex = "none"; box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 320) + "px"; box.style.flex = ""; // measured unstretched
  drawCast();
  const generate = $("#after-download");
  if (generate) generate.hidden = !asked();
}
const chip = (menu, inner, text) => `<button type="button" class="chip" id="c-${menu}" data-menu="${menu}" aria-haspopup="dialog" aria-expanded="${S.menu === menu}" ${text ? `aria-label="${text}" title="${text}"` : ""}>${inner}</button>`;
// Keep the phase near Generate, even if a search hides the running take in History.
let speechProgressTimer, progressJob;
function renderSpeechProgress() {
  const kind = S.kind === "music" ? "music" : "speech";
  const panel = $("#speech-progress"), visible = S.page === (kind === "music" ? "music" : "create") && S.kind === kind;
  const job = S[kind].job, previous = progressJob;
  clearTimeout(speechProgressTimer);
  // A line redo has its own live status next to the line.
  progressJob = visible && job && !lineChanges.has(job.take.id) ? job : null;
  if (visible && previous && previous !== job && previous.take.kind === kind) {
    if (!previous.take.done && previous.stop.signal.aborted) note(kind === "music" ? t("Music stopped.") : t("Speech stopped."));
    else if (previous.take.done && S.on !== previous.take.id && S.takes.includes(previous.take)) note(kind === "music" ? t("Music ready in History.") : t("Speech ready in History."));
  }
  panel.hidden = !progressJob;
  if (!progressJob) {
    if (panel.firstElementChild.textContent) panel.firstElementChild.textContent = "";
    return;
  }

  const {take, began, stop} = job;
  const loading = !take.seconds && isLoading(job);
  const streaming = live.take === take && take.first != null;
  const phase = stop.signal.aborted ? t("Stopping") : take.done ? t("Finishing")
    : streaming ? !playing(take) ? t("Playback paused") : live.nodes.size ? t("Playing live") : t("Buffering audio")
    : loading ? t("Loading the model") : job.doing;
  const waiting = kind === "speech" ? speechQueue.filter(item => !item.error).length : 0;
  const detail = [take.name, !streaming && take.seconds > 0 && t("{0} of audio generated", secs(take.seconds * 1000)),
    waiting && t("{0} queued", waiting)].filter(Boolean).join(" · ");
  // Only the phase is live. Keep the clock out of screen reader announcements.
  const [status, info, time] = panel.children, elapsed = clock((performance.now() - began) / 1000);
  if (status.textContent !== phase) status.textContent = phase;
  if (info.textContent !== detail) info.textContent = detail;
  if (time.textContent !== elapsed) time.textContent = elapsed;
  speechProgressTimer = setTimeout(renderSpeechProgress, 250);
}

function drawSpeechQueue() {
  renderSpeechProgress();
  const panel = $("#speech-queue"), list = $("ol", panel), focus = document.activeElement;
  const row = list.contains(focus) && focus.closest("li");
  const nearby = row && (row.nextElementSibling ?? row.previousElementSibling)?.id;
  panel.hidden = speechQueue.length === 0;
  list.innerHTML = speechQueue.map(({id, take, error, once}) => {
    const button = (action, label) => `<button type="button" class="chip" id="speech-queue-${id}-${action}" data-queue-action="${action}" data-queue-id="${id}" aria-describedby="speech-queue-${id}-prompt">${label}</button>`;
    return `<li id="speech-queue-${id}"><p class="dim">${error ? t("Failed") : t("Waiting")} · ${esc(take.name)}${take.voice ? " · " + esc(readerLabel(take, take.voice)) : ""}</p>
      <p id="speech-queue-${id}-prompt"${vietnamese(take.text)}>${esc(take.text)}</p>${error ? problem(error) : ""}
      <div class="chips">${error ? (once ? "" : button("retry", t("Retry"))) + button("dismiss", t("Dismiss")) : button("cancel", t("Cancel"))}</div></li>`;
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
  if (!kind || kind === "speech") {
    const held = [S.speech.job, ...speechQueue].filter(item => item?.take.cloud);
    const words = held.map(item => item.take.text);
    if (held.length) giveBack("speech", words.join("\n\n"), words);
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

// A Cloud result is run again from a screen that says so: nothing goes to Cloud from one that says "Runs here".
export function moveToCloud(take) {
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

function showRecording() {
  $("#recording").hidden = S.page === "transcribe" || S.transcription.job?.doing !== "Listening";
}

// Everything that a press of Generate would ask for, to tell a second Enter from a new request.
const numbers = new WeakMap();
const numberOf = thing => thing && (numbers.get(thing) ?? numbers.set(thing, Math.random()).get(thing));
const draft = () => JSON.stringify([S.kind, S.model, box.value.trim(), S.values[S.model], S.picked[S.model], S.runOn[S.model], S[S.kind]?.cloud,
  S.format, numberOf(S.ref), S.refText, Object.values(S[S.kind]?.refs ?? {}).flat().map(numberOf)]);
let sent = "";
// Whether there is something to work on: a prompt, or the files of an upscaler or of a model that takes no words.
const asked = () => S.kind === "upscale" || bare() ? !!S[S.kind].refs.image?.length : !!box.value.trim();
function drawDock() {
  renderSpeechProgress();
  if (S.transcription.opening && !S.transcription.opening.wanted()) {
    cancelOpening();
    if (S.kind === "transcription") drawDrop();
  }
  showRecording();
  drawTarget();
  drawChosen();
  const m = S.manifests[S.model], bar = $("#bar"), key = m && jobOf(m.id), job = m?.id === "sano" && (S.sanoPullDevices[key] ?? "") !== (S.runOn.sano ?? "") ? null : S.pulls[key];
  drawLineMode(m);
  drawDesign(m);
  const invite = !S.computer || S.computer.cloud || cloud.url || S.speech.job || S.transcription.job || picturesBusy() || active(job) ? "" :
    `<button type="button" class="chip" id="cloud-invite" aria-haspopup="dialog" aria-label="${t("Request Cloud access")}" title="${t("Request Cloud access")}">${icon("cloud")}<span>${t("Cloud access")}</span></button>`;
  if (!m) { swap(bar, invite); $("#alert").innerHTML = S.problem ? problem(S.problem) : ""; return; }
  const p = precisionOf(m.id), remote = inCloud(m.id), focus = document.activeElement;
  const sanoRow = m.id === "sano" && !remote ? sanoVoice(sanoInventory ?? [], sanoChosen()) : null;
  const sanoBlocked = m.id === "sano" && !remote && (!sanoRow || sanoRow.status !== "available" || !sanoSupports(sanoRow, sanoDevice()));
  const media = S.kind in PICTURES;
  $("#upscale-add").hidden = !(S.kind === "image" || S.kind === "video") || !list("upscale").length;
  $("#cutout-add").hidden = S.kind !== "image" || !remover() || bare();
  $("#upscale-back").hidden = !(S.kind === "upscale" && list(S.screen).length || bare() && writer());
  $("#upscale-back").href = "#" + S.page;
  const model = S.models.get(m.id), elsewhere = otherDevice(model);
  const voiceLicense = selectedSanoLicense(model, remote);
  const license = voiceLicense || (!remote && model.license_terms !== "open" && model.license_use && !has(m.id, p.id)
    ? esc(t(model.license_use)) : "");
  const hint = elsewhere ? t("Choose {0} under Run on, in Settings.", deviceName(elsewhere)) : t("See: multimodal show {0}", m.id);
  const setup = media && !remote && !S.job && !active(job) && !ready(m.id) &&
    (!p.available || p.needs_conversion || p.prepared === false);
  const reason = setup && (elsewhere ? hint : !p.available ? setupLabel(p) + "."
    : p.needs_conversion && !has(m.id, p.id) ? t("Model conversion required.")
    : t("Not set up for {0}.", deviceName(placeOf(model, p))));
  const inside = bar.contains(focus) || $("#mic-action").contains(focus);
  const recording = S.kind === "transcription" && (S.transcription.opening || S.job?.doing === "Listening");
  if (S.kind !== "transcription") $("#mic-action").replaceChildren();
  const queue = S.kind === "speech" && S.job && ready(m.id), verb = remote ? t("Generate in cloud") : S.kind === "upscale" ? t("Upscale") : t("Generate");
  const voice = S.kind !== "speech" ? "" : voices(m).length || refRole(m) ? voiceButton(m)
    : presetVoices(m).length === 1 ? `<span id="fixed-voice" class="dim">${esc(t("Voice: {0}", voiceLabel(m)))}</span>` : "";
  const sound = videoSoundKey(model);
  const audio = sound ? t(sound === "With sound" && m.params.audio && !value(m, "audio") && !fromVideo(m, "audio") ? "Video only" : sound) : "";
  const chooseModel = chip("model", `<span>${esc(m.name)}</span>${audio ? `<em class="tag">${audio}</em>` : ""}${cloud.opened && !setup ? `<em class="tag">${remote ? t("Cloud") : blocked(p) ? setupLabel(p) : t("Runs here")}</em>` : ""}${icon("down")}`);
  const shortcut = media ? `<button type="button" class="chip" id="media-jump" aria-label="${t("Go to settings")}" aria-controls="media-options">${icon("settings")}${t("Settings")}</button>` : "";
  swap(bar, chooseModel + shortcut + voice + designChip(m) + invite
    + (queue ? `<button type="button" class="chip" id="queue-speech" data-act="speak">${t("Queue speech")}</button>` : "")
    + (recording || S.kind === "transcription" && remote && !cloudReady() && !S.job ? "" : S.job ? `<button type="button" class="get end" id="go" data-act="stop">${icon("stop")}${t("Stop")}</button>`
      : remote && !cloudReady() ? `<button type="button" class="get end" id="go" disabled>${S.kind === "transcription" ? t("Record") : verb}</button>`
      : !remote && active(job) ? `<div class="load end">${pulling(key, job)}<button type="button" class="chip" id="go" data-cancel="${esc(key)}">${t("Cancel")}</button></div>`
      : setup ? `<button type="button" class="get end" id="go" data-how-model="${esc(m.id)}" aria-haspopup="dialog" aria-controls="how-model" aria-describedby="media-setup" title="${esc(t("How to run {0}", m.name))}">${icon("info")}${verb}</button>`
      : ready(m.id) ? S.kind !== "transcription" ? `<button type="button" class="get end" id="go" data-act="${{speech: "speak", music: "compose"}[S.kind] ?? "create"}">${icon("send")}${verb}${matchMedia("(pointer:fine)").matches ? ` <kbd aria-hidden="true">${t("Enter")}</kbd>` : ""}</button>` : ""
      : p.available && !p.needs_conversion ? `<button type="button" class="get end" id="go" data-act="pull-go"${sanoBlocked ? " disabled" : ""}>${icon("save")}<span>${esc(m.id === "sano" ? t("Download {0}", sanoVoice(sanoInventory ?? [], sanoChosen())?.name ?? sanoChosen()) : load(p, m.name))}${media ? `<span id="after-download"${asked() ? "" : " hidden"}> ${S.kind === "upscale" ? t("and upscale") : t("and generate")}</span>` : ""}</span></button>` : "")
    + (license ? `<span id="license-line">${license}</span>` : "")
    + (setup ? `<span id="media-setup">${esc(m.name)} · ${esc(reason)} ${S.kind === "upscale" ? t("Upscale opens setup.") : t("Generate opens setup.")}</span>` : ""));
  if (S.kind === "transcription") drawRecorder(m, active(job));
  if (changingDevice(m.id)) {
    for (const button of $$("#bar #go:not([data-act=stop],[data-cancel]), #queue-speech, #line-mode")) button.disabled = true;
  }
  if (inside && document.activeElement === document.body) {
    const target = $("#go") ?? (focus.id === "queue-speech" ? box : null);
    target?.focus({preventScroll: true});
    if (focus.id === "queue-speech") target?.scrollIntoView({block: "nearest", inline: "nearest"});
  }
  const failed = S.problem ?? (sanoBlocked ? {message: sanoRow?.blocker || t("Not for this device"), hint: ""} : remote ? null : job?.state === "failed" ? pullProblem(job)
    : p.missing_runner ? {message: setupLabel(p), hint: elsewhere ? hint : t("Install a package that includes the engine for this model.")}
    : p.available && p.needs_conversion && !has(m.id, p.id) ? {message: t("Model conversion required."), hint: t("For instructions, run {0}", prepareCommand(model, p))}
    : needsSetup(m.id, p) ? {message: t("This model cannot be downloaded here."), hint}
    : p.prepared === false ? {message: t("Set up {0} for {1}.", model.name, placeOf(model, p) === "cpu" ? t("the processor") : deviceName(placeOf(model, p))),
      hint: t("For instructions, run {0}", prepareCommand(model, p))} : null);
  const warn = !remote && !failed && !ready(m.id) && !active(job) && advice(S.models.get(m.id));
  const suggestion = !remote && !failed && !active(job) && modelSuggestion(S.kind);
  const other = warn && fitting(model);
  const saver = !remote && p.offload && !saves(m.id, p) ? `<button type="button" class="chip" data-act="save-memory">${t("Save graphics memory")}</button>` : "";
  const alert = $("#alert"), html = failed ? problem(failed) + (/memory/i.test(failed.message) && !/(runner|main) memory/i.test(failed.message) ? saver : "") : suggestion ? `<div class="suggestion"><p class="warn">${esc(short(S.models.get(m.id), p))}</p><button type="button" class="chip" id="suggest-try" data-suggest="${esc(suggestion.id)}">${esc(t("Try {0}", suggestion.name))}</button>${saver}<button type="button" class="chip" id="suggest-dismiss" data-act="suggest-dismiss" aria-label="${t("Dismiss suggestion")}">${t("Dismiss")}</button></div>` : warn ? `<div class="suggestion"><p class="warn">${esc(warn)}</p>${other ? `<button type="button" class="chip" id="use-precision" data-use-precision="${esc(other.id)}">${esc(t("Use {0}", other.id))}</button>` : ""}${short(model, p, true) ? saver : ""}</div>` : "";
  const message = setup && !S.problem && job?.state !== "failed" ? "" : html;
  if (alert.innerHTML !== message) swap(alert, message);
  // On a phone the message can stand below the screen.
  if (S.problem !== shownProblem && (shownProblem = S.problem)) $(".problem", alert)?.scrollIntoView({block: "nearest"});
  drawCloud();
}
// Above a model that runs in Cloud: that the input leaves this computer, and what Cloud needs before it can run.
let cloudShown = "", asking = false;
function drawCloud() {
  const el = $("#cloud"), m = S.manifests[S.model], remote = !!m && inCloud(m.id), {key, status, problem: wrong} = cloud;
  el.hidden = !(remote || cloud.url && asking);
  if (el.hidden) return;
  const button = (act, text) => `<button type="button" class="chip" id="${act}" data-act="${act}">${text}</button>`;
  const starting = status?.state === "starting", here = remote && usable(S.models.get(m.id)).length > 0;
  const body = !key ? `<form id="cloud-form"><label for="cloud-key">${t("Your KittenML API key")}</label><input type="password" id="cloud-key" autocomplete="off" required placeholder="${t("Paste your key")}"><button type="submit" class="get">${t("Save key")}</button></form><p class="dim">${t("No key yet? Get one at platform.kittenml.com. It is kept in this browser.")}</p>`
    : !status ? (wrong ? "" : `<p role="status">${t("Checking your key…")}</p>`)
    : !status.deployed ? `<button type="button" class="get" id="cloud-deploy" data-act="cloud-deploy">${t("Deploy")}<small>${t("First week free, then billed to your KittenML account per second of GPU time")}</small></button>`
    : starting ? `<p><span role="status">${t("Cloud is starting. This can take a few minutes.")}</span> <span id="cloud-waited"></span></p>`
    : status.state === "unavailable" ? `<p>${t("Cloud cannot run anything right now. Try again later.")}</p>`
    : `<p class="dim">${Date.parse(status.free_until) > Date.now() ? t("Free until {0}, then billed to your KittenML account per second of GPU time.", new Date(status.free_until).toLocaleDateString(document.documentElement.lang || "en", {day: "numeric", month: "long"})) : t("Billed to your KittenML account per second of GPU time.")}</p>`;
  const actions = !remote ? button("cloud-later", t("Not now")) : (!key || starting) && here ? button("cloud-here", t("Run on this computer")) : "";
  const html = `<h2>${remote ? t("Runs in KittenML Cloud: your input leaves this computer") : "KittenML Cloud"}</h2>${body}${wrong ? problem(wrong) : ""}<div class="chips">${actions}${key ? button("cloud-forget", t("Remove key")) : ""}</div>`;
  if (html !== cloudShown) swap(el, cloudShown = html);
  waited();
}
function waited() {
  const el = $("#cloud-waited");
  if (el && cloud.since) el.textContent = clock((Date.now() - cloud.since) / 1000);
}
setInterval(waited, 1000);
cloud.allows = take => !!take?.cloud && S[take.kind].cloud;
cloud.changed = () => {
  // A model that Cloud does not list runs here.
  for (const kind in FIRST_MODEL) if (S[kind].cloud && cloud.models.size && !cloud.models.has(S[kind].model)) S[kind].cloud = false;
  if (S.page === "models") drawRows();
  else if (S.manifests[S.model]) {
    drawDock();
    if (S.kind in PICTURES) drawVoices(); // previews and videos to change run only here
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
// The heading and the saved examples follow a model that takes no words, and come back with one that does.
function drawWords() {
  if (S.kind === "upscale" || box.hidden === bare()) return;
  box.hidden = bare();
  const [, about, input] = TITLE[S.kind];
  $(".head .about").textContent = bare() ? t("Add a picture and get it without its background.") : about;
  $("#left h2").textContent = bare() ? t("Picture") : input;
  drawEmpty();
  if (!current()) drawStage();
}
const voicePreviewButton = voice => {
  const [name] = voiceName(voice);
  return `<button type="button" class="hear" data-hear="${esc(voice)}" aria-label="${esc(t("Hear {0}", name))}" title="${esc(t("Hear {0}", name))}">${icon("play")}</button>`;
};
function sanoVoiceCard(row, i) {
  const device = S.runOn.sano ?? "", supported = row.status === "available" && sanoSupports(row, sanoDevice());
  const key = sanoVoiceKey(`sano:${tagOf("sano")}`, row.id), sameDevice = (S.sanoPullDevices[key] ?? "") === device, job = sameDevice && S.pulls[key];
  const label = row.name || row.id, license = sanoVoiceLicense(row);
  const detailParts = [row.language, ...(row.devices ?? [])].filter(Boolean);
  if (row.id && ![label, ...detailParts].some(value => String(value) === row.id)) detailParts.push(row.id);
  const detail = detailParts.map(esc).join(" · ");
  const state = row.status === "pending" ? esc(row.blocker || t("Not for this device")) : !supported ? esc(row.blocker || t("Not for this device")) : "";
  const hear = supported && row.pulled ? voicePreviewButton(row.id) : "";
  const pullName = t("Download {0}", label), accessiblePullName = label !== row.id ? ` aria-label="${esc(`${pullName} (${row.id})`)}"` : "";
  return `<span class="voice sano-voice"><button type="button" data-voice="${esc(row.id)}" data-tone="${i % TONES}" aria-pressed="${sanoChosen() === row.id}"${supported ? "" : " disabled"}><span><b>${esc(label)}</b> <small>${detail}</small></span>${hear ? "" : glyph(row.id)}</button>${hear}${license ? `<small>${license}</small>` : ""}${state ? `<small>${state}</small>` : ""}${supported && !row.pulled ? active(job) ? `${pulling(key, job)}<button type="button" data-cancel="${esc(key)}">${t("Cancel")}</button>` : `${job?.state === "failed" ? problem(pullProblem(job)) : ""}<button type="button" data-sano-pull="${esc(row.id)}"${accessiblePullName}>${esc(pullName)}</button>` : ""}</span>`;
}
// Preserve the open sheet and search while the selected device's pull state changes.
function syncSanoCards() {
  if (!sanoInventory || S.model !== "sano") return;
  const rows = new Map(sanoInventory.map((row, index) => [row.id, {row, index}]));
  for (const card of $$("#voices [data-voice]")) {
    const entry = rows.get(card.dataset.voice);
    if (!entry) continue;
    const parent = card.parentElement, hidden = parent.hidden, focused = parent.contains(document.activeElement);
    const focusTarget = focused ? ["voice", "hear", "sanoPull", "cancel"].find(name => document.activeElement.dataset[name] !== undefined) : null;
    parent.insertAdjacentHTML("beforebegin", sanoVoiceCard(entry.row, entry.index));
    const replacement = parent.previousElementSibling;
    replacement.hidden = hidden;
    replacement.querySelector("[data-voice]").hidden = hidden;
    parent.remove();
    if (focused) (replacement.querySelector(({voice: "[data-voice]", hear: "[data-hear]", sanoPull: "[data-sano-pull]", cancel: "[data-cancel]"})[focusTarget]) ?? replacement.querySelector("[data-voice]"))?.focus({preventScroll: true});
  }
}

function drawVoices() {
  if (S.kind === "transcription") { drawDrop(); swap($("#voices"), ""); swap($("#transcripts"), history()); return showTools(); }
  const m = S.manifests[S.model], all = m ? voices(m) : [];
  if (S.kind in PICTURES) {
    if (m) { drawRefs(m); swap($("#voices"), drawShapes(m)); drawWords(); }
    const ask = m && source(m) ? t("For example: {0}", t("A red sailboat drifts on a calm lake in front of green mountains. Suddenly a dense wall of thick white fog pours across the water from the left. It swallows the mountains, the shore and the sky, until the whole picture is white and the sailboat has disappeared in the fog.")) : ASK[S.kind];
    if (ask && box.placeholder !== ask) { box.placeholder = ask; grow(); }  // room for the whole example
    return;
  }
  if (m?.id === "sano" && !sanoInventory) { swap($("#voices"), `<p>${t("The server is not answering.")}</p>`); return; }
  if (m?.id === "sano" && sanoInventory) {
    $("#voice-find").hidden = sanoInventory.length <= 12;
    swap($("#voices"), `<h2 id="voice-count">${t("{0} voices", sanoInventory.length)}</h2><div class="cards">${sanoInventory.map(sanoVoiceCard).join("")}</div><p class="dim" id="voice-none" hidden>${t("No voice matches.")}</p>`);
    return;
  }
  $("#voice-find").hidden = all.length <= 12;
  $("#voice-find").value = "";
  swap($("#voices"), (m ? drawCopy(m) : "") + (all.length ? `<h2 id="voice-count" aria-live="polite">${t("{0} voices", all.length)}</h2>${blends(m) ? `<label class="check"><input type="checkbox" id="blend-on" aria-describedby="blend" ${blending(m) ? "checked" : ""}> ${t("Blend voices")}</label><p class="dim" id="blend" aria-live="polite" ${blending(m) ? "" : "hidden"}>${blendLine(m)}</p>` : ""}<div class="cards">${all.map((x, i) => { const [name, region] = voiceName(x), hear = canHear(m) ? voicePreviewButton(x) : ""; return `<span class="voice"><button type="button" data-voice="${esc(x)}" data-tone="${i % TONES}" aria-pressed="${!(S.ref && refRole(m)) && partsOf(value(m, "voice")).includes(x)}"><span><b${vietnamese(name)}>${esc(name).replace(/(\p{Ll})(?=\p{Lu})/gu, "$1<wbr>")}</b> <small>${region}</small></span>${hear ? "" : glyph(x)}</button>${hear}</span>`; }).join("")}</div><p class="dim" id="voice-none" hidden>${t("No voice matches.")}</p>` : "") + (all.some(voice => speaks(m, voice)) ? `<p class="dim">${t("Japanese voices need the {0} precision and the MeCab library.", JAPANESE)}</p>` : ""));
  drawCast();
}
// Update only the preview buttons, keeping an open voice sheet and its search untouched.
function syncVoicePreviews() {
  const m = S.manifests[S.model];
  if (!m) return;
  for (const card of $$("#voices [data-voice]")) {
    const voice = card.dataset.voice, existing = card.parentElement.querySelector("[data-hear]"), mark = card.querySelector(".glyph");
    const available = m.id === "sano" ? !inCloud(m.id) && sanoVoiceReady(sanoInventory ?? [], voice, sanoDevice()) : canHear(m);
    if (mark) mark.style.display = available ? "none" : "";
    if (!available) {
      existing?.remove();
      if (!mark) card.insertAdjacentHTML("beforeend", glyph(voice));
      continue;
    }
    if (!existing) card.insertAdjacentHTML("afterend", voicePreviewButton(voice));
  }
}
// A voice is heard as it is made here, so its model has to be downloaded. One short sentence in the voice's language.
const canHear = m => !inCloud(m.id) && ready(m.id, false);
const HELLO = {id: "Halo, seperti inilah suara saya.", ar: "الجو هادئ اليوم.", cs: "Dnes je klidné ráno.", de: "Guten Tag, so klingt meine Stimme.", es: "Hola, así suena mi voz.", fr: "Bonjour, voici ma voix.", hi: "नमस्ते, यह मेरी आवाज़ है।", it: "Ciao, questa è la mia voce.",
  ro: "Astăzi este o dimineață liniștită.", ru: "Сегодня тихое утро.", tr: "Bugün hava sakin.",
  ja: "こんにちは、これが私の声です。", pt: "Olá, esta é a minha voz.", vi: "Xin chào, đây là giọng của tôi.", zh: "你好，这是我的声音。"};
const samples = new Map(), sample = new Audio();
let hearing; // the button of the voice that is being made or played
function stopSample() {
  sample.pause();
  hearing?.removeAttribute("aria-busy");
  hearing = null;
}
sample.onended = stopSample;
async function hearVoice(m, button) {
  const voice = button.dataset.hear, again = hearing === button;
  stopSample();
  if (again) return; // a second press stops it
  hush();
  hearing = button;
  button.setAttribute("aria-busy", "true");
  const language = (m.id === "vieneu-v3-turbo" ? "vi" : catalogVoiceLanguage(m, voice) || speaks(m, voice) || "en").split("-")[0], key = keyOf(m.id);
  const body = {model: key, ...deviceField(m.id), ...encoderField(m.id), ...offloadField(m.id), ...threadField(m.id),
    prompt: HELLO[language] ?? "Hello, this is how I sound.", params: {...(m.id === "sano" ? lineSet(m, params(m, true), voice, S.values[m.id]?.language) : {...params(m, true), voice}), response_format: "wav"}};
  try {
    const name = JSON.stringify(body);
    if (!samples.has(name)) samples.set(name, URL.createObjectURL(await (await api("/v1/generate", {body})).blob()));
    if (hearing !== button) return;
    sample.src = samples.get(name);
    await sample.play();
  } catch (error) {
    if (hearing !== button) return;
    stopSample();
    note(error.message);
  }
}
// With "Blend voices" on, a card adds its voice to the chosen ones or takes it away. One always stays.
const blending = m => blends(m) && (S.blend || partsOf(value(m, "voice")).length > 1);
const blendLine = m => esc((partsOf(value(m, "voice")).length > 1 ? voiceLabel(m) + ". " : t("Pick two or more voices.") + " ") + t("The first one sets the language."));
function blendVoice(m, voice) {
  const chosen = value(m, "voice").split("+"), at = partsOf(value(m, "voice")).indexOf(voice);
  if (at < 0) chosen.push(voice); else if (chosen.length > 1) chosen.splice(at, 1);
  S.blend = true;
  (S.values[m.id] ??= {}).voice = chosen.join("+");
  for (const card of $$("[data-voice]")) card.setAttribute("aria-pressed", partsOf(chosen.join("+")).includes(card.dataset.voice));
  $("#blend").innerHTML = blendLine(m);
}
function filterVoices(text) {
  const find = text.trim().toLowerCase(), cards = $$("[data-voice]");
  if (!cards.length) return;
  let matches = 0;
  for (const card of cards) {
    card.hidden = !(card.dataset.voice + " " + card.textContent).toLowerCase().includes(find);
    card.parentElement.hidden = card.hidden;
    if (!card.hidden) ++matches;
  }
  $("#voice-count").textContent = find ? t("{0} of {1} voices", matches, cards.length) : t("{0} voices", cards.length);
  $("#voice-none").hidden = !!matches;
  $("#voice-count").scrollIntoView({block: "start"});
}
const voiceLabel = m => S.ref && refRole(m) ? t("Your recording") : copied(m) || (value(m, "voice") ? voiceName(value(m, "voice"))[0] : refRequired(m) ? t("Choose a voice") : t("Voice"));
function voiceButton(m) {
  const id = value(m, "voice"), index = voices(m).indexOf(partsOf(id)[0]), name = voiceLabel(m);
  const region = index >= 0 && !(S.ref && refRole(m)) && !copied(m) ? voiceName(id)[1] : "";
  return `<button type="button" class="chip" id="c-voice" popovertarget="voice-sheet" data-tone="${index % TONES}" aria-label="${esc(t("Voice: {0}", name + (region ? ", " + region : "")))}">${glyph(name)}<span>${esc(name)}${region ? `<small>${region}</small>` : ""}</span>${icon("down")}</button>`;
}
let castTag = "";
function drawCast() { // who will read the text
  const el = $("#cast"), m = S.manifests[S.model], tag = S.kind === "speech" && m ? tagOf(m.id) : "";
  if (tag !== castTag) { castTag = tag; drawDock(); drawSettings(); } // a line that names a saved voice can change it
  drawScript(m);
  drawTags(S.kind === "speech" ? m : null);
  drawLineMode(m);
  const known = S.kind === "speech" && m ? names(m) : null;
  el.hidden = !known || known.size < 2;
  if (!known) return;
  const lines = cast(box.value, known), stream = $("#script-tools #stream-row");
  if (stream) stream.hidden = !streamShown(m, lines);
  if (el.hidden) return;
  const selected = copied(m) || value(m, "voice") || "";
  const id = known.get(plain(selected)) ?? known.values().next().value;
  const name = voices(m).includes(id) ? voiceName(id)[0] : id;
  // A saved voice can take precedence over a built-in voice's short name.
  const example = known.get(plain(name)) === id ? name : id;
  el.textContent = lines.length ? t("{0} will read this.", readers(m, lines))
    : t("For a dialogue, start each line with a voice, like “{0}: Hello.”", example) + " "
      + (matchMedia("(pointer:fine)").matches ? t("Shift+Enter starts a new line.") + " " : "") + t("[pause:2s] adds a pause.");
}
function drawLineMode(m) {
  const button = $("#line-mode");
  button.hidden = S.kind !== "speech" || !m || inCloud(m.id) || !ready(m.id) || !box.value.trim().includes("\n");
  button.disabled = !!S.speech.job;
}
// A setting that cannot act now is greyed out, with one line that says what it needs. A height that the width limits says so there.
function showNeeds(m) {
  if (!(m.kind in PICTURES)) return;
  for (const el of $$("#fields [data-param]")) {
    const {param} = el.dataset, waits = needs(m, param), text = waits || param === "height" && heightLimit(m) || "", row = el.closest("label"), was = document.getElementById("needs-" + param);
    el.disabled = !!waits && !(param === "negative_prompt" && m.id.startsWith("qwen-image")); // there Guidance waits for these words
    if (text === (was?.textContent ?? "")) continue;
    was?.remove();
    if (!text) { el.removeAttribute("aria-describedby"); continue; }
    row.insertAdjacentHTML("afterend", `<p class="dim" id="needs-${param}">${text}</p>`);
    el.setAttribute("aria-describedby", "needs-" + param);
  }
}
const drawBox = () => { drawDock(); drawVoices(); drawSettings(); };
// Its ids are those of the Models rows too, so it is empty while that screen shows.
function drawSettings() {
  const m = S.manifests[S.model], shown = m && S.page !== "models";
  const delivery = $("#script-tools #stream-row"), focused = delivery?.contains(document.activeElement);
  delivery?.remove(); // Speech and transcription share the same switch id.
  $("#settings").hidden = !shown;
  swap($("#fields"), shown ? settingsHTML(m) : "");
  if (shown) { showNeeds(m); layBoxes(m); }
  if (shown && S.kind === "speech") {
    $("#script-count").after($("#stream-row"));
    if (focused) $("#stream")?.focus({preventScroll: true});
  }
}
const menu = $("#menu");
// Keep input/output pairs together. A model with both text and image inputs for video
// must not turn up for "text to image". Match names and ids independent of punctuation.
const searchKey = text => text.normalize("NFKD").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
const searchWords = text => text.replace(/[\s-]+(to|a|إلى|الى)[\s-]+/gi, "$1").split(/\s+/).map(searchKey).filter(Boolean);
const taskTerms = {
  t2m: ["Text to music"],
  tts: ["Text to speech"], clone: ["Voice cloning", "Text to speech", "TTS"],
  transcribe: ["Speech to text", "STT", "ASR"], translate: ["Translation", "Translate to English"],
  t2i: ["Text to image"], i2i: ["Image to image", "Edit image"],
  t2v: ["Text to video"], i2v: ["Image to video"], a2v: ["Audio to video"],
  e2v: ["Last frame"], flf2v: ["First frame", "Last frame"], retake: ["Edit video"],
};
// These share the transcription API but do not recognise words.
const soundTasks = {"ast-audioset": "Identify sounds", "nemotron-3-diarization": "See who speaks when", "pyannote-community-1": "See who speaks when", "wespeaker-resnet34-lm": "Extract a speaker embedding"};
function videoSoundKey(m) {
  if (m?.kind !== "video") return "";
  if (typeof m.generates_audio === "boolean") return m.generates_audio ? "With sound" : "Video only";
  // Older servers omit generates_audio. Leave unfamiliar models unlabeled.
  if (m.id === "ltx-2.5-dev" || m.id === "ltx-2.5-distilled") return "With sound";
  return m.id === "wan2.2-ti2v-5b" ? "Video only" : "";
}
function matchesModel(m, words, extra = "") {
  if (!words.length) return true;
  const terms = (m.tasks ?? []).flatMap(task => task === "transcribe" && soundTasks[m.id] ? [soundTasks[m.id]] : taskTerms[task] ?? []);
  const sound = videoSoundKey(m);
  if (sound) terms.push(sound);
  const fields = [m.id, m.name, m.kind, KIND[m.kind], m.license, extra, ...(m.tasks ?? []), ...terms, ...terms.map(term => t(term))];
  const text = fields.filter(Boolean).map(searchKey).join(" ");
  return words.every(word => text.includes(word));
}
function emptyModelSearch(kind, words, field) {
  const more = kind !== "all" && [...S.models.values()].some(m => m.kind !== kind && matchesModel(m, words));
  const message = kind === "all" ? t("No matching models in any task.") : t("No matching models in {0}.", KIND[kind]);
  return `<div class="suggestion"><p role="status">${esc(message)}</p><button type="button" class="chip" id="${field}-action" data-act="${more ? "all-matches" : "clear-model-search"}">${more ? t("Show matches across all tasks") : t("Clear search")}</button></div>`;
}
function catalogReason(m) {
  const p = precisionOf(m.id), other = otherDevice(m);
  if (other) return t("Choose {0}", deviceName(other));
  return blocked(p) || p.needs_conversion ? setupLabel(p) : "";
}
const sanoCanChoose = m => m.id === "sano" && !catalogReason(m) && !!sanoInventory?.some(row => row.status === "available" && sanoSupports(row, sanoDevice()));
// The model of each task that the setup screen suggests for this computer, and that will run here.
const goodFirst = () => S.computer ? suggestions().filter(one => one.fit !== "no").map(one => one.m.id) : [];
const onTop = (models, first) => [...first.map(id => models.find(m => m.id === id)).filter(Boolean), ...models.filter(m => !first.includes(m.id))];
const goodTag = `<em class="tag">${t("Good first choice")}</em>`;
function modelChoices(query) {
  const first = goodFirst(), words = searchWords(query), all = onTop(list(S.kind).filter(m => matchesModel(m, words)), first);
  const local = [], downloads = [], unavailable = [], missing = [], remote = [];
  function row(m, detail, action, cloud = false) {
    const id = esc(m.id), name = esc(m.name), selected = m.id === S.model && inCloud(m.id) === cloud;
    const how = esc(t("How to run {0}", m.name));
    const info = [detail, m.license_terms === "noncommercial" && t("Non-commercial"), t(videoSoundKey(m))].filter(Boolean).join(" · ");
    const good = !cloud && first.includes(m.id) ? ` ${goodTag}` : "";
    return `<div class="model-choice"><button type="button" data-${action}="${id}"${cloud ? ' data-cloud="on"' : ""} aria-pressed="${selected}"><b>${name}${good}</b><small>${esc(info)}</small></button>
      <button type="button" data-how-model="${id}"${cloud ? ' data-how-cloud="on"' : ""} aria-haspopup="dialog" aria-label="${how}" title="${how}">${icon("info")}</button></div>`;
  }
  for (const m of all) {
    const reason = catalogReason(m);
    if (ready(m.id, false)) local.push(row(m, cloud.opened ? t("Runs here") : "", "pick"));
    else if (precisionOf(m.id).missing_runner && !otherDevice(m)) missing.push(row(m, has(m.id, tagOf(m.id)) ? t("Files on disk") : listedSize(precisionOf(m.id)), "catalog"));
    else if (reason) unavailable.push(row(m, reason, "catalog"));
    else if (sanoCanChoose(m)) downloads.push(row(m, t("Choose a voice"), "pick"));
    else downloads.push(row(m, listedSize(precisionOf(m.id)), "catalog"));
    if (cloud.models.has(m.id)) remote.push(row(m, t("Cloud"), "pick", true));
  }
  const part = (title, rows) => rows.length ? `<h2>${title}</h2>${rows.join("")}` : "";
  const there = !cloud.url ? "" : remote.length ? part(t("Runs in KittenML Cloud"), remote)
    : words.length ? "" : `<h2>KittenML Cloud</h2><button type="button" data-act="cloud-open">${t("Use KittenML Cloud")}</button>`;
  const extra = missing.length ? `<h2>${t("Engine not installed")}</h2><p class="engine-note">${t("These models need an engine that isn’t included in this installation. Choose a model for setup instructions.")}</p>` + missing.join("") : "";
  return part(t("Ready"), local) + there + part(t("Download first"), downloads) + part(t("Other models"), unavailable) + extra
    || emptyModelSearch(S.kind, words, "model-find");
}
// /v1/system lists the hardware this server exposes. A model's devices are the
// subset it can run on. Auto can choose a different device for each precision.
function targetInfo() {
  const c = S.computer, devices = c?.devices ?? (c?.device ? [c.device] : []);
  const phone = c?.device?.id === "iphone";
  const m = S.page === "models" ? null : S.models.get(S.model), remote = m && inCloud(m.id);
  const p = m && precisionOf(m.id), chosen = m && (S.runOn[m.id] ?? "");
  const effective = p && placeOf(m, p);
  const reported = devices.some(d => d.id === effective) || c?.device?.id === effective;
  const label = remote ? "KittenML Cloud" : !effective || !reported ? t("Hardware")
    : phone ? "iPhone" : effective === "cpu" ? "CPU" : /^(cuda|rocm|metal|vulkan)/.test(effective) ? "GPU" : deviceName(effective);
  const reason = !m ? t("Open a task to choose hardware for its model.")
    : remote ? t("This model uses KittenML Cloud. Choose a model from this server to switch hardware.")
    : !devices.length ? t("The server has not reported its hardware.")
    : changingDevice(m.id) ? t("Updating the device…")
    : S.job || S[S.kind].opening || (S.kind in PICTURES && picturesBusy()) || active(S.pulls[jobOf(m.id)])
      ? t("Wait for the current task or download to finish before switching hardware.") : "";
  return {m, p, devices, chosen, effective, label, reason, remote, phone};
}
function drawTarget() {
  const button = $("#run-target"), {m, devices, label, remote, effective, phone} = targetInfo();
  const device = devices.find(d => d.id === effective);
  button.textContent = label;
  button.title = m && !remote && device ? t("{0} on {1}", m.name, phone ? label : device.name) : t("Choose hardware");
  button.setAttribute("aria-label", `${label}. ${button.title}`);
  if (S.menu === "hardware") openMenu("hardware", true);
}
function hardwareMenu() {
  const {m, p, devices, chosen, effective, reason, remote, phone} = targetInfo();
  const setup = `<button type="button" data-setup="open"><b>${t("Setup and this computer")}</b></button>`;
  if (phone && !remote) {
    const detail = p?.missing_runner ? t("Engine not installed on this server.")
      : p?.available === false ? t("This precision cannot run on the iPhone.") : "";
    return `<h2>${m ? esc(t("Run {0} on", m.name)) : t("Hardware")}</h2><p><b>iPhone</b></p>
      <p>${t("This server uses an iPhone. Connect and unlock it before running a model.")}</p>
      ${detail ? `<p>${esc(detail)}</p>` : ""}${setup}`;
  }
  const choice = (id, label, detail = "", unavailable = false) => {
    const selected = m && !remote && chosen === id;
    return `<button type="button" data-hardware="${esc(id)}" data-model-id="${esc(m?.id ?? "")}" aria-pressed="${!!selected}"${reason || unavailable ? " disabled" : ""}><b>${esc(label)}</b>${detail ? `<small>${esc(detail)}</small>` : ""}</button>`;
  };
  const precision = p && p.id + (blocked(p) ? " · " + setupLabel(p) : "");
  const auto = !chosen && m && !remote ? `${deviceName(effective)} · ${precision}` : t("Let the server choose");
  return `<h2>${m ? esc(t("Run {0} on", m.name)) : t("Hardware")}</h2>
    <p>${t("Devices available to the server")}</p>
    <p>${esc(reason || t("Applies to this model’s next request. Switching may change the precision."))}</p>`
    + (S.computer?.virtual_gpu ? `<p>${t("This virtual machine’s GPU cannot run the models, so they run on the CPU.")}</p>` : "")
    + gpuNote("p")
    + (m && !remote && devices.length ? choice("", t("Automatic"), auto, !m.devices.length) : "")
    + devices.map(d => {
      const label = d.id === "cpu" ? "CPU · " + d.name : d.name + " (" + d.id + ")";
      const unavailable = m && !m.devices.includes(d.id);
      const detail = unavailable ? effective === d.id && p.missing_runner ? t("Engine not installed on this server.")
        : t("No compatible engine or precision for this model on this device.")
        : m && !remote && chosen === d.id ? precision : "";
      return choice(d.id, label, detail, unavailable);
    }).join("")
    + setup;
}
async function selectHardware(button) {
  const {m, devices, reason, chosen} = targetInfo(), id = button.dataset.hardware;
  if (S.menu !== "hardware" || !m || !m.devices.length || m.id !== button.dataset.modelId || reason ||
      (id && (!m.devices.includes(id) || !devices.some(d => d.id === id)))) return drawTarget();
  closeMenu("hardware");
  if (chosen === id) return;
  await changeDevice(m.id, id, false);
}
const MENU = {
  hardware: hardwareMenu,
  model() {
    return `<input type="search" id="model-find" aria-label="${t("Search models")}" aria-controls="model-list" placeholder="${t("Search models")}" autocomplete="off" spellcheck="false">
      <div id="model-list">${modelChoices("")}</div>
      <button type="button" data-act="more-models">${icon("models")}<b>${t("Add a model")}</b></button>`;
  },
  code() {
    const take = current(), m = S.manifests[take.model];
    return `<div class="cmd"><div>${["Command", "API"].map(view => `<button type="button" data-view="${view}" aria-pressed="${view === S.view}">${view === "Command" ? t("Command") : view}</button>`).join("")}<button type="button" data-act="copy">${t("Copy")}</button></div><pre tabindex="0">${esc(command(take, m))}</pre></div>`;
  },
  memory() {
    const {models} = S.loaded, several = models.length > 1; // then each copy can be unloaded by itself
    const row = x => {
      const [id, precision] = x.id.split(":"), known = S.models.get(id)?.name;
      const name = !known ? x.id : models.filter(other => other.id.split(":")[0] === id).length > 1 ? `${known} ${precision}` : known;
      const held = `<small>${esc(deviceName(x.device))}, ${x.ram_gb ? size(x.ram_gb * 1e9) : esc(x.state)}</small>`;
      if (!several) return `<p>${esc(name)}${held}</p>`;
      // A busy copy keeps its button, so that the keyboard does not land on another one. Pressing it says why not.
      return `<p class="held"><span>${esc(name)}${held}</span><button type="button" class="chip" id="${esc(`u-${x.id} ${x.device}`)}" data-unload="${esc(x.id)}" data-device="${esc(x.device)}" aria-label="${esc(t("Unload {0} on {1}", name, deviceName(x.device)))}"${x.state === "idle" ? "" : ' aria-disabled="true"'}>${t("Unload")}</button></p>`;
    };
    return `<div class="fields">${models.length ? `<h2>${t("Main memory in use")}</h2>${models.map(row).join("")}<p class="dim">${t("A graphics card's own memory is not counted. A model you stop using unloads by itself.")}</p>` : `<p>${t("No model is loaded. One loads when you use it.")}</p>`}${models.some(x => x.state === "idle") ? `<button type="button" class="chip" id="unload-idle" data-act="unload">${models.length > 1 ? t("Unload idle models") : t("Unload")}</button>` : ""}</div>`;
  },
  save: saveMenu,
  go: () => `<input type="text" role="combobox" id="go-to" autocomplete="off" aria-expanded="true" aria-controls="places" placeholder="${t("Go to a screen, model, voice")}" aria-label="${t("Go to a screen, model, voice or saved settings")}"><div id="places" role="listbox" aria-label="${t("Results")}">${drawPlaces("")}</div>`,
};
function speechControls(m, order, format, device, set) {
  const common = ["language", "speed", "instructions", "preset"];
  const show = names => names.map(name => field(m, name)).join("");
  const main = show(order.filter(name => common.includes(name))) + format;
  const more = show(order.filter(name => !common.includes(name))) + device;
  const open = $("#speech-advanced")?.open;
  const advanced = more ? `<details id="speech-advanced" ${open ? "open" : ""}><summary>${t("Advanced settings")}${icon("down")}</summary><div>${more}</div></details>` : "";
  const reset = `<button type="button" class="chip" id="speech-reset" data-act="defaults" title="${t("Reset speech parameters except the voice")}" ${set ? "" : "disabled"}>${t("Reset")}</button>`;
  return main + `<div class="speech-options">${advanced}${reset}</div>`;
}
// What a song is usually asked with comes first, in this order.
const SONG = ["duration", "vocal_language", "bpm", "keyscale", "timesignature", "steps", "seed"];
// What the settings of an upscaler do, where their names do not say it.
const HINTS = {outscale: t("How much larger the result is. Empty: the model's own scale."), tile: t("0 takes the picture whole. A smaller number needs less memory."), fps: t("For videos. 0 keeps the video's own.")};
// The file type of an upscaled picture. A video comes out as MP4.
const typeField = m => `<label>${t("File type")}<select id="f-output_format" data-param="output_format">${[["", t("Same as the input")], ["png", "PNG"], ["jpg", "JPEG"], ["bmp", "BMP"], ["tiff", "TIFF"]].map(([v, name]) => `<option value="${v}" ${v === (S.values[m.id]?.output_format ?? "") ? "selected" : ""}>${name}</option>`).join("")}</select></label>`;
function modelFields(m, order) {
  let main = "", more = "";
  const music = m.kind === "music", id = music ? "music-options" : "asr-options";
  if (music) order = [...SONG.filter(name => order.includes(name)), ...order.filter(name => !SONG.includes(name))];
  for (const name of order) {
    if (music && !SONG.includes(name) || m.kind === "transcription" && ["max_chunk_sec", "parallel_chunks", "chunk_length", "vad", "vad_threshold"].includes(name)) more += field(m, name);
    else main += field(m, name) + (m.kind === "upscale" && HINTS[name] ? `<p class="dim">${HINTS[name]}</p>` : "");
  }
  if (m.kind === "upscale") main += typeField(m);
  return main + (more ? `<details id="${id}" ${$("#" + id)?.open ? "open" : ""}><summary>${t("Advanced settings")}${icon("down")}</summary><div>${more}</div></details>` : "");
}
const saving = (id, p = precisionOf(id)) => p.offload ? `<label class="check"><input type="checkbox" id="f-offload" data-param="offload" aria-describedby="offload-help" ${saves(id, p) ? "checked" : ""}> ${t("Save graphics memory")}</label><p class="dim" id="offload-help">${t("Slower, but needs less graphics memory: a part of the model waits in main memory.")}</p>` : "";
function settingsHTML(m) {
  const entry = S.models.get(m.id), remote = inCloud(m.id), names = Object.keys(m.params).filter(name => name !== "voice" && name !== "lyrics" && /* it has its own box */ name !== SOUND_ONLY && !isRefText(m.params[name]) && !fixed(m.params[name]) && name !== "frames" && !fromVideo(m, name) && (!remote || cloudTakes(m, name)));
  const saved = presetsHere(), set = Object.keys(S.values[m.id] ?? {}).some(name => name !== "voice" && name !== "text_encoder");
  const order = [...FIRST.filter(name => names.includes(name)), ...names.filter(name => !FIRST.includes(name) && !LAST.includes(name)), ...LAST.filter(name => names.includes(name))];
  const device = `${remote ? "" : `<label>${t("Precision")}${precisions(entry)}</label>${encoders(entry)}`}${remote ? "" : runOn(entry) && `<label>${t("Run on")}${runOn(entry)}</label><p class="dim">${t("The next request loads the model there. A copy loaded on other hardware stays in memory until it unloads.")}</p>`}`;
  const format = S.kind === "transcription" || S.kind === "upscale" || formats(m).length < 2 ? "" : `<label>${t("File type")}<select id="format">${formats(m).map(f => `<option value="${f}" ${f === formatOf(m) ? "selected" : ""}>${f.toUpperCase()}</option>`).join("")}</select></label>`;
  const speech = S.kind === "speech";
  const controls = speech ? speechControls(m, order, format, device, set)
    : `${modelFields(m, order)}${translates(m) && !remote ? `<label class="check"><input type="checkbox" id="f-translate" data-param="translate" ${S.values[m.id]?.translate ? "checked" : ""}> ${t("Translate to English")}</label>` : ""}${device}${remote ? "" : saving(m.id)}${format}`;
  return `<div class="fields">${saved.length ? `<h2>${t("Saved settings")}</h2><div class="chips">${saved.map(p => `<button type="button" class="chip" data-preset="${esc(p.name)}" aria-pressed="${p.name === S.preset}">${esc(p.name)}</button>`).join("")}</div>` : ""}${controls}${S.kind === "speech" || S.kind === "transcription" ? `<label class="check" id="stream-row" ${streamShown(m) ? "" : "hidden"}><input type="checkbox" id="stream" ${streamOn(m) ? "checked" : ""}> ${S.kind === "speech" ? t("Play while it is made") : t("Show words as they come")}</label>` : ""}<div class="name"><input type="text" id="preset" maxlength="40" autocomplete="off" aria-label="${t("Name of these settings")}" placeholder="${t("Name these settings")}" value="${esc(S.preset ?? "")}"><button type="button" class="chip" data-act="preset-keep">${t("Save")}</button></div>${!speech && set || saved.some(p => p.name === S.preset) ? `<div class="chips">${!speech && set ? `<button type="button" class="chip" data-act="defaults">${t("Use the defaults")}</button>` : ""}${saved.some(p => p.name === S.preset) ? `<button type="button" class="chip" data-act="preset-delete">${esc(t("Delete {0}", S.preset))}</button>` : ""}</div>` : ""}</div>`;
}
// Ctrl+K: every screen, model, voice and saved set of settings by its name.
const pageOf = kind => Object.keys(PAGES).find(page => PAGES[page][1] === (kind === "upscale" ? S.media : kind));
const hashOf = (kind, media = S.media) => kind === "upscale" ? `${pageOf(media)}/upscale` : pageOf(kind);
// Ctrl+K can spend time loading another task before the hash changes.
function cancelStartupForModelChange(id) {
  if (S.transcription.opening && S.transcription.model !== id) {
    cancelOpening();
    drawBox();
  }
}
const use = async (id, remote = false) => {
  cancelStartupForModelChange(id);
  where(id, remote);
  await pickModel(id);
  const page = hashOf(S.models.get(id).kind);
  if (page === "transcribe" && S.page === page) drawBox(); // Ctrl+K on the same screen has no hashchange
  location.hash = page;
};
let places = [];
function drawPlaces(text) {
  const words = searchWords(text), models = [...S.models.values()].filter(m => m.kind in FIRST_MODEL), speech = S.manifests[S.speech.model];
  places = [
    ...pages().map(([page, [name]]) => [name, t("Screen"), () => location.hash = page]),
    ...list("upscale").length ? [[t("Upscale"), t("Images"), () => location.hash = "images/upscale"]] : [],
    ...remover() ? [[t("Remove background"), t("Images"), () => imagesWith(remover(), [])]] : [],
    ...presets().map(p => [p.name, t("Saved settings"), async () => { if (await restore(p, true)) { S.preset = p.name; location.hash = hashOf(p.kind); drawSettings(); } }]),
    ...models.filter(m => ready(m.id, false)).map(m => [m.name, KIND[m.kind], () => use(m.id), m]),
    [t("Light or dark look"), t("Page"), () => theme(true)],
    [t("Settings"), t("Page"), () => openSettings()],
    // The rest shows once something is typed.
    ...words.length ? [
      ...(speech ? voices(speech) : []).map(x => [voiceName(x)[0], t("Voice of {0}", S.models.get(speech.id).name), () => { (S.values[speech.id] ??= {}).voice = x; location.hash = "create"; if (S.kind === "speech") drawBox(); }]),
      ...models.filter(m => !ready(m.id, false)).map(m => [m.name, catalogReason(m) || t("Download"), () => browseModels(m.kind, m.id), m]),
    ] : [],
  ].filter(([name, about, , model]) => model ? matchesModel(model, words, about) :
    words.every(word => searchKey(name + " " + about).includes(word)));
  return places.map(([name, about], i) => `<button type="button" role="option" tabindex="-1" id="place-${i}" data-place="${i}" aria-selected="${!i}"><b>${esc(name)}</b><small>${esc(about)}</small></button>`).join("") || `<p>${t("Nothing has that name.")}</p>`;
}
function markPlace(step) {
  const all = $$("#places button"), at = all.findIndex(el => el.ariaSelected === "true"), next = all[(at + step + all.length) % all.length];
  for (const el of all) el.ariaSelected = String(el === next);
  next?.scrollIntoView({block: "nearest"});
  $("#go-to").setAttribute("aria-activedescendant", next?.id ?? "");
}
function goTo(i) { const place = places[i]; if (place) { closeMenu("go"); closeSetup(); place[2](); } }
const ram = models => models.reduce((sum, m) => sum + (m.ram_gb ?? 0), 0) * 1e9;
const opener = kind => $(`[data-menu="${kind}"]`);
function openMenu(kind, again) { // `again`: a redraw, which leaves the keyboard to its caller
  const previous = again && kind === "hardware" ? document.activeElement?.dataset.hardware : undefined;
  S.menu = kind;
  const search = kind === "model" && again && $("#model-find", menu);
  if (search) {
    const old = $("#model-list button:focus", menu)?.dataset;
    $("#model-list", menu).innerHTML = modelChoices(search.value);
    if (old) {
      // A model can appear twice, once here and once in Cloud.
      const same = ({dataset: d}) => d.act === old.act && d.howModel === old.howModel &&
        (d.pick ?? d.catalog) === (old.pick ?? old.catalog) && d.cloud === old.cloud && d.howCloud === old.howCloud;
      ($$("#model-list button").find(same) ?? search).focus();
    }
  } else menu.innerHTML = MENU[kind]();
  menu.className = kind;
  menu.setAttribute("aria-label", {hardware: t("Choose hardware"), model: t("Choose a model"), memory: t("Memory"), code: t("Command and API request"), save: t("Save"), go: t("Go to")}[kind]);
  if (!menu.matches(":popover-open")) menu.showPopover();
  const from = opener(kind).getBoundingClientRect(), low = from.top > innerHeight / 2;
  menu.style.left = Math.max(12, Math.min(document.documentElement.dir === "rtl" ? from.right - menu.offsetWidth : from.left, innerWidth - menu.offsetWidth - 12)) + "px";
  menu.style.top = low ? "auto" : from.bottom + 8 + "px";
  menu.style.bottom = low ? innerHeight - from.top + 8 + "px" : "auto";
  menu.style.maxHeight = (low ? from.top : innerHeight - from.bottom) - 20 + "px";
  for (const el of $$("[data-menu]")) el.setAttribute("aria-expanded", el.dataset.menu === kind);
  if (kind === "hardware") {
    menu.scrollTop = 0;
    const buttons = $$("#menu [data-hardware]:enabled");
    const selected = buttons.find(b => b.dataset.hardware === previous) ?? buttons.find(b => b.ariaPressed === "true");
    (selected ?? buttons[0] ?? menu).focus();
    return;
  }
  if (search) return; // A Cloud update must not interrupt typing.
  menu.scrollTop = 0;
  if (kind === "go") markPlace(0);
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

// A catalog example only. Never copy the editor's text, filenames, saved voices or Cloud credentials.
function howExample(m) {
  if (m.kind === "transcription") {
    const tip = m.id.startsWith("indic-conformer") ? t("Choose a Hindi recording to transcribe speech.")
      : m.id === "ast-audioset" ? t("Choose an audio file to identify sounds.")
      : m.id === "nemotron-3-diarization" || m.id === "pyannote-community-1" ? t("Choose an audio file to see who speaks when.")
      : m.id === "wespeaker-resnet34-lm" ? t("Choose an audio file to extract a speaker embedding.")
      : t("Choose an audio file to transcribe speech.");
    return [tip, "recording.wav", t("Replace recording.wav with your file.")];
  }
  if (m.kind === "speech") {
    const clone = refRequired(m), design = m.id === "qwen3-tts-design-1.7b";
    const transcript = clone && SOUND_ONLY in m.params;
    const tip = clone ? [t("Choose a reference recording you have permission to use."), transcript && t("Add the exact words from the recording."), t("Enter the new words and press Generate.")].filter(Boolean).join(" ")
      : design ? t("Describe a voice under Instructions in Settings. Enter the words to say and press Generate.")
      : voices(m).length ? t("Choose a voice, enter the words to say and press Generate.") : t("Enter the words to say and press Generate.");
    const words = m.id === "vieneu-v3-turbo" ? "Xin chào, chúc bạn một ngày tốt lành." : "Good morning. The sun is out.";
    const extra = clone ? " --in ref_audio=voice.wav" + (transcript ? " --in ref_text=voice.txt" : "") : design ? ` --instructions ${quote("A calm, warm voice.")}` : "";
    return [tip, `${quote(words)}${extra} -o speech.wav`, transcript ? t("Use your recording for voice.wav and its exact transcript for voice.txt.") : clone ? t("Replace voice.wav with the reference recording.") : ""];
  }
  if (m.kind === "music") return [t("Describe the music, add lyrics if you like, and press Generate."), `${quote("A calm piano ballad")} --duration 30 -o song.wav`];
  if (cutsOut(m)) return [t("Add a picture and press Generate."), "photo.jpg -o cutout.png", t("Replace photo.jpg with your file.")];
  if (m.kind === "upscale") return [t("In Images or Video, add your files with Upscale a file and press Upscale."), "photo.png -o large.png", t("Replace photo.png with your file.")];
  const video = m.kind === "video", edit = m.tasks.includes("i2i"), animate = m.tasks.includes("i2v");
  const tip = video ? t("Describe a scene and how it moves, then press Generate.") + (animate ? " " + t("Add an image to animate it.") : "")
    : t("Describe the picture you want and press Generate.") + (edit ? " " + t("To edit a picture, add it with your prompt.") : "");
  const prompt = video ? "A small boat drifts across a lake at sunrise" : "A red sailboat on a quiet lake at sunrise";
  return [tip, `${quote(prompt)} -o ${video ? "video.mp4" : "image.png"}`];
}

const howDialog = $("#how-model");
function howLocalSano(entry, remote, device, key, example) {
  if (entry.id !== "sano" || remote) return {voiceArgs: "", example, blocked: ""};
  const voice = sanoChosen(), inventory = sanoInventory ?? [];
  if (voice === "amy" && !inventory.length) return {voiceArgs: "", example, blocked: ""};
  const request = sanoVoicePull(key, device, voice, inventory);
  if (!request) return {voiceArgs: "", example, blocked: sanoVoice(inventory, voice)?.blocker || t("Not for this device")};
  const language = catalogVoiceLanguage(entry, voice);
  return {voiceArgs: request.voice ? ` --voice ${quote(request.voice)}` : "",
    example: HELLO[language] ? `${quote(HELLO[language])} -o speech.wav` : example, blocked: ""};
}
async function showHow(id, remote) {
  closeMenu("model");
  const entry = S.models.get(id), body = $("#how-body");
  $("#how-heading").textContent = t("How to run {0}", entry.name);
  body.innerHTML = `<p role="status">${t("Loading model details…")}</p>`;
  const loading = body.firstChild;
  howDialog.showModal();
  howDialog.scrollTop = 0;
  let m;
  try { m = await manifest(id); }
  catch (error) { if (body.firstChild === loading) body.innerHTML = problem(error); return; }
  if (!howDialog.open || body.firstChild !== loading) return;
  const [tip, baseExample, fileHint] = howExample(m), p = precisionOf(id), other = otherDevice(entry);
  const device = other ?? (id === "sano" ? sanoDevice() : placeOf(entry, p)), key = other ? id : keyOf(id), {text_encoder} = other ? {} : encoderField(id), encoder = text_encoder ? ` --text-encoder ${text_encoder}` : "";
  const deviceArg = device ? ` --device ${quote(device)}` : "";
  const localSano = howLocalSano(entry, remote, device, key, baseExample), example = localSano.example;
  const installed = !other && ready(id, false), prepare = p.needs_conversion && !installed;
  const commands = [`multimodal show ${quote(id)}`];
  if ((p.available || other || p.missing_runner) && !localSano.blocked) {
    if (!installed) commands.push(`multimodal pull ${quote(key)}${localSano.voiceArgs}${encoder}${deviceArg}`);
    commands.push(`multimodal run ${quote(key)} ${example}${localSano.voiceArgs}${encoder}${deviceArg}${!other && saves(id, p) ? ` --offload ${p.offload}` : ""}${threadCount() && p.threads !== false ? ` --threads ${threadCount()}` : ""}`);
  }
  const missing = !other && p.missing_runner;
  const state = localSano.blocked || (other ? t("Choose {0} under Run on, in Settings.", deviceName(other))
    : missing ? t("This installation is missing the engine that runs this model. Downloading the model files alone won’t enable it.")
    : !p.available ? setupLabel(p)
    : installed ? t("Ready") : prepare ? t("Follow the setup instructions from pull before running.")
    : t("{0} before running.", load(p)));
  const facts = [!other && p.id, deviceName(device), !other && p.memory_gb && t("about {0} GB of memory", gbFigure(p.memory_gb))].filter(Boolean);
  const voiceLicense = selectedSanoLicense(entry, remote), license = voiceLicense || licenseLabel(m);
  const canUse = m.kind in FIRST_MODEL && (remote ? cloud.opened && cloud.models.has(id) : installed)
    && !(m.kind === "transcription" && S.files.length);
  const screen = m.kind in PICTURES || m.kind === "music" ? PAGES[pageOf(m.kind)][0] : t("Playground");
  body.innerHTML = (remote ? `<p><b>KittenML Cloud</b> · ${t("Your input goes to Cloud when you run the model.")} ${cloudReady() ? t("Usage may be billed to your account.") : t("Connect your account and deploy before running.")}</p>` : "")
    + (!remote && !installed ? `<p class="how-state">${esc(state)}</p>` : "")
    + (missing && !remote ? `<details class="how-install"><summary>${t("Set up on your computer")}</summary><ol>
        <li>${t("Open the installation guide in KittenML/multimodal.cpp on GitHub under {0}.", "<code>docs/install.md</code>")}</li>
        <li>${t("Install a package for your device that includes this engine. Restart the server and reopen the app.")}</li>
        <li>${prepare ? t("Run the pull command below for conversion instructions.") : esc(t("Choose {0} in Models. If the files are missing, choose {1}.", m.name, load(p)))}</li>
        </ol></details>` : "")
    + `${tip ? `<p>${remote || installed ? "" : `<strong>${t("Once it’s ready")}</strong> · `}${esc(tip)}</p>` : ""}<small>${t("License")} · ${license}</small>` + (voiceLicense ? "" : licenseUse(entry))
    + `<h3>${t("Local commands")}</h3><small>${esc(facts.join(" · "))}</small>`
    + (remote || installed ? `<p>${esc(state)}</p>` : "")
    + ((p.available || other || p.missing_runner) && fileHint ? `<p>${esc(fileHint)}</p>` : "")
    + (entry.gated ? `<p>${t("Accept the model license on Hugging Face and set HF_TOKEN before downloading.")}</p>` : "")
    + (!other && p.available && short(entry, p) ? `<p>${esc(advice(entry))}</p>` : "")
    + commands.map(line => `<div class="how-command"><code>${esc(line)}</code><button type="button" class="chip" data-how-copy>${t("Copy")}</button></div>`).join("")
    + (!remote && !installed && S.page !== "models" ? `<button type="button" class="chip" data-how-catalog="${esc(id)}">${t("View in Models")}</button>` : "")
    + (canUse ? `<button type="button" class="chip" data-how-use="${esc(id)}"${remote ? ' data-how-cloud="on"' : ""}>${esc(t("Use in {0}", screen))}${remote ? " · " + t("Cloud") : ""}</button>` : "");
}

// Models
// Keep the selector visible while the user can reset an explicit device choice.
const runOn = (m, label = false) => (S.runOn[m.id] || m.devices.some(d => d !== m.device)) ? `<select id="d-${esc(m.id)}" data-run-on="${esc(m.id)}" aria-label="${esc(t("Run {0} on", m.name))}"><option value="">${label ? t("Run on: Automatic") : t("Automatic")}</option>${m.devices.map(d => `<option value="${esc(d)}" ${d === S.runOn[m.id] ? "selected" : ""}>${esc(deviceName(d))}</option>`).join("")}</select>` : "";
const loadedOn = () => (S.loaded?.models ?? []).map(x => `${x.id} ${x.device}`).join();
const placesOf = m => (S.loaded?.models ?? []).filter(x => x.id.split(":")[0] === m.id).map(x => t("{0} on {1}", x.id.split(":")[1], deviceName(x.device))).join(", ");
// Whether a precision fits here, by the same figures as the warning. Nothing where they are not known.
const fitMark = (m, p) => short(m, p) ? t("too large") : S.computer?.ram_gb && (p.memory_gb || p.download_bytes) ? t("fits") : "";
const precisions = (m, at = "p-" + m.id) => {
  const options = offerable(m).map(p => withEncoder(m.id, p)), text = p => esc([p.id, p.download_bytes && size(p.download_bytes), fitMark(m, p), p.needs_conversion && !has(m.id, p.id) && t("needs conversion")].filter(Boolean).join(", "));
  // The only precision is shown as text: a drop-down with one choice looks as if choices are missing.
  if (options.length === 1) return `<span id="${esc(at)}">${text(options[0])}</span>`;
  return options.length ? `<select id="${esc(at)}" data-precision="${esc(m.id)}" aria-label="${esc(t("Precision of {0}", m.name))}">${options.map(p => `<option value="${esc(p.id)}" ${p.id === tagOf(m.id) ? "selected" : copying(m.id)?.includes(p.id) === false ? "disabled" : ""}>${text(p)}</option>`).join("")}</select>` : "";
};
function encoders(m) {
  const tag = tagOf(m.id), {text_encoder: own, text_encoders: all} = precisionAt(m.id, tag), now = encoderOf(m.id, tag) || own;
  return all ? `<label>${t("Text encoder")}<select id="e-${esc(m.id)}" data-encoder="${esc(m.id)}" aria-describedby="encoder-help">${Object.entries(all).map(([name, {file_bytes}]) => `<option value="${esc(name)}" ${name === now ? "selected" : ""}>${esc(name)}${file_bytes ? ", " + size(file_bytes) : ""}</option>`).join("")}</select></label><p class="dim" id="encoder-help">${t("It reads your prompt. A smaller one needs less memory.")}</p>` : "";
}
// The downloads of a model that are under way. Several precisions can wait at once, and not only the one that is chosen.
const pullsOf = id => Object.values(S.pulls).filter(pull => active(pull) && pull.model.split(":")[0] === id);
function modelRow(m, good) {
  const tag = tagOf(m.id), key = keyOf(m.id), p = precisionOf(m.id), get = jobOf(m.id), job = S.pulls[get], k = esc(key);
  const others = pullsOf(m.id).filter(pull => pull.model !== get).map(pull => `<div class="load"><span>${esc(pull.model.slice(m.id.length + 1).replace("+", ", ").replace(/ --extras.*/, `, ${t("extra files")}`))}</span>${pulling(pull.model, pull)}<button type="button" data-cancel="${esc(pull.model)}">${t("Cancel")}</button></div>`).join("");
  const failed = S.refused?.key === key ? S.refused.error : job?.state === "failed" ? pullProblem(job) : null;
  const other = otherDevice(m), deviceHint = esc(other ? t("Choose {0} under Run on", deviceName(other)) : setupLabel(p));
  const part = !active(job) && !has(m.id, tag) && p.partial_bytes; // left by a download that stopped
  const held = part || m.pulled_precisions?.includes(tag) || Object.values(p.text_encoders ?? {}).some(encoder => encoder.pulled); // with another text encoder
  const acts = active(job) ? `${pulling(get, job)}<button type="button" id="b-${k}" data-cancel="${esc(get)}">${t("Cancel")}</button>`
    : S.asking === key ? `${esc(t("Delete {0}?", part ? size(part) : p.download_bytes ? size(p.download_bytes) : tag))} <button type="button" id="b-${k}" class="danger" data-delete="${k}">${t("Delete")}</button><button type="button" data-act="keep">${t("Keep")}</button>`
    : has(m.id, tag) ? `<button type="button" class="quiet" id="b-${k}" data-ask="${k}">${t("Delete")}</button>${blocked(p) ? !p.available ? `<span>${deviceHint}</span>` : `<span>${t("For instructions, run {0}", `<code>${esc(prepareCommand(m, p))}</code>`)}</span>` : m.kind in FIRST_MODEL ? `<button type="button" data-open="${esc(m.id)}">${t("Use")}</button>` : ""}`
    : (held ? `<button type="button" class="quiet" id="x-${k}" data-ask="${k}">${t("Delete")}</button>` : "") + (p.available && !p.needs_conversion ? `<button type="button" id="b-${k}" data-pull="${esc(get)}"${changingDevice(m.id) ? " disabled" : ""}>${part ? t("Resume") : t("Download")}</button>`
    : `<span>${!p.available ? deviceHint : t("For instructions, run {0}", `<code>${esc(prepareCommand(m, p))}</code>`)}</span>`);
  const chooseVoice = !has(m.id, tag) && sanoCanChoose(m) ? `<button type="button" data-open="${esc(m.id)}">${t("Choose a voice")}</button>` : "";
  const sound = videoSoundKey(m);
  const about = [sound !== "Video only" && KIND[m.kind], t(sound), m.license, p.memory_gb && (p.minimum_memory_gb ? t("about {0} to {1} GB of memory", gbFigure(p.minimum_memory_gb), gbFigure(p.memory_gb)) : t("about {0} GB of memory", gbFigure(p.memory_gb))), m.gated && t("needs approval on Hugging Face")].filter(Boolean).join(", ");
  const warn = usable(m).length ? advice(m) : "", elsewhere = !blocked(p) && placeOf(m, p) === "cpu" && S.computer && S.computer.device.id !== "cpu";
  const loaded = placesOf(m), there = cloud.models.has(m.id), tags = !cloud.opened ? "" : (ready(m.id, false) ? ` <em class="tag">${t("Runs here")}</em>` : "") + (there ? ` <em class="tag">${t("Cloud")}</em>` : "");
  const remote = there && m.kind in FIRST_MODEL ? `<button type="button" data-open="${esc(m.id)}" data-cloud="on">${t("Use in cloud")}</button>` : "";
  const terms = m.license_terms !== "open" && m.license_use ? `<span>${esc(t(m.license_use))}</span>` : "";
  return `<li id="model-row-${esc(m.id)}" tabindex="-1"><i>${icon(m.kind)}</i><div><b>${esc(m.name)}${nonCommercialTag(m)}${good ? ` ${goodTag}` : ""}${tags}</b><span>${esc(elsewhere ? t("{0}, runs on the processor", about) : about)}</span>${terms}${part ? `<span>${t("Downloaded in part: {0}", size(part))}</span>` : ""}${loaded ? `<span>${esc(t("Loaded: {0}", loaded))}</span>` : ""}${others}${warn ? `<span class="warn">${esc(warn)}</span>` : ""}</div><div class="picks">${precisions(m)}${runOn(m, true)}</div><div class="acts">${acts}${chooseVoice}${remote}<button type="button" class="quiet" data-how-model="${esc(m.id)}" aria-haspopup="dialog">${t("How to run")}</button></div>${failed ? problem(failed) : ""}</li>`;
}
function browseModels(kind, id = "", query = id) {
  S.find = query;
  S.exactModel = id;
  S.filter = kind;
  const filter = `[data-filter="${kind}"]`;
  if ($("#find")) {
    $("#find").value = query;
    only("[data-filter]", $(filter));
  }
  const focus = () => (id ? document.getElementById("model-row-" + id) : $(filter))?.focus();
  closeMenu();
  if (S.page === "models") { drawRows(); focus(); }
  else { addEventListener("hashchange", focus, {once: true}); location.hash = "models"; }
}
function rows() {
  const words = searchWords(S.find), shown = [...S.models.values()].filter(m => (S.filter === "all" || m.kind === S.filter) && (S.exactModel ? m.id === S.exactModel : matchesModel(m, words)));
  const mine = [], coming = [], available = [], other = [];
  for (const m of shown) {
    if (pullsOf(m.id).length) coming.push(m);
    else if (ready(m.id, false)) mine.push(m);
    else if (catalogReason(m)) other.push(m);
    else available.push(m);
  }
  const first = goodFirst();
  const part = (name, models) => models.length ? `<h2>${name}</h2><ul class="rows">${onTop(models, first).map(m => modelRow(m, first.includes(m.id))).join("")}</ul>` : "";
  return part(t("Downloading"), coming) + part(t("Ready"), mine) + part(t("Available"), available) + part(t("Other models"), other)
    || emptyModelSearch(S.filter, words, "find");
}
// Draws a part of the page anew. A field that a person is typing in stays the same one, with its text and its cursor.
let swapping = false, shownProblem = null;
function swap(el, html) {
  const old = document.activeElement, typing = el.contains(old) && old.matches("input:not([type=checkbox],[type=radio],[type=range],[type=file]),textarea");
  if (typing) old.onblur = null;
  swapping = true; // Chromium says that the field is left as it goes, but nobody left it
  el.innerHTML = html;
  swapping = false;
  const fresh = old?.id && document.getElementById(old.id);
  if (!fresh) return;
  if (!typing || fresh.type !== old.type) return fresh.focus({preventScroll: true});
  // A number may be half typed, and only the field knows that.
  if (old.value !== fresh.value && old.type !== "number") old.value = fresh.value;
  for (const name of old.getAttributeNames()) if (!fresh.hasAttribute(name)) old.removeAttribute(name);
  for (const {name, value} of fresh.attributes) if (name !== "value") old.setAttribute(name, value);
  const before = old.defaultValue;
  fresh.replaceWith(old);
  old.focus({preventScroll: true}); // the browser puts the cursor or the selection back
  // For the browser the typing starts anew here, so on leaving it may leave out this event.
  old.onblur = () => { old.onblur = null; if (old.value !== before) old.dispatchEvent(new Event("change", {bubbles: true})); };
}
// Draws the same parts anew in place. A button that is pressed as a field is left stays the same one, or its click would be lost.
function renew(old, now) {
  for (const {name} of [...old.attributes]) if (!now.hasAttribute(name)) old.removeAttribute(name);
  for (const {name, value} of now.attributes) old.setAttribute(name, value);
  if (old.children.length && old.children.length === now.children.length) [...old.children].forEach((child, i) => renew(child, now.children[i]));
  else if (old.innerHTML !== now.innerHTML) old.innerHTML = now.innerHTML;
  if (old.matches("input,select")) old.value = now.value;
}
const drawRows = () => { if ($("#rows")) swap($("#rows"), rows()); };
function drawComputer() {
  const c = S.computer, gb = n => size(n * 1e9), facts = c && [[t("Models run on"), c.device.name + (c.device.memory_gb ? `, ${gb(c.device.memory_gb)}` : "")], [t("Main memory"), c.ram_gb && gb(c.ram_gb)], [t("Models on disk"), [c.models_gb, c.disk_free_gb].map((n, i) => n === undefined ? "" : i ? t("{0} free", gb(n)) : gb(n)).filter(Boolean).join(", ")]];
  if (c && $("#computer")) $("#computer").innerHTML = facts.filter(([, fact]) => fact).map(([name, fact]) => `<div><dt>${name}</dt><dd>${esc(fact)}</dd></div>`).join("");
}
function drawModels() {
  if ($("#rows")) return drawRows();
  $("#models").innerHTML = `<div class="page"><div class="head"><div><p class="eyebrow">${t("Library")}</p><h1>${t("Models")}</h1><p class="about">${t("Download and delete models, and choose their precision and where they run.")}</p></div></div><dl id="computer" class="card"></dl><div class="find"><input type="search" id="find" value="${esc(S.find)}" placeholder="${t("Search models")}" aria-label="${t("Search models")}">${[["all", t("All")], ...Object.entries(KIND).filter(([kind]) => list(kind).length)].map(([k, name]) => `<button type="button" data-filter="${k}" aria-pressed="${k === S.filter}">${name}</button>`).join("")}</div><div id="rows">${rows()}</div><details id="requests" class="card"><summary>${t("Recent requests")}</summary><ul></ul></details></div>`;
  drawComputer();
}
let lastRequests = "";
async function drawRequests() { // from this page and from every app that uses the server
  const box = $("#requests");
  if (!box?.open || S.page !== "models" || document.hidden) return;
  const text = await api("/v1/requests").then(r => r.text()).catch(() => lastRequests), reply = text === lastRequests ? null : JSON.parse(lastRequests = text), took = ms => ms < 1000 ? t("{0} ms", Math.round(ms)) : t("{0} s", (ms / 1000).toFixed(1));
  if (reply) $("ul", box).innerHTML = reply.data.map(r => `<li><time>${new Date(r.time).toLocaleTimeString()}</time><div><code>${esc(r.method)} ${esc(r.path)}</code><small>${esc(r.loaded ? t("{0}, loaded the model first", r.model ?? "") : r.model ?? "")}</small>${r.error ? `<small class="warn">${esc(r.error)}</small>` : ""}</div><span>${took(r.ms)}</span><b ${r.error || r.status >= 400 ? 'class="warn"' : ""}>${r.status}</b></li>`).join("") || `<li>${t("None yet. What apps and this page ask for is listed here until the server stops. Texts, sounds and pictures are not kept.")}</li>`;
}

// The frame around it
const PAGES = {create: [t("Speech"), "speech"], transcribe: [t("Transcribe"), "transcription"], images: [t("Images"), "image"], video: [t("Video"), "video"], music: [t("Music"), "music"], models: [t("Models"), "models"]};
// An install can have no model of a kind (the Kitten package has no pictures): its screen is left out unless it has results.
// Images also stays where only upscalers are installed.
const offered = kind => kind === "models" || !S.models.size || list(kind).length > 0 || S.takes.some(t => screenOf(t) === kind) || kind === "image" && list("upscale").length > 0;
const pages = () => Object.entries(PAGES).filter(([, [, kind]]) => offered(kind));
const ASK = {speech: t("What should it say?"), image: t("Describe the picture"), video: t("Describe the scene and how it moves"), music: t("Describe the music")};
const narrow = matchMedia("(max-width:860px)");
function side(toggled) { // collapsed to icons on a wide window, opened as a drawer on a narrow one
  document.body.classList.toggle("side", toggled);
  $("#side").setAttribute("aria-expanded", narrow.matches === toggled);
}
const TALK = {create: t("Speech"), transcribe: t("Transcribe"), images: t("Images"), video: t("Video"), music: t("Music")};
const talking = () => Object.entries(TALK).filter(([page]) => offered(PAGES[page][1]));
const here = page => page === S.page && setup !== "settings" ? ' aria-current="page"' : "";
function drawTabs() {
  const n = Object.values(S.pulls).filter(active).length, talk = talking();
  const item = (page, symbol, name, about, more = "", id = `to-${page}`, at = setup === "settings" ? "" : here(page)) => `<a class="item" href="#${page}" id="${id}" title="${name}"${at}><i>${icon(symbol)}</i><span><b>${name}</b><small>${about}</small></span>${more}</a>`;
  swap($("#tabs"), `<p class="sec">${t("Create")}</p>` + (talk.length ? item(talk[0][0], "speech", t("Playground"), t("Create with models"), "", "to-playground", S.page in TALK && setup !== "settings" ? ' aria-current="true"' : "")
      + `<div class="sub">${talk.map(([page, name]) => `<a href="#${page}" id="to-${page}"${here(page)}>${name}</a>`).join("")}</div>` : "")
    + `<p class="sec">${t("Models")}</p>` + item("models", "models", t("Models"), t("Download and delete"), n ? `<em aria-label="${t("{0} downloading", n)}">${n}</em>` : "")
    + `<button type="button" class="item" id="to-settings" data-setup="settings" title="${t("Settings")}"${setup === "settings" ? ' aria-current="page"' : ""}><i>${icon("settings")}</i><span><b>${t("Settings")}</b><small>${t("This computer and privacy")}</small></span></button>`);
}
function drawMemory() {
  const {models} = S.loaded, used = ram(models);
  $("#memory b").textContent = used ? size(used) : models.some(m => m.state === "loading") ? t("Loading") : models.length ? t("In use") : t("0 MB");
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
  $("#theme").setAttribute("aria-label", next === "dark" ? t("Switch to light") : t("Switch to dark"));
  $("#theme").title = $("#theme").getAttribute("aria-label");
  $("meta[name=theme-color]").content = getComputedStyle($("nav")).backgroundColor;
}
function drawPulls() { drawTabs(); drawRows(); drawDock(); drawSetup(); if (Object.keys(S.pulls).some(key => key.includes(" --extras"))) drawSettings(); }

// The first run: a new install gets one screen that says what this computer has and suggests one model for each task.
// Nothing is downloaded without a click, and after Skip the screen does not come back.
// One fixed list per task, the same everywhere. A pick is a model, a precision ("" is the model's usual one here) and
// whether it is only for a graphics card. A permissive licence goes first where the quality is close.
const PICKS = {
  speech: [["kitten-tts-2-gguf", "", true], ["kitten-tts-mini-0.8"]],
  transcription: [["whisper-turbo", "", true], ["parakeet"], ["whisper-turbo"], ["moonshine-streaming-tiny"]],
  image: [["z-image-turbo"], ["z-image-turbo", "q8_0"], ["z-image-turbo", "q4_k"], ["flux-2-klein-4b"], ["flux-2-klein-4b", "q8_0"], ["flux-2-klein-4b", "q4_k"], ["flux-3-image-klein"], ["flux-3-image-klein", "q4_k"]],
  video: [["wan2.2-ti2v-5b"], ["wan2.1-t2v-1.3b"], ["wan2.1-t2v-1.3b", "q4_k"], ["wan2.2-ti2v-5b", "q4_k"]],
};
const memoryNeed = p => p.minimum_memory_gb ?? p.memory_gb;
// "fits", "tight" (a part of the model waits outside the graphics memory), "slow" (pictures or video where they take
// minutes) or "no". The figures are the catalog's; disk space is not a matter of fit.
function setupFit(kind, m, p) {
  if (!p.available || p.needs_conversion || !memoryNeed(p) || short(m, p, true)) return "no";
  const at = placeOf(m, p);
  if (kind === "image" && at === "cpu" || kind === "video" && (at === "cpu" || at === "metal")) return "slow";
  if (!short(m, {...p, minimum_memory_gb: undefined}, true)) return "fits";
  return at === "metal" && !(S.computer.ram_gb > 16) ? "no" : "tight"; // reading from the files was tried with 16 GB
}
// The model suggested for a task, or why none will do. Nothing for a task whose suggestions this server does not have.
function suggestion(kind) {
  const found = [];
  for (const [id, tag, cardOnly] of PICKS[kind]) {
    const m = S.models.get(id), p = m && precisionAt(id, tag || m.default_precision);
    if (p && !(cardOnly && placeOf(m, p) === "cpu")) found.push({kind, m, p, fit: setupFit(kind, m, p)});
  }
  const first = fit => found.find(one => one.fit === fit);
  const least = () => found.filter(one => one.p.available && memoryNeed(one.p)).sort((a, b) => memoryNeed(a.p) - memoryNeed(b.p))[0];
  return first("fits") ?? first("tight") ?? first("slow") ?? (found.length ? {...least() ?? found[0], fit: "no"} : undefined);
}
const suggestions = () => Object.keys(PICKS).map(suggestion).filter(Boolean);
// The speech model that is suggested here, if one will run.
function setupModel() {
  const one = suggestion("speech");
  return one && one.fit !== "no" ? one.m : undefined;
}
const licenseLabel = row => /^https:\/\//.test(row.license_url ?? "")
  ? `<a href="${esc(row.license_url)}" target="_blank" rel="noopener noreferrer">${esc(row.license)}</a>`
  : esc(row.license);
const sanoVoiceLicense = row => row?.license
  ? licenseLabel(row) + (row.license_scope ? ` · ${esc(row.license_scope)}` : "")
  : esc(t("License unverified"));
const selectedSanoLicense = (m, remote = inCloud(m.id)) => {
  if (m.id !== "sano" || remote) return "";
  const voice = sanoChosen();
  if (voice === "amy") return "";
  return sanoVoiceLicense(sanoVoice(sanoInventory ?? [], voice));
};
const licenseUse = (m, look = "dim") => m.license_use ? `<p class="${look}">${esc(t(m.license_use))}</p>` : "";
const nonCommercialTag = m => m.license_terms === "noncommercial" ? ` <em class="tag">${t("Non-commercial")}</em>` : "";
let setup = ""; // "first" while the screen of a new install is up, "asked" when it was opened from the hardware menu
const anyHere = () => [...S.models.values()].some(m => m.pulled || m.voice_packs_pulled);
// Without a press it opens only on a new install: no model downloaded, and the screen not skipped before.
async function openSetup(asked) {
  if (!S.computer || !asked && (anyHere() || store.get("setup") || S.page !== "create")) return;
  if (S.computer.device?.id === "iphone") {
    setup = asked ? "asked" : "first";
    drawSetup();
    if (asked) $("#setup-title").focus();
    return;
  }
  const picks = suggestions();
  if (!asked && !picks.some(one => one.fit !== "no")) return;
  await Promise.all(picks.map(one => manifest(one.m.id).catch(() => {})));
  setup = asked ? "asked" : "first";
  drawSetup();
  if (asked) $("#setup-title").focus();
}
function closeSetup() { // for this visit: someone went elsewhere
  if (!setup) return;
  const settings = setup === "settings";
  setup = "";
  drawSetup();
  if (settings) drawTabs();
  drawBox();
}
function endSetup() { // for good
  store.set("setup", "done");
  closeSetup();
}
// Why a graphics card here is not used and what to do, in the server's own words.
const gpuNote = tag => S.computer?.gpu_note ? `<${tag} lang="en" dir="ltr">${esc(S.computer.gpu_note.replace(/^the /, "The "))}</${tag}>` : "";
// What this computer has, as rows of a name and a fact: what it is, and what its disk holds.
function computerFacts() {
  const c = S.computer, gb = n => n !== undefined && esc(size(n * 1e9)), devices = c.devices ?? [c.device];
  const cards = devices.filter(d => d.id !== "cpu").map(d => esc(d.name) + (d.memory_gb ? `, ${gb(d.memory_gb)}` : ""));
  const unused = c.virtual_gpu ? t("This virtual machine’s GPU cannot run the models, so they run on the CPU.") : t("None is used. Models run on the processor.");
  const card = [...cards, ...c.device.id !== "cpu" ? [] : [cards.length ? t("Models run on the processor.") : unused]].join("<br>");
  return [[t("Processor"), esc(devices.find(d => d.id === "cpu")?.name ?? "")], [t("Memory"), c.ram_gb && t("Multimodal.cpp can use {0}", gb(c.ram_gb))],
    [t("Graphics card"), card + gpuNote("span")]];
}
const diskFacts = () => [[t("Models on disk"), S.computer.models_gb], [t("Free disk space"), S.computer.disk_free_gb]].map(([name, n]) => [name, n !== undefined && esc(size(n * 1e9))]);
const factRows = rows => rows.filter(([, fact]) => fact).map(([name, fact]) => `<dt>${name}</dt><dd>${fact}</dd>`).join("");
const setupButton = (act, text, look = "chip", task = "") => `<button type="button" class="${look}" id="setup-${act}${task && "-" + task}" data-setup="${act}"${task && ` data-task="${task}"`}>${text}</button>`;
// Why a suggestion may disappoint here, or how much of the memory it takes.
function verdict({kind, m, p, fit}) {
  const at = placeOf(m, p), c = S.computer;
  if (fit === "no") return `${{speech: t("Text to speech models might not run on this computer."), transcription: t("Speech to text models might not run on this computer."),
    image: t("Image models might not run on this computer."), video: t("Video models might not run on this computer.")}[kind]} ${p.missing_runner ? t("This installation has no engine for it.") : short(m, p, true) || (p.available ? "" : t("Not for this device"))}`;
  if (fit === "slow") return at === "metal" ? t("Very slow on a Mac: a short clip takes many minutes.")
    : `${c.device.id === "cpu" ? "" : t("This graphics card has too little memory for it, so it would run on the processor.") + " "}${kind === "image"
      ? t("Very slow without a graphics card: one picture can take several minutes.") : t("Very slow without a graphics card: a one-second clip can take more than half an hour.")}`;
  if (fit === "tight") return at === "metal" ? t("Fits, but part of the model is read from its file as it works, so it is slower.")
    : t("Fits, but part of the model waits in main memory, so it is slower.");
  const card = at === "cpu" || at === "metal" ? 0 : (c.devices?.find(d => d.id === at) ?? c.device).memory_gb;
  const need = gbFigure(p.memory_gb ?? p.minimum_memory_gb) + " GB", have = gbFigure(card || (at === "metal" ? c.device.memory_gb : c.ram_gb)) + " GB";
  return `${p.memory_measured ? t("Fits") : t("Should fit")}: ${card ? t("uses about {0} of {1} of graphics memory.", need, have) : t("uses about {0} of {1} of memory.", need, have)}`;
}
// The download of a suggestion is still to be started, or is running.
const toGet = one => !has(one.m.id, one.p.id) && !active(S.pulls[jobOf(one.m.id, one.p)]);
const forAll = one => ["fits", "tight"].includes(one.fit) && toGet(one);
const toFetch = one => one.p.missing_bytes || one.p.download_bytes || 0;
function setupChoice(one) {
  const {kind, m, p, fit} = one, key = jobOf(m.id, p), job = S.pulls[key], link = S.manifests[m.id]?.license_url;
  const task = `<p class="eyebrow">${TITLE[kind][0]}</p>`;
  if (fit === "no") return `<div class="card" data-kind="${kind}">${task}<p class="warn">${esc(verdict(one))}</p></div>`;
  const voiceLicense = selectedSanoLicense(m);
  const license = voiceLicense || (link ? `<a href="${esc(link)}" target="_blank" rel="noopener noreferrer">${esc(m.license)}</a>` : esc(m.license));
  const action = active(job) ? `<p><b>${esc(t("Downloading {0}…", m.name))}</b></p><progress data-pull-of="${esc(key)}" value="${share(job)}" aria-label="${t("Download")}"></progress><p><span data-pull-of="${esc(key)}" data-percent>${percent(job)}</span> · <span data-pull-of="${esc(key)}">${got(job)}</span></p>
      <div class="chips"><button type="button" class="chip" id="setup-cancel-${kind}" data-cancel="${esc(key)}">${t("Cancel")}</button></div>`
    : has(m.id, p.id) ? `<p>${t("Downloaded")}</p><div class="chips">${setupButton("use", t("Use it"), "get", kind)}</div>`
    : `${job?.state === "failed" ? problem(pullProblem(job)) : ""}${short(m, p) ? `<p class="warn">${esc(short(m, p))}</p>` : ""}<div class="chips">${setupButton("download", esc(load(p, m.name)), "get", kind)}</div>`;
  return `<div class="card" data-kind="${kind}">${task}<h2>${esc(m.name)}</h2>
    ${p.download_bytes ? `<p class="dim">${t("Download size: {0}", size(p.download_bytes))}</p>` : ""}
    <p>${t("License")}: ${license}</p>${voiceLicense ? "" : licenseUse(m)}<p class="${fit === "fits" ? "fit" : "warn"}">${esc(verdict(one))}</p>${action}</div>`;
}
// One button for every suggestion that fits and is not too slow, against the free disk space.
function setupAll(picks) {
  const get = picks.filter(forAll), running = picks.map(one => S.pulls[jobOf(one.m.id, one.p)]).filter(active);
  const cancel = running.length > 1 ? `<div class="chips">${setupButton("cancel-all", t("Cancel all downloads"))}</div>` : "";
  if (get.length < 2) return cancel;
  const total = get.reduce((sum, one) => sum + toFetch(one), 0), free = S.computer.disk_free_gb * 1e9;
  const full = total + running.reduce((sum, job) => sum + Math.max(0, (job.total ?? 0) - job.done), 0) > free;
  const room = Number.isFinite(free) ? `<p${full ? ' class="warn"' : ""}>${esc(full ? t("The download needs {0} of disk space, and {1} are free.", size(total), size(free)) : t("Together {0}. Free disk space: {1}.", size(total), size(free)))}</p>` : "";
  return `${room}<div class="chips"><button type="button" class="get" id="setup-all" data-setup="all"${full ? " disabled" : ""}>${esc(t("Download all that fit ({0})", size(total)))}</button></div>${cancel}`;
}
function drawSetup() {
  const el = $("#setup");
  el.hidden = !setup;
  document.body.classList.toggle("setting-up", !!setup);
  if (PAGES[S.page]) $("#where").textContent = setup === "settings" ? t("Settings") : S.page in TALK ? t("Playground") : PAGES[S.page][0];
  if (!setup) return;
  if (setup === "settings") return S.computer && swap(el, screenHTML());
  if (S.computer.device?.id === "iphone") {
    swap(el, `<div class="page"><div class="head"><div><h1 id="setup-title" tabindex="-1">${t("This computer")}</h1></div></div>
      <dl class="card">${factRows([...computerFacts(), ...diskFacts()])}</dl>
      <p>${t("Manage iPhone models on this computer with multimodal pull MODEL --device iphone or multimodal rm MODEL --device iphone.")}</p>
      <div class="chips">${setupButton(setup === "first" ? "skip" : "close", t(setup === "first" ? "Continue" : "Close"))}</div></div>`);
    return;
  }
  const picks = suggestions(), started = picks.some(one => has(one.m.id, one.p.id) || active(S.pulls[jobOf(one.m.id, one.p)]));
  swap(el, `<div class="page"><div class="head"><div><h1 id="setup-title" tabindex="-1">${t(setup === "first" ? "Set up this computer" : "This computer")}</h1><p class="about">${t("Nothing downloads until you press Download.")}</p></div></div>
    <dl class="card">${factRows([...computerFacts().slice(0, 2), ...diskFacts(), ...computerFacts().slice(2)])}</dl>
    <div class="tasks">${picks.map(setupChoice).join("")}</div>${setupAll(picks)}
    <div class="chips">${setupButton("other", t("Choose another"))}${setup !== "first" ? setupButton("close", t("Close")) : started ? setupButton("skip", t("Continue"), "get") : setupButton("skip", t("Skip"))}</div></div>`);
}
async function useModel(kind) {
  const {m} = suggestion(kind);
  if (await choose(m.id) === false) return;
  if (kind === "speech") store.set("setup-model", m.id); // the note on Speech is about this one
  endSetup();
  location.hash = pageOf(kind);
  drawBox();
  drawChosen();
}
// Each download is its own job of the server, with its own progress and Cancel.
async function downloadSetup(picks) {
  for (const {kind, m, p} of picks) {
    S.picked[m.id] = p.id;
    if (await choose(m.id) === false) continue;
    if (kind === "speech") store.set("setup-model", m.id);
    await pull(jobOf(m.id, p));
  }
}
// Once it is here, a small note on Speech says who chose it, until it is closed.
function drawChosen() {
  const el = $("#chosen"), m = S.models.get(store.get("setup-model"));
  el.hidden = !(m?.pulled && S.page === "create" && S.speech.model === m.id);
  if (el.hidden) return;
  const invite = S.computer?.waitlist && !S.computer.cloud;
  const html = `<p><b>${esc(t("We chose {0} for this computer.", m.name))}</b></p>${invite ? `<p>${t("For better quality there is Multimodal.cpp Cloud.")}</p>` : ""}<div class="chips">${invite ? `<button type="button" class="chip" id="chosen-invite" data-invite aria-haspopup="dialog">${t("Ask for an invite")}</button>` : ""}<button type="button" class="chip" id="chosen-close" data-setup="dismiss">${t("Dismiss")}</button></div>`;
  if (el.innerHTML !== html) swap(el, html);
}
// What stays here and what goes online. Every sentence is a fact of the code: change it with the code.
function privacyHTML() {
  const c = S.computer, desktop = !!window.__TAURI__; // this is the desktop app's window
  const counted = !!window.multimodalMade; // and it is a build of the app that sends statistics
  const online = [
    t("Downloading a model: it comes from Hugging Face, or from the address in HF_ENDPOINT. Your Hugging Face token goes with it if you have set one."),
    c?.waitlist && t("Asking for a Cloud invite: your email and your note go to KittenML when you send the form."),
    t("Running a model in KittenML Cloud (with an API key, “Use in cloud”): your text, recordings, pictures and settings go to KittenML, with the key."),
    t("Installing or updating Multimodal.cpp: the files come from GitHub."),
    t("An app that uses this server can give a web address as an input. The server then fetches it."),
    t("Installing on an iPhone from the command line: your Apple ID and password go to Apple. Signing in can also use the server mac-ani.jkcoxson.com, which gets a device identifier and setup data, not the password. The tools come from GitHub, and the iPhone’s developer disk image can come from deviceboxhq.com."),
    desktop && t("This desktop app checks GitHub for a newer version of the engine."),
  ].filter(Boolean);
  return `<p>${t("Unless you run a model in KittenML Cloud, models run on this computer: your text, recordings and pictures are processed here. Results are kept in this browser.")}</p>
    <h3>${t("When something goes online")}</h3><ul>${online.map(line => `<li>${line}</li>`).join("")}</ul>
    <p>${counted ? t("This desktop app sends anonymous usage statistics to PostHog, under a random installation number: versions, downloads, which model and feature each request uses, its status, how long it takes and its size, your hardware and country code. Never your text, sound or pictures. You can turn this off under Help. “Report a problem” sends what it shows you, when you press Send.")
      : t("The page and the command line send no usage statistics.")}</p>`;
}
// The Settings screen holds what is not about one request. It takes the setup screen's place.
let held; // the room that the results in this browser take, once it is counted
let clearing = false; // Clear history asks first
const room = value => value instanceof Blob ? value.size : value && typeof value === "object" ? Object.values(value).reduce((sum, part) => sum + room(part), 0) : 0;
const clearable = () => S.takes.filter(take => take.done && !take.star);
async function countHistory() {
  try {
    held = room(await records("readonly", takes => takes.getAll())) + room(await records("readonly", (_, sounds) => sounds.getAll()));
  } catch { held = undefined; } // a browser that keeps nothing
  drawSetup();
}
// What the server's engine takes when the count is Automatic, for the model of each screen: those that are downloaded, if any.
let automatic = [];
async function countThreads() {
  const chosen = [...new Set(Object.keys(FIRST_MODEL).map(kind => S[kind].model))].filter(id => S.models.has(id));
  const here = chosen.filter(id => S.models.get(id).pulled), models = here.length ? here : chosen;
  automatic = (await Promise.all(models.map(async id => {
    const device = S.runOn[id] ? `?device=${encodeURIComponent(S.runOn[id])}` : "";
    const found = await api(`/v1/models/${encodeURIComponent(`${id}:${precisionOf(id).id}`)}/threads${device}`).then(reply => reply.json()).catch(() => ({}));
    return found.default ? t("{0}: {1}", S.models.get(id).name, found.default) : "";
  }))).filter(Boolean);
  drawSetup();
}
function threadsRow() {
  const most = S.computer.max_threads, chosen = threadCount();
  if (!most) return "";
  const counts = Array.from({length: most}, (_, i) => `<option${i + 1 === chosen ? " selected" : ""}>${i + 1}</option>`).join("");
  return `<label for="setup-threads">${t("Processor threads")}</label><select id="setup-threads" aria-describedby="threads-help"><option value="">${t("Automatic")}</option>${counts}</select>
    <p class="dim" id="threads-help">${automatic.length ? esc(t("Automatic takes, by model: {0}.", automatic.join(", "))) + " " : ""}${t("The count applies to what you start in this browser. A model in memory with another count loads again.")}</p>`;
}
async function openSettings(part) {
  closeMenu();
  clearing = false;
  setup = "settings";
  drawSetup();
  drawTabs();
  if (narrow.matches) side(false);
  const title = $(part ? `#settings-${part}` : "#setup-title");
  title?.focus({preventScroll: true});
  if (part) title?.scrollIntoView(); else $("main").scrollTo(0, 0);
  await Promise.all([countHistory(), countThreads()]);
}
// One command for another program, with the model that is chosen on Speech.
function exampleCommand() {
  const chosen = setupModel(), m = chosen?.pulled ? chosen : S.models.get(S.speech.model) ?? chosen;
  return m ? inShell(`${curlJson("/v1/audio/speech", {model: jobOf(m.id), input: "Hello from this computer.", response_format: "wav"})} -o hello.wav`) : "";
}
const settingsCard = (id, title, body) => `<section class="card" aria-labelledby="settings-${id}"><h2 id="settings-${id}" tabindex="-1">${title}</h2>${body}</section>`;
const commandBlock = text => `<div class="cmd"><pre dir="ltr" tabindex="0">${esc(text)}</pre><button type="button" class="chip" data-setup="copy">${t("Copy")}</button></div>`;
const out = (href, text) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${text}</a>`;
function screenHTML() {
  const c = S.computer, takes = clearable().length, example = exampleCommand();
  const memory = c.max_memory_gb && [t("Kept loaded"), esc(t("Models up to {0} together. A bigger one runs alone.", size(c.max_memory_gb * 1e9)))];
  const history = [t("History"), S.takes.length ? t("Results: {0}", S.takes.length) + (held ? `, ${size(held)}` : "") : t("Empty")];
  const disk = diskFacts();
  const clear = clearing ? `<p role="alert">${t("Delete the history in this browser ({0})? Favourites stay.", takes)}</p><div class="chips"><button type="button" class="chip danger" id="setup-clear-yes" data-setup="clear-yes">${t("Delete")}</button><button type="button" class="chip" id="setup-clear-no" data-setup="clear-no">${t("Keep")}</button></div>`
    : `<div class="chips">${setupButton("models", t("Manage models"))}<button type="button" class="chip" id="setup-clear" data-setup="clear"${takes ? "" : " disabled"}>${t("Clear history")}</button></div>`;
  const dark = document.documentElement.dataset.theme === "dark", source = esc(c.repository ?? ""); // the server names it: the page's own files hold no address
  return `<div class="page"><div class="head"><div><h1 id="setup-title" tabindex="-1">${t("Settings")}</h1></div></div>
    ${settingsCard("computer", t("This computer"), `<dl>${factRows([...computerFacts(), ...memory ? [memory] : []])}</dl>${threadsRow()}<div class="chips">${setupButton("open", t("Run setup again"))}</div>`)}
    ${settingsCard("storage", t("Storage"), `<dl>${factRows([disk[0], history, disk[1]])}</dl>${clear}`)}
    ${settingsCard("apps", t("Use from other apps"), `<p>${t("API address")}</p>${commandBlock(location.origin + "/v1")}${example ? `<p>${t("Example")}</p>${commandBlock(example)}` : ""}<p>${t("For coding agents, as in Claude Code:")}</p>${commandBlock("claude mcp add multimodal -- multimodal mcp")}`)}
    ${settingsCard("privacy", t("Privacy"), privacyHTML())}
    ${settingsCard("look", t("Theme and language"), `<div class="chips"><button type="button" class="chip" id="setup-theme" data-act="theme">${dark ? t("Switch to light") : t("Switch to dark")}</button><select id="setup-language" aria-label="${t("Interface language")}">${$("#ui-language").innerHTML.replace(`value="${document.documentElement.lang}"`, "$& selected")}</select></div>`)}
    ${settingsCard("about", t("About"), `<dl>${factRows([[t("Version"), c.version && esc(c.version)]])}</dl>${source ? `<p class="links">${out(source + "/tree/main/docs", t("Documentation"))} ${out(source, "GitHub")} ${out(source + "/blob/main/LICENSE", t("License"))} ${out(source + "/blob/main/NOTICE", t("Third-party notices"))}</p>` : ""}<p class="dim">${t("Each model has its own license. The Models screen names it.")}</p>`)}</div>`;
}
async function clearHistory() {
  clearing = false;
  const gone = clearable();
  takeAway(gone);
  await erase(gone).then(() => tabs?.postMessage(gone.filter(take => !S.takes.includes(take)).map(take => take.id))).catch(() => note(t("The browser could not keep this change.")));
  await countHistory();
  $("#settings-storage")?.focus({preventScroll: true});
}
function useSetup(act, button) {
  if (act === "settings") return openSettings();
  if (act === "open") { closeMenu(); return openSetup(true).then(() => { drawTabs(); $("main").scrollTo(0, 0); }); }
  if (act === "copy") return navigator.clipboard.writeText($("pre", button.parentElement).textContent).then(() => note(t("Copied.")), () => note(t("Select the text to copy it.")));
  if (act === "models") { closeSetup(); return location.hash = "models"; }
  if (act === "clear" || act === "clear-no") { clearing = act === "clear"; drawSetup(); return $(clearing ? "#setup-clear-no" : "#setup-clear")?.focus(); }
  if (act === "clear-yes") return clearHistory();
  if (act === "download") return downloadSetup([suggestion(button.dataset.task)]);
  if (act === "all") return downloadSetup(suggestions().filter(forAll));
  if (act === "cancel-all") return Promise.all(suggestions().map(one => jobOf(one.m.id, one.p)).filter(key => active(S.pulls[key])).map(key => pull(key, true)));
  if (act === "use") return useModel(button.dataset.task);
  if (act === "dismiss") { store.set("setup-model", ""); drawChosen(); return box.focus(); }
  if (act === "close") return closeSetup();
  endSetup();
  if (act === "other") browseModels("all");
  else location.hash = "create"; // skipped, or on while it downloads: the Playground
}
const TITLE = {speech: [t("Text to speech"), t("Choose a model and a voice to read your script."), t("Script")],
  transcription: [t("Speech to text"), t("Record with your microphone or choose a file."), t("Audio")],
  image: [t("Images"), t("Describe a picture, or add one to change it."), t("Prompt")],
  video: [t("Video"), t("Describe a short clip, or start from a frame."), t("Prompt")],
  music: [t("Music"), t("Describe a song and add its lyrics."), t("Description")],

  upscale: [t("Upscale"), t("Make pictures and videos larger."), t("Files")]};
function layout(kind) {
  const [title, about, input] = TITLE[kind], picture = kind in PICTURES, studio = $(".studio");
  $("#create .head h1").textContent = kind === "upscale" ? TITLE[S.screen][0] : title;
  $("#create .head .about").textContent = about;
  $("#left h2").textContent = input;
  swap($("#switch"), S.page in TALK && talking().length > 1 ? talking().map(([page, name]) => `<a href="#${page}" id="at-${page}"${here(page)}>${name}</a>`).join("") : "");
  if (studio.dataset.kind !== kind) $("#settings").open = !picture && !narrow.matches;
  studio.dataset.kind = kind;
  studio.classList.toggle("io", picture);
  studio.classList.toggle("play", !picture);
  // Keep the tab order in step with the media layout: preview, prompt, model, Generate.
  const first = picture ? $("#output") : $("#left");
  if (studio.firstElementChild !== first) studio.prepend(first);
  if (picture) $("#alert").before($("#bar"));
  else $("#left").append($("#bar"));
  if (kind === "speech") sheet.append($("#voices")); else { sheet.togglePopover(false); $("#bar").before($("#voices")); }
  if (picture) {
    $("#media-options").append($("#voices"), $("#settings"));
    $("#media-options").hidden = false;
    $("#output .ph h2").textContent = S.screen === "image" ? t("Canvas") : t("Video preview");
  } else {
    $("#media-options").hidden = true;
    if (kind === "speech") $("#output").before($("#settings"));
    else studio.append($("#settings"));
  }
  $("#stage").dataset.empty = kind === "video" ? t("Your clip appears here") : kind === "image" ? t("Your picture appears here") : t("The larger file appears here");
  if (picture) $("#output").append($("#player"));
  else (kind === "transcription" ? $("#paper") : $("#bar")).before($("#player"));
}
// The editor accepts input while the catalog and saved takes are loading.
function claimDraft() {
  if (S.typing) return;
  const kind = PAGES[location.hash.slice(1).split("/")[0]]?.[1];
  S.typing = kind in ASK ? kind : "speech";
}
if (box.value) claimDraft();
function switchDraft(kind) {
  if (S.typing === kind) return;
  if (S.typing) S[S.typing].text = box.value;
  S.typing = kind;
  box.value = S[kind].text ?? "";
}
function show(kind) { // every kind shares one layout
  if (S.kind !== kind) hush();
  const swapped = (kind === "music") !== (S.kind === "music");
  S.kind = kind;
  box.hidden = false; // until the model of the screen is known to take no words
  for (const el of $$("[data-for]")) el.hidden = !el.dataset.for.split(" ").includes(kind);
  switchDraft(kind);
  box.placeholder = ASK[kind] ?? "";
  box.setAttribute("aria-label", box.placeholder);
  openLibrary();
  if (swapped) drawTakes();
  if (kind in PICTURES) drawTiles();
  $("#create").setAttribute("aria-label", PAGES[S.page][0]);
  layout(kind);
  $("#results").hidden = kind in PICTURES && !S.takes.some(t => screenOf(t) === S.screen);
  grow();
  drawBox();
  select(current(), S.screen);
  tick();
  // Files that waited for a download which ended while another screen was open.
  if (kind === "transcription" && S.files.length && !S.files.cloud && !S.transcription.job && ready(S.model, false)) useFiles(S.files);
}
function route() {
  S.deviceChange?.controller.abort();
  asking = false;
  let [page, mode] = location.hash.slice(1).split("/");
  const left = S.page;
  if (page === "upscale") { window.history.replaceState(null, "", "#images/upscale"); [page, mode] = ["images", "upscale"]; } // an old link
  S.page = page in PAGES && offered(PAGES[page][1]) ? page : pages()[0][0];
  if (left !== S.page) { S.refused = null; if (left !== "models") S.problem = null; } // what went wrong there was seen there
  S.asking = null;
  closeMenu();
  if (lineEditor.open) lineEditor.close();
  if (S.page !== "create") { quiet(); stopMic(); }
  if (S.page !== "transcribe") cancelOpening();
  if (S.page !== "video") $("#stage video")?.pause();
  document.title = `${PAGES[S.page][0]} | Multimodal.cpp`;
  $("#create").hidden = S.page === "models";
  $("#models").hidden = S.page !== "models";
  showRecording();
  $("#where").textContent = S.page in TALK ? t("Playground") : PAGES[S.page][0];
  if (narrow.matches) side(false);
  if (S.page === "models") { drawTarget(); sheet.togglePopover(false); document.body.append($("#player")); drawSettings(); drawModels(); drawPlayer(); } else {
    const kind = PAGES[S.page][1], pictures = kind === "image" || kind === "video";
    if (pictures) S.media = kind;
    show(pictures && (mode === "upscale" || !list(kind).length) && list("upscale").length ? "upscale" : kind);
  }
  drawTabs();
  drawChosen();
}
// Like following a link, but done at once: what comes next fills the form that is then on show.
const openHash = hash => { if (location.hash.slice(1) !== hash) { window.history.pushState(null, "", "#" + hash); route(); } };
const hush = () => { audio.pause(); endLive(); quiet(); };
const note = text => { const el = $("#note"); el.textContent = text; clearTimeout(note.timer); note.timer = setTimeout(() => el.textContent = "", 3000); };
const only = (query, button) => { for (const el of $$(query)) el.setAttribute("aria-pressed", el === button); };
async function restore(take, edit) { // the model and settings a result was made with
  const {voice} = take.values;
  if (!S.models.has(take.model)) return note(t("That model is not in this version."));
  if (take.cloud && !cloud.opened) return note(t("Open KittenML Cloud from the model list first."));
  cancelStartupForModelChange(take.model);
  if (micOpen()) return note(t("Stop the recording first."));
  if (!edit && take.ref && !sameSound(take)) return note(lostSound(take));
  if (S.ref && S.saved.includes(voice)) return note(t("Save the new recording first, or remove it."));
  const tag = take.key.slice(take.model.length + 1);
  // Download and generate reads the editor after the download, which may contain a different script.
  if (!edit && !take.cloud && (box.value || take.kind === "music") && !has(take.model, tag))
    return note(take.kind === "music" ? t("Download {0} in Models, then try again.", take.key) : t("Download {0} in Models, then try Say it again. Your draft is unchanged.", take.key));
  const moved = !take.cloud && await useDevice(take.model, take.device);
  if (!take.cloud && moved === false) return;
  S.picked[take.model] = tag;
  S.values[take.model] = {...take.values};
  S.preset = "";
  if (take.kind === "speech" && !take.cast) S.format = take.format; // a play is always WAV
  where(take.model, !!take.cloud);
  if (await choose(take.model) === false) return;
  if (S.manifests[take.model]) tidy(S.manifests[take.model]);
  const lost = S.manifests[take.model] && [voice, ...(take.cast ?? []).map(line => line.voice)].find(name => gone(S.manifests[take.model], name));
  if (lost) { if (lost === voice) delete S.values[take.model].voice; note(t("The voice {0} was deleted.", lost) + (moved ? " " + moved : "")); }
  drawBox();
  return edit || !lost;
}
const fileName = (name, type) => `${name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "result"}.${type}`;
function download(blob, name, type) {
  // Firefox looks into the file and names Ogg sound .ogx, unless the type says that it is only bytes.
  const bytes = /^(opus|og[ag])$/i.test(type) ? new Blob([blob], {type: "application/octet-stream"}) : blob;
  const a = document.createElement("a"), url = a.href = URL.createObjectURL(bytes);
  a.download = fileName(name, type);
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
// The speech model, voice and settings as they are chosen now, to put back after a run with a result's own.
function choice(used) {
  const model = S.speech.model, values = S.values[used], picked = S.picked[used], device = S.runOn[used], cloud = S.speech.cloud, {preset, format} = S;
  return async () => {
    S.values[used] = values;
    S.picked[used] = picked;
    Object.assign(S, {preset, format});
    if (S.runOn[used] !== device) await useDevice(used, device ?? "");
    S.speech.cloud = cloud;
    if (model !== used && await choose(model) === false) return;
    drawBox();
  };
}
async function useTool(take, tool) {
  if (take.kind in PICTURES && usePicture(take, tool)) return;
  if (tool === "play") { if (S.on !== take.id) select(take); toggle(take); }
  else if (tool === "select") select(take);
  else if (tool === "star") favour(take);
  else if (take.kind === "transcription" && tool === "again") again(take);
  else if (take.kind === "transcription" && tool === "clear-transcript") {
    if (!take.done || S.transcription.job || S.transcription.opening || S.editing != null || current() !== take) return;
    if (now.take?.kind === "transcription") setSound(null, null);
    select(undefined, "transcription");
    ($("#mic-action button:enabled") ?? $("#file"))?.focus();
  }
  else if (take.kind === "transcription" && tool === "edit") { S.editing = S.editing ? null : take.id; drawPaper(); drawPlayer(); if (S.editing) $("#paper [data-line]").focus({preventScroll: true}); }
  else if (tool === "copy") navigator.clipboard.writeText(copyText(take)).then(() => note(t("Copied.")), () => note(t("The browser did not allow copying.")));
  else if (take.kind === "transcription" && tool === "save") { if (S.menu === "save") closeMenu("save"); else openMenu("save"); }
  else if (tool === "again" && !S.job) {
    const back = choice(take.model);
    if (!await restore(take) || inCloud(take.model) !== !!take.cloud) return; // moved meanwhile
    if (take.kind === "music") return ready(S.model, false) ? compose(take) : $("#go")?.focus();
    if (!has(S.model, tagOf(S.model)) || (!take.cloud && blocked(precisionOf(S.model)))) {
      if (box.value) return note(t("Check this model in Models, then try Say it again. Your draft is unchanged."));
      giveBack("speech", take.text);
      $("#go")?.focus();
    }
    else { // either one has taken what it needs before it returns
      if (take.lineEdit) speakEditable(take.text, {lines: take.cast, tail: take.lineEdit.tail});
      else speak(take.text);
      await back();
    }
  }
  else if (tool === "edit") { if (await restore(take, true)) { location.hash = pageOf(take.kind); box.value = take.text; if (take.kind === "music") $("#lyrics").value = take.lyrics; grow(); box.focus(); } }
  else if (tool === "save") {
    if (emptyLines(take)) return;
    const sound = await soundOf(take).catch(() => null);
    if (!sound) return missing(take, t("This sound is no longer in the browser."));
    download(sound, take.text.slice(0, 40), take.format);
  }
  else if (tool === "voice") keepVoice(take);
  else if (tool === "code") { if (S.menu === "code") return closeMenu("code"); try { await manifest(take.model); openMenu("code"); } catch (error) { note(error.message); } }
  else if (tool === "bin" || tool === "keep") { S.asking = tool === "bin" ? take.id : null; drawPlayer(); $(tool === "bin" ? "#tool-keep" : "#tool-bin").focus(); }
  else if (tool === "delete") discard([take]);
  else if (tool === "close") { hush(); setSound(null, null); $("#models button")?.focus(); }
}
// Another tab says what was deleted there: results leave this list too, and after a model the page looks again.
const tabs = "BroadcastChannel" in window ? new BroadcastChannel("deleted-results") : null;
// Another tab made a result: it is listed here too, and what is chosen here stays.
async function takeIn() {
  const kept = (await records("readonly", takes => takes.getAll()).catch(() => [])).map(withoutInputs);
  const fresh = kept.filter(take => take.done && !S.takes.some(t => t.id === take.id));
  if (!fresh.length) return;
  S.takes = [...S.takes, ...fresh].sort((a, b) => a.id - b.id);
  drawTakes();
  if (S.page === "models") return;
  if (S.kind in PICTURES) { drawTiles(); $("#results").hidden = !S.takes.some(t => screenOf(t) === S.screen); }
  else if (S.kind === "transcription") drawVoices();
}
if (tabs) tabs.onmessage = ({data}) => data === "results" ? takeIn() : data === "models" ? refresh().then(drawPulls) : takeAway(S.takes.filter(take => take.done && data.includes(take.id)));
// The file of a result cannot be found. If the whole result is gone, its row goes as well.
async function missing(take, words) {
  note(words);
  if (await records("readonly", takes => takes.getKey(take.id)).catch(() => take.id) === undefined) takeAway([take]);
}
function discard(gone) {
  takeAway(gone);
  erase(gone).then(() => tabs?.postMessage(gone.filter(take => !S.takes.includes(take)).map(take => take.id))).catch(() => {});
}
function takeAway(gone) {
  for (const take of gone) {
    if (now.take === take) setSound(null, null);
    if (live.take === take) endLive();
    if (S.speech.job?.take === take) S.speech.job.stop.abort();
    if (S.music.job?.take === take) S.music.job.stop.abort();
    forgetUnsaved(take);
    row(take)?.remove();
  }
  const open = gone.includes(current());
  S.takes = S.takes.filter(t => !gone.includes(t));
  if (open) select(S.takes.findLast(t => screenOf(t) === S.screen), S.screen);
  drawEmpty();
  if (S.kind === "transcription") drawVoices(); // the count of transcripts
}

document.addEventListener("click", async event => {
  const spot = !event.target.closest("[data-tip]") && event.target.closest("[data-at]"), button = event.target.closest("button");
  if (spot && getSelection().isCollapsed) return play(current(), Number(spot.dataset.at)); // a word or a line of a transcript
  if (!button) return;
  const d = button.dataset, el = button.closest("[id^='t-']"), take = el ? S.takes.find(t => "t-" + t.id === el.id) : d.tool && current();
  if (d.setup) return useSetup(d.setup, button);
  if (d.act === "privacy") return openSettings("privacy");
  if (button.id === "media-jump" || button.id === "media-return") {
    const back = button.id === "media-return", target = back ? $("#media-jump") : $("#media-options");
    target?.focus({preventScroll: true});
    target?.scrollIntoView({block: back ? "center" : "start"});
    return;
  }
  if (changingDevice(S.model) && ["speak", "speak-lines", "create", "compose", "pull-go", "record"].includes(d.act)) return;
  if (d.hardware !== undefined) return selectHardware(button);
  if (d.howModel) return showHow(d.howModel, d.howCloud === "on");
  if (d.howClose !== undefined) return howDialog.close();
  if (d.howCatalog) {
    howDialog.close();
    return browseModels(S.models.get(d.howCatalog).kind, d.howCatalog);
  }
  if (d.howCopy !== undefined) {
    const code = button.previousElementSibling;
    try { await navigator.clipboard.writeText(code.textContent); button.textContent = t("Copied"); }
    catch { getSelection().selectAllChildren(code); button.textContent = t("Selected"); }
    return;
  }
  if (d.howUse) {
    howDialog.close();
    const remote = d.howCloud === "on";
    if (remote && (!cloud.opened || !cloud.models.has(d.howUse))) return note(t("Open KittenML Cloud from the model list first."));
    where(d.howUse, remote);
    if (S.page === "models") return use(d.howUse, remote);
    await pickModel(d.howUse);
    drawBox(); drawEmpty(); $("#c-model")?.focus();
    return;
  }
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
  else if (d.sanoPull) { const key = sanoVoiceKey(`sano:${tagOf("sano")}`, d.sanoPull); await pull(key); syncSanoCards(); }
  else if (d.hear) hearVoice(S.manifests[S.model], button);
  else if (d.voice && blending(S.manifests[S.model])) { blendVoice(S.manifests[S.model], d.voice); drawDock(); drawCast(); drawSettings(); }
  else if (d.voice) {
    if (S.model === "sano" && !sanoVoicePull(`sano:${tagOf("sano")}`, sanoDevice(), d.voice, sanoInventory ?? [])) return;
    const copied = dropCopy(S.manifests[S.model]);
    (S.values[S.model] ??= {}).voice = d.voice;
    if (copied) drawBox(); else { only("[data-voice]", button); drawDock(); drawCast(); }
    drawSettings();
    sheet.togglePopover(false);
    $("#c-voice")?.focus();
  }
  else if (d.pick) { where(d.pick, !!d.cloud); await pickModel(d.pick); closeMenu(); drawBox(); drawEmpty(); $("#c-model").focus(); }
  else if (d.catalog) browseModels(S.kind, d.catalog);
  else if (d.act === "more-models") browseModels(S.kind);
  else if (d.act === "all-matches") browseModels("all", "", S.menu === "model" ? $("#model-find").value : S.find);
  else if (d.act === "clear-model-search") {
    const field = S.menu === "model" ? $("#model-find") : $("#find");
    field.value = "";
    field.dispatchEvent(new Event("input", {bubbles: true}));
    field.focus();
  }
  else if (d.suggest) { if (modelSuggestion(S.kind)?.id === d.suggest) await pickModel(d.suggest); drawBox(); $("#c-model")?.focus(); }
  else if (d.usePrecision) { // as if it were chosen in the list beside the model
    const list = document.getElementById("p-" + S.model);
    list.value = d.usePrecision;
    list.dispatchEvent(new Event("change", {bubbles: true}));
    $("#c-model")?.focus();
  }
  else if (d.act === "save-memory") { (S.values[S.model] ??= {}).offload = true; S.problem = null; drawBox(); $("#go")?.focus(); }
  else if (d.act === "suggest-dismiss") { S[S.kind].suggestionDismissed = true; drawDock(); $("#c-model")?.focus(); }
  else if (d.open) use(d.open, !!d.cloud);
  else if (d.filter) { S.exactModel = ""; S.filter = d.filter; only("[data-filter]", button); drawRows(); }
  else if (d.pull) pull(d.pull);
  else if (d.cancel) { S.after = null; pull(d.cancel, true); }
  else if (d.ask) { S.asking = d.ask; drawRows(); document.getElementById("b-" + d.ask).focus(); }
  else if (d.delete) { button.disabled = true; remove(d.delete); }
  else if (d.act === "keep") { const key = S.asking; S.asking = null; drawRows(); (document.getElementById("x-" + key) ?? document.getElementById("b-" + key))?.focus(); }
  else if (d.act === "cloud-open") {
    await openCloud();
    if (!cloud.key || cloud.problem) { asking = true; closeMenu(); drawCloud(); $("#cloud-key")?.focus(); }
    else $("#menu [data-cloud]")?.focus(); // the menu was drawn again, with Cloud's models
  }
  else if (d.act === "cloud-deploy") deploy(); // safe to ask twice
  else if (d.act === "cloud-forget") { asking = false; forgetKey(); stopCloud(); for (const kind in FIRST_MODEL) S[kind].cloud = false; cloud.changed(); }
  else if (d.act === "cloud-later") { asking = false; drawCloud(); $("#c-model")?.focus(); }
  else if (d.act === "cloud-here") { asking = false; stopCloud(S.kind); S[S.kind].cloud = false; cloud.changed(); }
  else if (d.act === "speak") { sent = draft(); speak(); }
  else if (d.act === "speak-lines") speakEditable();
  else if (d.act === "create") { sent = draft(); create(); }
  else if (d.act === "compose") compose();
  else if (d.act === "use-codes") useCodes(current());
  else if (d.act === "copy-codes") copyCodes(current());
  else if (d.act === "cancel-all") { cancelAll(); if (matchMedia("(pointer:fine)").matches) box.focus(); }
  else if (d.shape) pickSize(S.manifests[S.model], d);
  else if (d.unref) { const [role, i] = d.unref.split(" "); unref(S.kind, role, Number(i)); drawBox(); $("#refs input")?.focus(); }
  else if (d.unhold) { unhold(Number(d.unhold)); $("#file")?.focus(); }
  else if (d.act === "compare") useFiles([]);
  else if (d.act === "record") record();
  else if (d.act === "cancel-record") { cancelOpening(); drawBox(); }
  else if (d.act === "stop") S.job?.stop.abort();
  else if (d.act === "pull-go") {
    S.problem = null;
    const key = jobOf(S.model);
    S.after = {key, kind: S.kind, ...S.model === "sano" && {device: S.runOn.sano ?? ""}};
    if (S.kind in PICTURES) S.after = asked() && $("#after-download:not([hidden])") ? {key, kind: S.kind, sameDraft: sameDraftAfterDownload()} : null;
    if (S.kind === "speech") openLive(S.manifests[S.model].outputs.sample_rate);
    pull(key);
  }
  else if (d.copy) pickVoice(d.copy, S.manifests[S.model]);
  else if (d.voices) useVoices(d.voices, S.manifests[S.model]);
  else if (d.unload) unload(d.unload, d.device).catch(error => note(error.message));
  else if (d.act === "unload") Promise.all(S.loaded.models.filter(m => m.state === "idle").map(m => unload(m.id))).catch(error => note(error.message));
  else if (d.act === "theme") { theme(true); drawSetup(); }
  else if (d.act === "side") side(!document.body.classList.contains("side"));
  else if (d.place) goTo(d.place);
  else if (d.preset) usePreset(d.preset);
  else if (d.act === "preset-keep" || d.act === "preset-delete") keepPreset(d.act === "preset-delete");
  else if (d.act === "defaults") { const {voice, text_encoder} = S.values[S.model]; S.values[S.model] = {...voice && {voice}, ...text_encoder && {text_encoder}}; S.preset = ""; drawBox(); $("#preset")?.focus({preventScroll: true}); }
  else if (d.act === "earlier") { S.shown += 50; drawTakes(); }
  else if (d.act === "use-settings") useSettings(Number(d.i));
  else if (d.act === "box-add") { const m = S.manifests[S.model]; addBox(m); drawSettings(); $(`#box-${S.values[m.id].boxes.length - 1}`).focus(); }
  else if (d.act === "box-delete") { removeBox(S.manifests[S.model], Number(d.row)); drawSettings(); $("#box-add").focus(); }
  else if (d.act === "copy") navigator.clipboard.writeText($("pre", menu).textContent).then(() => note(t("Copied.")), () => note(t("Select the text to copy it.")));
});
document.addEventListener("input", ({target: el}) => {
  const name = el.dataset.param;
  $(".beside")?.remove(); // it is being corrected
  if (el === box) { claimDraft(); grow(); }
  else if (el.dataset.line) correct(el);
  else if (el.id === "volume") setVolume(Number(el.value) / 100);
  else if (el.id === "look") search(el.value);
  else if (el.dataset.box) {
    const [i, side] = el.dataset.box.split(" ").map(Number), row = el.closest(".place");
    setBox(S.manifests[S.model], i, side, el.value);
    if (side === undefined) { const name = el.value || i + 1; row.setAttribute("aria-label", name); $("button", row).setAttribute("aria-label", t("Remove {0}", name)); }
  }
  else if (el.id === "frames") {
    const length = lengthOf(S.manifests[S.model], el.value);
    $("output", el.parentNode).textContent = length;
    el.setAttribute("aria-valuetext", length);
  }
  else if (el.id === "model-find") {
    const list = $("#model-list");
    list.innerHTML = modelChoices(el.value);
    list.scrollTop = 0;
  }
  else if (el.id === "find") { S.exactModel = ""; S.find = el.value; drawRows(); }
  else if (el.id === "go-to") { $("#places").innerHTML = drawPlaces(el.value); markPlace(0); }
  else if (el.id === "voice-find") filterVoices(el.value);
  else if (el.id === "ref-text") S.refText = el.value;
  else if (el.id === "voice-name") S.ref.title = el.value;
  else if (name) {
    if (el.id === "f-language" && $("#language-code")) {
      const code = $("#language-code");
      code.parentNode.hidden = !el.selectedOptions[0]?.hasAttribute("data-custom");
      if (!code.parentNode.hidden) {
        code.value = value(S.manifests[S.model], "language");
        code.focus();
        code.select();
        return;
      }
    }
    const m = S.manifests[S.model], quiet = m && leavesOutSilence(m), other = otherSide[name];
    const unworded = name === "align_text" && m && !String(value(m, name)).trim();
    if (S.values[S.model]?.[other]) S.values[S.model][other] = value(m, other); // what its field shows, or a size kept for other hardware holds this side back too
    (S.values[S.model] ??= {})[name] = el.type === "checkbox" ? el.checked : el.type === "range" ? Number(el.value) : el.value;
    if (S.kind === "speech") $("#speech-reset").disabled = false;
    if (name === "align_text" && m && unworded !== !String(value(m, name)).trim()) { S.problem = null; drawDock(); } // the microphone waits for words
    showNeeds(S.manifests[S.model]);
    const shown = $("output", el.parentNode);
    if (shown) shown.textContent = el.value;
    if (Object.values(m?.params ?? {}).some(p => p.needs === name) || m && extrasOf(m).some(x => x.param === name)) { drawBox(); $("#f-" + name)?.focus({preventScroll: true}); } // also the download that the value needs
    else if (m && quiet !== leavesOutSilence(m)) { // the tick of another setting follows; this one is still being typed in
      const fresh = document.createElement("template");
      fresh.innerHTML = settingsHTML(m);
      $("#asr-options").replaceWith(fresh.content.querySelector("#asr-options"));
    }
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
  if (swapping) return;
  if (el.type === "number" && el.dataset.param) el.value === "" ? el.value = value(S.manifests[S.model], el.dataset.param) : fit(el);
  else if (el.type === "number" && el.dataset.box) leaveBox(S.manifests[S.model], ...el.dataset.box.split(" ").map(Number), el);
  if (el.id === "ref" && el.files[0]) useRecording(el.files[0]);
  else if (el.id === "file" && el.files[0]) { const files = [...el.files]; el.value = ""; useFiles(files); }
  else if (el.id === "format") S.format = el.value;
  else if ("speaks" in el.dataset) {
    const m = S.manifests[S.model];
    (S.values[m.id] ??= {}).voice = speaker(m, el.value);
    S.blend = false;
    drawBox();
  }
  else if (el.id === "blend-on") {
    const m = S.manifests[S.model];
    if (!el.checked) (S.values[m.id] ??= {}).voice = partsOf(value(m, "voice"))[0];
    S.blend = el.checked;
    drawVoices();
    drawDock();
    $("#blend-on").focus({preventScroll: true});
  }
  else if (el.id === "image-preview" || el.id === "video-preview") setPreview(el.checked);
  else if (el.id === "speed") { audio.defaultPlaybackRate = audio.playbackRate = Number(el.value); store.set("speed", el.value); handOver(); } // the default one stays for the next take
  else if (el.id === "stream") {
    const m = S.manifests[S.model];
    if (redoes(m, value(m, "retry_badcase"))) store.set("stream-" + m.id, el.checked ? "on" : "");
    else { S[S.kind].stream = el.checked; store.set(S.kind + "-stream", el.checked ? "" : "off"); }
  }
  else if (el.dataset.ref && el.files.length) addRefs([...el.files], el.dataset.ref);
  else if (el.id === "cutout-files" && el.files.length) { const files = [...el.files]; el.value = ""; imagesWith(remover(), files); }
  else if (el.id === "upscale-files" && el.files.length) { const files = [...el.files]; el.value = "";
    while (S.upscale.refs.image?.length) unref("upscale", "image", 0); // a new batch; Add pictures or videos adds to it
    openHash(hashOf("upscale", S.screen)); addRefs(files); }
  else if (["size", "frames", "count"].includes(el.id)) pickSize(S.manifests[S.model], {[el.id]: el.value});
  else if (S.kind in PICTURES && ["fps", "height", "width"].includes(el.dataset.param)) { // Shape, Size and Length follow; redrawing Create would eat the click that ends the typing
    const shapes = $("#voices").cloneNode();
    shapes.innerHTML = drawShapes(S.manifests[S.model]);
    renew($("#voices"), shapes);
    layBoxes(S.manifests[S.model]);
    if ($("#f-height")) $("#f-height").value = value(S.manifests[S.model], "height"); // a wide video may have lowered it
  }
  else if (el.dataset.precision) {
    const id = el.dataset.precision, transcribing = S.kind === "transcription" && S.model === id;
    if (transcribing && recordingNow()) { // the recording on screen is sent with the precision it started with
      el.value = tagOf(id);
      return note(t("Stop the recording first, then change the precision."));
    }
    S.picked[id] = el.value;
    drawPulls();
    const beside = el.closest("#fields");
    drawSettings(); // the text encoders and the languages of this precision
    if (beside) $("#fields [data-precision]")?.focus();
    if (S.model === id && (S.page === "create" || S.kind in PICTURES)) drawVoices(); // its voices, or the files that it takes
    if (transcribing) precisionChosen();
  } else if (el.dataset.encoder) {
    const id = el.dataset.encoder, set = S.values[id] ??= {};
    if (el.value === precisionAt(id, tagOf(id)).text_encoder) delete set.text_encoder; else set.text_encoder = el.value;
    drawPulls();
    drawSettings(); // the sizes under Precision
  } else if (el.dataset.param === "audio" && S.kind === "video") drawDock();
  else if (el.dataset.runOn) changeDevice(el.dataset.runOn, el.value, !!el.closest("#fields"));
  if (S.kind === "transcription" && S.manifests[S.model]) { drawDrop(); drawRecorder(S.manifests[S.model], active(S.pulls[keyOf(S.model)])); }
  const choice = $("#stream-row"); // the file type and the precision decide whether it shows
  if (choice) {
    choice.hidden = !streamShown(S.manifests[S.model]);
    $("#stream").checked = streamOn(S.manifests[S.model]); // turning retry_badcase on or off moves it
  }
  if (el.id === "f-offload") drawDock(); // whether the model fits
});
async function changeDevice(id, device, beside) { // `beside`: chosen in the settings panel
  const changed = await useDevice(id, device);
  if (S.model === id && !changingDevice(id)) {
    drawSettings();
    if (S.page === "create" || S.kind in PICTURES) drawVoices();
    if (beside && changed !== false && S.page !== "models") $("#fields [data-run-on]")?.focus();
  }
  if (changed) {
    const name = S.models.get(id).name;
    note(device ? t("{0} loads on {1} with the next request.", name, deviceName(device))
                : t("{0} loads on the server's own choice of hardware with the next request.", name));
  }
}
$("form", lineEditor).addEventListener("submit", event => {
  event.preventDefault();
  const draft = lineDraft, text = lineText.value.replace(/\s*\n\s*/g, " ").trim();
  if (!text) {
    lineText.setCustomValidity(t("Enter the words for this line."));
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
document.addEventListener("focusin", event => {
  if (S.menu === "hardware" && !menu.contains(event.target) && event.target.id !== "run-target") closeMenu();
});
document.addEventListener("pointerdown", event => {
  if (S.menu && !menu.contains(event.target) && !event.target.closest("[data-menu]")) closeMenu();
  startDrag(event);
});
document.addEventListener("pointermove", moveDrag);
for (const type of ["pointerup", "pointercancel"]) document.addEventListener(type, event => {
  const i = endDrag(event);
  if (i === undefined) return;
  drawSettings();
  $(`#box-${i}`).focus();
});
narrow.addEventListener("change", () => side(false));
document.addEventListener("pointerup", event => {
  const el = event.target.closest(".wave"), take = el && current();
  if (!take?.done) return;
  const {left, width} = el.getBoundingClientRect();
  play(take, Math.max(0, Math.min(.999, (event.clientX - left) / width)) * take.seconds);
});
document.addEventListener("keydown", event => {
  if (event.target.closest?.("#access-dialog")) return;
  if (howDialog.open) return;
  if (event.key === "Enter" && event.target.id === "preset") return keepPreset(false);
  if (event.key.toLowerCase() === "k" && (event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey) {
    event.preventDefault();
    if (S.menu === "go") return closeMenu("go");
    S.back = S.menu && menu.contains(document.activeElement) ? opener(S.menu) : document.activeElement;
    return openMenu("go");
  }
  if (S.menu === "hardware" && menu.contains(event.target) && ["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    const items = $$("#menu [data-hardware]:enabled, #menu [data-setup]"), step = event.key === "ArrowDown" ? 1 : -1;
    if (!items.length) return;
    const index = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1 : (items.indexOf(event.target) + step + items.length) % items.length;
    return items[index]?.focus();
  }
  if (S.menu === "model" && menu.contains(event.target) && !event.isComposing) {
    const search = $("#model-find"), choices = $$("#model-list [data-pick], #model-list [data-catalog], #model-list [data-act]");
    if (event.target === search && event.key === "Enter") {
      event.preventDefault();
      if (search.value.trim()) choices.find(el => !el.dataset.act || el.dataset.act === "all-matches")?.click();
      return;
    }
    if (["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      const items = [search, ...choices, $('[data-act="more-models"]', menu)];
      const index = items.indexOf(event.target.closest(".model-choice")?.firstElementChild ?? event.target);
      items[(index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
      return;
    }
  }
  if (event.target.id === "go-to" && event.key === "Enter" && !event.isComposing) { event.preventDefault(); return goTo($$("#places button").findIndex(el => el.ariaSelected === "true")); }
  if (event.target.id === "go-to" && ["ArrowDown", "ArrowUp"].includes(event.key)) { event.preventDefault(); return markPlace(event.key === "ArrowDown" ? 1 : -1); }
  const slider = event.target.closest?.(".wave"), by = {ArrowLeft: -2, ArrowRight: 2}[event.key];
  if (event.key === "Escape" && S.menu) closeMenu(S.menu);
  else if (event.key === "Escape" && narrow.matches && document.body.classList.contains("side")) { side(false); $("#side").focus(); }
  else if (event.target.id === "voice-name" && event.key === "Enter") { event.preventDefault(); $("#voice-save").click(); }
  else if (event.target.id === "voice-new-name" && event.key === "Enter" && !event.isComposing) { event.preventDefault(); $("#voice-rename").click(); }
  else if (event.target.id === "voice-new-name" && event.key === "Escape") { event.preventDefault(); $("[data-voices=keep]").click(); } // the sheet stays open
  else if (slider && by) { const take = current(); event.preventDefault(); if (take?.done) play(take, Math.max(0, Math.min(take.seconds - .05, position(take) + by))); }
  // Without a text box (background removal, upscaling), Enter starts from the page, the files and the settings.
  else if ((bare() || S.kind === "upscale") && S.page === pageOf(S.kind) && event.key === "Enter" && !event.isComposing && !event.repeat && asked()
    && (event.target === document.body || event.target.matches("#refs input, #fields input")) && matchMedia("(pointer:fine)").matches) {
    event.preventDefault();
    const go = $("#go");
    if (!changingDevice(S.model) && (go?.dataset.act === "create" || go?.dataset.howModel)) go.click();
  }
  // Enter sends and Shift+Enter starts a line. A phone keyboard has no Shift+Enter, so there Enter starts a line.
  // Enter can also open setup instructions. Downloads still require the button itself.
  else if (event.target === box && event.key === "Enter" && !event.shiftKey && !event.isComposing && matchMedia("(pointer:fine)").matches) {
    event.preventDefault();
    if (event.repeat || changingDevice(S.model)) return;
    const go = $("#queue-speech") ?? $("#go");
    const running = S.kind === "speech" ? S.speech.job || speechQueue.some(item => !item.error) : picturesBusy();
    if (running && draft() === sent) return;
    if (["speak", "create", "compose"].includes(go?.dataset.act) || go?.dataset.howModel) go.click();
  }
});
// A recording can be dropped anywhere. Any other drop is ignored, so that the browser does not leave the page to open it.
for (const type of ["dragover", "dragleave", "drop"]) document.addEventListener(type, event => {
  const m = S.manifests[S.model], file = event.dataTransfer.types.includes("Files"), sound = event.dataTransfer.files[0];
  if (file) event.preventDefault();
  if ($("#access-dialog").open || howDialog.open) {
    $("#left").classList.remove("over");
    return;
  }
  $("#left").classList.toggle("over", type === "dragover" && file);
  if (type !== "drop" || !sound || !m || S.page === "models" || setup) return;
  if (S.kind in PICTURES) addRefs([...event.dataTransfer.files]); else if (S.kind === "transcription") useFiles([...event.dataTransfer.files]); else if (S.kind === "speech" && isTextFile(sound)) openText(sound); else if (refRole(m)) useRecording(sound);
});
document.addEventListener("paste", event => {
  const files = event.clipboardData?.files;
  if (!files?.length) return;
  if ($("#access-dialog").open || howDialog.open) return event.preventDefault();
  if (S.kind in PICTURES && S.page !== "models") addRefs([...files]);
});
// The keyboard of a phone changes the size too, and must not close the menu someone types in.
addEventListener("resize", () => { if (S.menu && (matchMedia("(pointer:fine)").matches || !menu.contains(document.activeElement))) closeMenu(); grow(); });
const sheet = $("#voice-sheet");
sheet.addEventListener("toggle", ({newState}) => {
  if (newState === "open") {
    const search = $("#voice-find");
    if (search.value) { search.value = ""; filterVoices(""); }
    const chosen = $('#voices [aria-pressed="true"]');
    chosen?.scrollIntoView({block: "nearest"});
    // A keyboard goes on inside the sheet. A touch screen gets no search focus: that would raise its keyboard.
    (matchMedia("(pointer:fine)").matches && !search.hidden ? search : chosen)?.focus({preventScroll: true});
  }
  else {
    stopMic(); quiet(); stopSample(); // a microphone does not go on where nobody sees it
    if (document.activeElement === document.body || sheet.contains(document.activeElement)) $("#c-voice")?.focus({preventScroll: true}); // the button that opened it was redrawn
  }
});
// In the voice list, Enter in the search takes the first match and the arrows move between voices.
sheet.addEventListener("keydown", event => {
  if (event.isComposing) return;
  const search = $("#voice-find"), cards = $$("[data-voice]").filter(card => !card.hidden), at = cards.indexOf(event.target);
  if (event.target === search) {
    const first = cards.find(card => !card.disabled);
    if (event.key === "Enter") { event.preventDefault(); if (search.value.trim()) first?.click(); }
    else if (event.key === "ArrowDown") { event.preventDefault(); first?.focus(); }
    return;
  }
  if (at < 0 || !["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  const columns = cards.filter(card => card.offsetTop === cards[0].offsetTop).length, rtl = document.dir === "rtl" ? -1 : 1;
  const step = {ArrowUp: -columns, ArrowDown: columns, ArrowLeft: -rtl, ArrowRight: rtl}[event.key];
  let next = at + step;
  while (cards[next]?.disabled) next += step;
  (cards[next] ?? (event.key === "ArrowUp" && !search.hidden ? search : null))?.focus();
});
addEventListener("hashchange", () => { closeSetup(); route(); });
$("#setup").addEventListener("change", event => {
  if (event.target.id === "setup-threads") return store.set("threads", event.target.value);
  if (event.target.id !== "setup-language") return;
  const picker = $("#ui-language");
  picker.value = event.target.value;
  event.target.value = document.documentElement.lang;
  picker.dispatchEvent(new Event("change"));
});
$("#sidebar").addEventListener("click", event => { if (event.target.closest("a")) closeSetup(); });
$("#upscale-back").addEventListener("click", event => { if (bare()) { event.preventDefault(); imagesWith(writer(), []); } });
addEventListener("pagehide", () => { if (S.transcription.opening) { cancelOpening(); drawBox(); } });
// Speech or a transcript being made lives in this page only, so the browser asks before a reload or a closed tab loses it.
addEventListener("beforeunload", event => { if (S.speech.job || speechQueue.length || S.transcription.job || S.music.job) event.preventDefault(); });
// A browser allows six connections to one server. A tab nobody looks at gives its event stream back.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return follow();
  events?.close();
  events = null;
  store.set("settings", JSON.stringify([S.values, S.format, S.picked, S.runOn, S.before]));
});
// The server of a model run ends five minutes after its last connection: a hidden tab still says every minute that it is open.
setInterval(() => { if (document.hidden) fetch("/health").catch(() => {}); }, 60_000);

// What a change of the language would lose. The history stays, and a text comes back by itself.
setupLanguage(() => S.speech.job || S.music.job || speechQueue.length || S.transcription.job || S.transcription.opening || picturesBusy() || S.ref || S.files.length || unsaved.size
  || Object.keys(PICTURES).some(kind => Object.values(S[kind].refs).some(list => list.length)));
if (/^(Mac|iP)/.test(navigator.platform)) { // Cmd+K works everywhere the key is there, and is written so on a Mac
  const go = document.getElementById("search");
  go.title = go.title.replace("Ctrl+K", "⌘K");
  go.querySelector("kbd").textContent = "⌘K";
}
$("#lyrics").placeholder = `[verse]\n${t("Your words")}\n\n[chorus]`;
theme();
side(false);
matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => theme());
// A reload keeps what was typed on each screen, in this tab, below the texts whose results it ends. A box left empty stays empty.
addEventListener("pagehide", () => {
  // A cut-out has no words: its text is the name of its file.
  const asked = [S.speech.job, ...speechQueue].flatMap(item => item?.take ?? []).concat(picturesAsked().filter(take => !take.cutout));
  const texts = Object.fromEntries(Object.keys(ASK).map(kind => {
    const draft = S.typing === kind ? box.value : S[kind].text, ended = new Set(asked.filter(take => take.kind === kind).map(take => take.text));
    return [kind, ended.size ? [...ended.add(draft)].filter(Boolean).join("\n\n") : draft];
  }));
  texts.lyrics = $("#lyrics").value;
  try {
    sessionStorage.removeItem("drafts"); // a text too long to keep does not leave an older one
    sessionStorage.setItem("drafts", JSON.stringify(texts));
  } catch { /* private window */ }
});
try {
  const texts = JSON.parse(sessionStorage.getItem("drafts"));
  for (const kind in ASK) if (typeof texts?.[kind] === "string") S[kind].text = texts[kind];
  if (typeof texts?.lyrics === "string") $("#lyrics").value = texts.lyrics;
} catch { /* nothing to bring back */ }
const withoutInputs = ({comparisonInputs, ...take}) => take;
const restored = records("readonly", takes => takes.getAll()).catch(() => []).then(rows => {
  const kept = rows.map(withoutInputs);
  S.takes = kept;
  for (const kind in FIRST_MODEL) S[kind].on = kept.findLast(t => screenOf(t) === kind)?.id;
  if (!kept.some(t => t.kind === "speech")) S.speech.text ??= "The kettle is on. Come sit down, and tell me about your trip.";
});
await Promise.all([refresh(), restored]);
drawTakes();
route();
await openSetup();
setInterval(drawRequests, 2000);
if (S.page === "models") show(S.kind);
follow();
export {$, $$, S, TONES, WORDLESS, addTake, amend, api, base64, choose, clock, copyTags, curl, curlJson, current, decode, deviceField, discard, download, drawBox, drawDock, drawEmpty, drawPlayer, drawSettings, drawTake, drawTakes, drawVoices, drop, esc, eventsOf, fields, fileName, giveBack, glyph, grow, has, hashOf, holds, hush, icon, imagesWith, isCold, isLoading, isRefText, jsonText, keep, keyOf, labelsLive, labelsWhen, letters, list, loadPictures, manifest, measure, meterOf, missing, needsWords, note, onCard, onDevice, openHash, params, path, play, precisionOf, problem, quote, ready, records, refRequired, refRole, renameVoice, said, screenOf, select, sentDevice, soundOf, speak, squeeze, tagOf, threadField, tick, tool, useDevice, value, voices, wavHeader, who, windows};

// Never include a prompt, recording, model choice or API key in an invite request.
{
  const dialog = $("#access-dialog"), form = dialog.querySelector("form");
  const done = $("#access-done"), description = $("#access-note"), heading = $("#access-heading");
  const email = form.querySelector("input"), useCase = form.querySelector("textarea");
  const submit = form.querySelector("button"), error = $("#access-error");
  const key = "kittenml-invite-accepted-v1";
  let completed = false, pending = null;
  function refreshInvite() {
    completed ||= store.get(key) === "yes";
    form.hidden = completed || !S.computer?.waitlist;
    done.hidden = !form.hidden;
    if (completed) {
      heading.textContent = t("You’re on the waitlist");
      description.textContent = t("We’ll email you when a KittenML Cloud invitation is available.");
    } else if (form.hidden) heading.textContent = t("Cloud access is coming soon");
  }
  function sending(busy) {
    email.readOnly = useCase.readOnly = submit.disabled = busy;
    form.setAttribute("aria-busy", String(busy));
    submit.textContent = busy ? t("Sending…") : t("Request access");
  }
  function resetInvite() {
    pending?.abort();
    pending = null;
    form.reset();
    error.hidden = true;
    sending(false);
  }
  document.addEventListener("click", event => {
    if (!event.target.closest("#cloud-invite, [data-invite]") || dialog.open) return;
    resetInvite(); // A previous close event can still be queued.
    refreshInvite();
    dialog.showModal();
    if (form.hidden) done.focus();
  });
  $("#access-close").onclick = done.onclick = () => dialog.close();
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    resetInvite();
    $("#cloud-invite")?.focus({preventScroll: true});
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (!dialog.open || pending || completed || !S.computer?.waitlist || !form.reportValidity()) return;
    const request = pending = new AbortController();
    const timeout = setTimeout(() => request.abort(), 10000);
    let accepted = false, invalid = false;
    error.hidden = true;
    sending(true);
    try {
      const response = await fetch(S.computer.waitlist, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({email: email.value.trim(), use_case: useCase.value.trim()}),
        credentials: "omit", referrerPolicy: "no-referrer", redirect: "error", cache: "no-store", signal: request.signal,
      });
      invalid = response.status === 400;
      accepted = response.status === 200 && (await response.json())?.accepted === true;
    } catch { /* A timeout, network error or invalid reply cannot confirm a request. */ }
    clearTimeout(timeout);
    if (pending !== request || !dialog.open) return;
    pending = null;
    sending(false);
    if (!accepted || request.signal.aborted) {
      error.textContent = invalid ? t("Check your email address and try again.")
        : globalThis.navigator?.onLine === false ? t("You’re offline. Connect to the internet and try again.")
        : t("We couldn’t confirm your request. Please try again.");
      error.hidden = false;
      (invalid ? email : submit).focus();
      return;
    }
    form.reset();
    completed = true;
    store.set(key, "yes");
    refreshInvite();
    done.focus();
  });
}
