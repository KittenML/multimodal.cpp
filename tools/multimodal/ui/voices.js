import {t} from "./i18n.js";
// Voices to copy: saved ones, and a new one from a file or the microphone.
import {$, S, TONES, WORDLESS, amend, api, base64, clock, copyTags, decode, download, drawBox, drawTake, esc, glyph, hush, icon, isRefText, keyOf, letters, list, measure, meterOf, needsWords, note, path, problem, ready, refRequired, refRole, renameVoice, select, threadCount, voices, wavHeader} from "./app.js";
import {builtIn} from "./cast.js";
import {micOpen, openMic} from "./transcribe.js";
import {microphoneChoice} from "./microphone.js";

const RATE = 24000;
const longest = m => m?.inputs?.[refRole(m)]?.max_seconds ?? 60; // what speech models take
const VOICE_FILE = "multimodal-voice-1"; // marks an exported voice: {format, name, text, audio as base64}
const sample = new Audio(); // plays a recording, not a result
let mic = null, asking = "", renaming = false; // asking: "delete" or "rename" the chosen voice

export async function findVoices(m) {
  if (m && refRole(m)) S.saved = (await (await api("/v1/audio/voices?model=" + encodeURIComponent(m.id))).json()).voices.filter(v => v.saved).map(v => v.id);
}
// The saved voice a model copies. One that only copies starts with the first.
export function copied(m) {
  const name = S.values[m.id]?.voice;
  return !refRole(m) || S.ref ? "" : S.saved.includes(name) ? name : name !== "" && refRequired(m) ? S.saved[0] ?? "" : "";
}
const hearButton = () => `<button type="button" class="chip" id="hear" data-voices="hear">${icon(sample.paused ? "play" : "pause")}${t("Hear it")}</button>`;
sample.onplay = sample.onpause = () => { const el = $("#hear"); if (el) el.outerHTML = hearButton(); };
export const quiet = () => sample.pause();
let dismissed = 0;
export const stopMic = () => { dismissed++; mic?.stop(); };
// Whether the recording a result was made with is here. Every one from the microphone has the same name.
const MIC = "Recording";
export const sameSound = take => !!S.ref && (S.ref.takes.includes(take) || S.ref.name === take.ref && take.ref !== MIC);
export const lostSound = take => take.ref === MIC ? t("That recording was not saved. Edit the text to use another voice.") : t("Add {0} again first.", take.ref);
// A result can name a saved voice that was deleted since.
export const gone = (m, name) => !!name && !!refRole(m) && !S.saved.includes(name) && !builtIn(m, name);

// Names can be reused after deletion. Keep save identity and queued text in this tab.
const savedVoiceTokens = new Map(), queuedReferenceText = new WeakMap();
export function captureVoiceTokens(names) {
  return names.map(name => {
    if (!savedVoiceTokens.has(name)) savedVoiceTokens.set(name, Symbol());
    return [name, savedVoiceTokens.get(name)];
  });
}
export function checkVoiceTokens(tokens) {
  const replaced = tokens.find(([name, token]) => savedVoiceTokens.get(name) !== token);
  if (replaced) throw Error(t("The voice {0} was deleted or replaced.", replaced[0]));
}
function savedReferenceName(ref, words) {
  const saved = ref.savedAs;
  return saved && saved.text === words && savedVoiceTokens.get(saved.name) === saved.token ? saved.name : "";
}
function nameReference(take, name) {
  take.voice = take.values.voice = take.set.voice = name;
  take.ref = "";
}
export function trackReference(take, ref, queuedText) {
  ref.takes.push(take);
  if (queuedText !== undefined) queuedReferenceText.set(take, queuedText);
}
export function linkQueuedReference(take, ref) {
  const name = savedReferenceName(ref, queuedReferenceText.get(take));
  if (name) nameReference(take, name);
}

// What was typed as a voice's new name survives a redraw: the old field is still on the page then.
const typed = name => { const field = $("#voice-new-name"); return field?.dataset.of === name ? field.value : name; };
const wordsHint = (m, ref) => ref.listening ? t("Listening for the words…") : needsWords(m) ? t("This model needs them")
  : [...Object.values(m.params), ...Object.values(m.inputs)].some(isRefText) ? t("Makes the copy closer. Some models need them") : t("Optional. This model does not use them");
export function drawCopy(m) {
  if (!refRole(m)) return "";
  const {ref} = S, name = copied(m);
  const cards = S.saved.map(x => `<button type="button" id="v-${esc(x)}" data-copy="${esc(x)}" data-tone="${letters(x) % TONES}" aria-pressed="${x === name}"><span><b>${esc(x)}</b></span>${glyph(x)}</button>`).join("");
  const chosen = name && (asking === "delete" ? `<div class="ref"><span>${esc(t("Delete {0} and its recording?", name))}</span><button type="button" class="chip danger" id="voice-delete" data-voices="delete">${t("Delete")}</button><button type="button" class="chip" data-voices="keep">${t("Keep")}</button></div>`
    : asking === "rename" ? `<div class="name"><input type="text" id="voice-new-name" data-of="${esc(name)}" maxlength="60" autocomplete="off" aria-label="${esc(t("New name for {0}", name))}" value="${esc(typed(name))}"><button type="button" class="chip" id="voice-rename" data-voices="rename" ${renaming ? "disabled" : ""}>${renaming ? t("Renaming") : t("Rename")}</button><button type="button" class="chip" data-voices="keep">${t("Cancel")}</button></div>`
    : `<div class="ref saved-voice"><span>${esc(name)}</span>${hearButton()}<button type="button" class="chip" id="voice-ask-name" data-voices="ask-name">${t("Rename")}</button><button type="button" class="chip" data-voices="export">${t("Export voice")}</button><button type="button" class="chip" data-voices="download">${t("Download reference audio")}</button><button type="button" class="chip" id="voice-ask" data-voices="ask" aria-label="${esc(t("Delete {0}", name))}" title="${t("Delete")}">${icon("bin")}</button></div>`);
  const body = mic ? `<div class="ref"><svg id="level" viewBox="0 0 400 40" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke"/></svg><time id="mic-time">0:00</time><button type="button" class="chip" id="voice-stop" data-voices="stop">${icon("stop")}${t("Stop")}</button></div><p class="words">${t("Speak as you normally do. 5 to 30 seconds is enough.")}</p>`
    : ref ? `<div class="ref"><span>${esc(t("{0}, {1} s", ref.fromMic ? t("Audio recording") : ref.name, ref.seconds.toFixed(1)))}</span>${hearButton()}<button type="button" class="chip" data-voices="remove">${t("Remove")}</button></div>
      <label class="words">${t("Words spoken in it")}<textarea id="ref-text" rows="2" placeholder="${wordsHint(m, ref)}">${esc(S.refText)}</textarea></label>
      <div class="name"><input type="text" id="voice-name" maxlength="60" autocomplete="off" aria-label="${t("Name of this voice")}" placeholder="${t("Name it to keep it")}" value="${esc(ref.title)}"><button type="button" class="chip" id="voice-save" data-voices="save" ${ref.saving ? "disabled" : ""}>${ref.saving ? t("Saving") : t("Save voice")}</button></div>`
    : `${cards ? `<div class="cards">${cards}</div>${chosen}` : ""}<div class="name"><label class="ref" id="drop">${icon("save")}<span>${cards ? t("Add a voice from a file") : t("Drop a recording or an exported voice here, or choose a file. 5 to 30 seconds of one person works best.")}</span><input type="file" id="ref" accept="audio/*,video/*,.json"></label><button type="button" class="chip" id="voice-record" data-voices="record">${icon("record")}${t("Record")}</button></div>`;
  const only = copyTags(m), rule = only ? `<p class="words">${esc(t("Copying a voice uses the {0} precision.", only[0]))}</p>` : "";
  // The form says what went wrong too, but this sheet lies over it.
  return `<h2>${refRequired(m) ? t("Voice to copy") : t("Voice to copy, if you want one")}</h2>${body}${rule}${S.speech.problem ? problem(S.speech.problem) : ""}${!mic && !ref ? microphoneChoice() : ""}`;
}

function failed(error) { S.speech.problem = error.message ? error : {message: String(error), hint: ""}; drawBox(); $("#voices .problem")?.scrollIntoView({block: "nearest"}); }
// An exported voice comes back with its name, its words and its recording byte for byte. The server checks the rest on save.
async function readVoice(file) {
  try {
    if (file.size > 2 ** 25) throw 0; // over what 60 seconds of any WAV the server reads takes as base64
    const {format, name, text, audio} = JSON.parse(await file.text());
    if (format !== VOICE_FILE || ![name, text, audio].every(x => typeof x === "string")) throw 0;
    return {name, text, wav: new Blob([Uint8Array.from(atob(audio), c => c.charCodeAt(0))], {type: "audio/wav"})};
  } catch { throw {message: t("That is not an exported voice."), hint: t("Choose a .voice.json file made with Export voice.")}; }
}
export async function useRecording(file, fromMic = false) {
  if (micOpen()) return note(t("Stop the recording first."));
  S.speech.problem = null;
  try {
    const voice = /\.json$/i.test(file.name) ? await readVoice(file) : null;
    const {pcm, seconds} = await decode(voice?.wav ?? file, RATE).catch(() => { throw {message: t("That file could not be read as sound."), hint: t("Try a WAV or MP3 file.")}; });
    if (seconds > longest(S.manifests[S.speech.model])) throw {message: t("That recording is too long."), hint: t("Use 5 to 30 seconds of one person speaking.")};
    const wav = voice?.wav ?? new Blob([wavHeader(pcm.length * 2, RATE), pcm], {type: "audio/wav"});
    S.ref = {name: file.name, fromMic, seconds, wav, title: voice?.name ?? "", saving: false, takes: []};
    S.refText = voice?.text ?? "";
    quiet();
    if (!voice) findWords(S.ref);
  } catch (error) { return failed(error); }
  drawBox();
  if (S.ref?.title) $("#voice-name")?.focus(); // Enter saves it
}
// The words are written by a speech recognition model, if there is one on this computer. What the user types stays.
function findWords(ref) {
  const id = [S.transcription.model, ...list("transcription").map(m => m.id)].find(i => i && !WORDLESS.includes(i) && ready(i));
  if (!id) return;
  const body = new FormData();
  body.append("model", keyOf(id));
  if (S.runOn[id]) body.append("device", S.runOn[id]);
  if (threadCount()) body.append("threads", threadCount()); // or the model would load again for this one
  body.append("file", ref.wav, "voice.wav");
  ref.listening = api("/v1/audio/transcriptions", {body}).then(response => response.json()).then(({text}) => { if (S.ref === ref) S.refText ||= text.trim(); }, () => {}).then(() => {
    ref.listening = null;
    const el = S.ref === ref && $("#ref-text");
    if (el) { el.value = S.refText; el.placeholder = wordsHint(S.manifests[S.speech.model], ref); }
  });
}
async function record() {
  if (S.transcription.job?.doing === "Listening") return note(t("Stop the other recording first."));
  const model = S.speech.model, opening = dismissed;
  const wanted = () => opening === dismissed && S.page === "create" && S.kind === "speech" &&
    model === S.speech.model && refRole(S.manifests[model]);
  const parts = [], meter = meterOf(RATE);
  let close;
  hush();
  S.speech.problem = null;
  try {
    close = await openMic(RATE, data => {
      if (!mic) return;
      parts.push(data);
      measure(meter, data);
      $("#level path")?.setAttribute("d", path(meter.heights.slice(-100)));
      const time = $("#mic-time");
      if (time) time.textContent = clock(meter.count / RATE);
      if (meter.count >= longest(S.manifests[model]) * RATE - data.length) mic.stop();
    }, () => mic?.stop(), wanted);
  } catch (error) { return failed(error); }
  if (!close) return;
  if (!wanted()) return close(); // the user went on before the microphone opened
  const done = new Promise(stop => { mic = {stop}; });
  drawBox();
  $("#voice-stop")?.focus();
  await done;
  mic = null;
  close();
  if (meter.count < RATE) return failed({message: t("That was too short."), hint: t("Speak for 5 to 30 seconds.")});
  const pcm = parts.map(data => Int16Array.from(data, s => Math.max(-1, Math.min(1, s)) * 32767));
  await useRecording(new File([wavHeader(meter.count * 2, RATE), ...pcm], MIC), true);
  $("#voice-name")?.focus();
}
// The words go as a file part: the browser would turn the line breaks of a text field into CRLF.
export function addVoice(name, words, sound) {
  const body = new FormData();
  body.append("name", name);
  body.append("text", new Blob([words]));
  body.append("audio_sample", sound, "voice.wav");
  return api("/v1/audio/voices", {body});
}
async function saveVoice() {
  const {ref} = S, {model} = S.speech, name = ref.title.trim();
  if (!name) return $("#voice-name").focus();
  if (ref.saving) return;
  ref.saving = true;
  S.speech.problem = null;
  drawBox();
  await ref.listening;
  const text = S.ref === ref ? S.refText.trim() : "";
  try {
    await addVoice(name, text, ref.wav);
    const token = Symbol();
    ref.savedAs = {name, text, token};
    savedVoiceTokens.set(name, token);
    await findVoices(S.manifests[model]);
    (S.values[model] ??= {}).voice = name;
    if (S.ref === ref) { S.ref = null; S.refText = ""; }
    for (const take of ref.takes.filter(t => S.takes.includes(t))) { // what was made with the recording now names the saved voice
      if (queuedReferenceText.has(take) && (!take.done || !savedReferenceName(ref, queuedReferenceText.get(take)))) continue;
      nameReference(take, name);
      if (take.done) { drawTake(take); if (S.on === take.id) select(take); amend(take, {voice: name, values: take.values, set: take.set, ref: ""}); }
    }
    note(t("{0} is saved.", name));
    drawBox();
    document.getElementById("v-" + name)?.focus();
  } catch (error) { ref.saving = false; failed(error); }
}
async function voiceAudio(name) {
  const response = await api(`/v1/audio/voices/${encodeURIComponent(name)}/audio`);
  return response.blob();
}
const voiceWords = async name => (await (await api("/v1/audio/voices/" + encodeURIComponent(name))).json()).text;
async function exportVoice(m) {
  const name = copied(m);
  if (!name) return;
  try {
    const [text, sound] = await Promise.all([voiceWords(name), voiceAudio(name)]);
    const audio = base64(new Uint8Array(await sound.arrayBuffer()));
    download(new Blob([JSON.stringify({format: VOICE_FILE, name, text, audio})], {type: "application/json"}), name, "voice.json");
  } catch (error) {
    if (error.name !== "AbortError") failed(error); // in the sheet: a note would lie behind it
  }
}
// The server has no rename. The voice is copied first and deleted after, so a failure leaves it where it was.
// shortcut: Windows and macOS see "anna" and "Anna" as one file, so only the case cannot change there; needs a server route.
async function rename(m) {
  const name = copied(m), next = $("#voice-new-name").value.trim();
  if (renaming) return;
  if (!next || next === name) return useVoices("keep", m);
  renaming = true;
  S.speech.problem = null;
  quiet();
  drawBox();
  try {
    const [words, sound] = await Promise.all([voiceWords(name), voiceAudio(name)]);
    await addVoice(next, words, sound);
  } catch (error) {
    renaming = false;
    failed({message: error.message, hint: t("{0} is unchanged.", name)});
    return $("#voice-new-name")?.focus();
  }
  try {
    await api("/v1/audio/voices/" + encodeURIComponent(name), {method: "DELETE"});
    savedVoiceTokens.delete(name);
    await renameVoice(name, next);
    (S.values[m.id] ??= {}).voice ??= next;
    note(t("{0} is now {1}.", name, next));
  } catch (error) { S.speech.problem = {message: t("{0} is saved, but {1} could not be deleted.", next, name), hint: error.message}; }
  renaming = false;
  asking = "";
  await findVoices(m).catch(() => {});
  drawBox();
  document.getElementById("v-" + next)?.focus();
}
async function downloadVoice(m) {
  const name = copied(m);
  if (!name) return;
  try {
    download(await voiceAudio(name), name, "wav");
  } catch (error) {
    if (error.name !== "AbortError") failed(error);
  }
}
async function hear() {
  if (!sample.paused) return sample.pause();
  if (micOpen()) return note(t("Stop the recording first, then play it."));
  hush();
  try {
    const sound = S.ref ? S.ref.wav : await voiceAudio(copied(S.manifests[S.speech.model]));
    URL.revokeObjectURL(sample.src);
    sample.src = URL.createObjectURL(sound);
    await sample.play();
  } catch (error) { if (error.name !== "AbortError") failed(error); }
}
async function remove(m) {
  const name = copied(m);
  asking = "";
  quiet();
  try {
    await api("/v1/audio/voices/" + encodeURIComponent(name), {method: "DELETE"});
    savedVoiceTokens.delete(name);
    for (const set of Object.values(S.values)) if (set.voice === name) delete set.voice;
    note(t("{0} is deleted.", name));
  } catch (error) { failed(error); }
  await findVoices(m).catch(() => {});
  drawBox();
  $("#ref")?.focus();
}
export function useVoices(act, m) {
  if (act === "record") record();
  else if (act === "stop") mic?.stop();
  else if (act === "hear") hear();
  else if (act === "download") return downloadVoice(m);
  else if (act === "export") return exportVoice(m);
  else if (act === "rename") return rename(m);
  else if (act === "save") saveVoice();
  else if (act === "delete") remove(m);
  else if (act === "remove") { S.ref = null; S.refText = ""; quiet(); drawBox(); $("#ref").focus(); }
  else {
    const was = asking;
    asking = act === "ask" ? "delete" : act === "ask-name" ? "rename" : "";
    drawBox();
    $(asking === "delete" ? "#voice-delete" : asking ? "#voice-new-name" : was === "rename" ? "#voice-ask-name" : "#voice-ask").focus();
    if (asking === "rename") $("#voice-new-name").select();
  }
}
// A built-in voice takes the place of the voice to copy. Whether there was one.
export function dropCopy(m) {
  const had = !!refRole(m) && !!(S.ref || copied(m));
  if (had) { S.ref = null; S.refText = ""; asking = ""; quiet(); }
  return had;
}
export function pickVoice(name, m) {
  const set = S.values[m.id] ??= {}, off = name === copied(m) && !refRequired(m);
  if (off && voices(m).length) delete set.voice; else set.voice = off ? "" : name;
  asking = "";
  quiet();
  drawBox();
}
