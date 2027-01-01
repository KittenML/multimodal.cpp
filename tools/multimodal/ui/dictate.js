// Dictation: the microphone button on a text box. A speech-to-text model on this computer writes what was said, and the
// words go in where the cursor is.
import {S, WORDLESS, api, clock, deviceField, hush, icon, keyOf, manifest, note, ready, threadField, wavHeader} from "./app.js";
import {t} from "./i18n.js";
import {leavesOutSilence, micOpen, openMic} from "./transcribe.js";

const RATE = 16000, LONGEST = 5 * 60; // seconds
const TIDY = "dictation-tidy";
let tidy = false;
try { tidy = localStorage.getItem(TIDY) === "on"; } catch { /* private window */ }

// Sounds of hesitation and words said twice by accident, found by plain rules. A sentence that was begun again stays.
// "um" is also a German and Portuguese word, so it goes only where a comma or dots follow. Doubled words are English only.
export function tidied(text) {
  const edge = "(?<![\\p{L}\\p{N}'’-])", end = "(?![\\p{L}\\p{N}'’-])", gap = "\u0000";
  const sound = `${edge}(?:uh+m*|um{2,}|erm|ehm|äh+m*|euh|hmm+|mmm+|امم+|um(?=\\s*(?:,|…|\\.\\.\\.)))${end}`;
  const filler = new RegExp(`${sound}(?:\\s*(?:\\.\\.\\.|…|[,，、،]))?`, "giu");
  const out = text
    .replace(new RegExp(`${edge}(\\p{L}{1,3})(?:-(?:\\1-)+\\s*|-\\s+)(?=\\1)(\\p{L})`, "giu"), // "th- the", "I-I-I"
      (_, part, first) => part[0] === part[0].toUpperCase() ? first.toUpperCase() : first)
    .replace(new RegExp(`${edge}(I|the|a|an|and|to|of|we|he|she|they|my|but)(?:,?\\s+\\1)+${end}`, "giu"), "$1")
    .replace(/(^|[.!?]\s+)um[.!?…]+(?:\s+|$)/giu, "$1") // a sentence that was "Um." and nothing else
    .replace(/呃/g, gap) // Chinese has no spaces around it
    .replace(new RegExp(`,\\s*${sound}\\s*,(?=\\s)`, "giu"), "") // "is, uh, moved": both commas were for it
    .replace(filler, gap)
    .replace(new RegExp(`(^|[.!?。！？؟])\\s*(?:${gap}\\s*)+[.!?。！？؟]`, "gu"), "$1") // a sentence that was nothing else
    .replace(new RegExp(`(^|[.!?。！？؟]\\s*)(?:${gap}[，、,]?\\s*)+(\\p{Ll})?`, "gu"), (_, head, first) => head + (first?.toUpperCase() ?? ""))
    .replace(new RegExp(`\\s*[,，、،]?\\s*${gap}(?=\\s*(?:[.!?。！？؟]|$))`, "gu"), "")
    .replace(new RegExp(`\\s*${gap}`, "gu"), "")
    .replace(/[，、]{2,}/g, "，")
    .trim();
  return /[\p{L}\p{N}]/u.test(out) ? out : "";
}

// The model of the Transcribe screen when it is here, or another that is.
function writer() {
  const here = [...S.models.values()].filter(m => m.kind === "transcription" && !WORDLESS.includes(m.id) && ready(m.id, false));
  return here.find(m => m.id === S.transcription.model) ?? here[0];
}

// As a person types it, through the browser's own editing, so that its Undo takes it back.
function type(box, words) {
  const {value, selectionStart: from, selectionEnd: to} = box, wide = /[\p{sc=Han}\p{sc=Hira}\p{sc=Kana}\u3000-\u303f\uff00-\uff65]/u;
  const apart = (a, b) => a && b && !/\s/.test(a + b) && !wide.test(a) && !wide.test(b);
  const text = (apart(value[from - 1], words[0]) ? " " : "") + words + (apart(words.at(-1), value[to]) && !/\p{P}/u.test(value[to]) ? " " : "");
  box.focus();
  box.setSelectionRange(from, to);
  if (!document.execCommand("insertText", false, text)) {
    box.setRangeText(text, from, to, "end");
    box.dispatchEvent(new Event("input", {bubbles: true}));
  }
}

let at = null; // the dictation that runs

function barAfter(button) {
  document.querySelector(".dictation")?.remove();
  const bar = document.createElement("div");
  bar.className = "dictation";
  button.parentElement.after(bar);
  return bar;
}
// Why there is nothing to type, under the text box until the next try.
function say(bar, text, link = "") {
  bar.innerHTML = `<span role="status"></span>${link}`;
  bar.firstChild.textContent = text;
}
const show = (button, on) => { button.setAttribute("aria-pressed", on); button.innerHTML = icon(on ? "stop" : "record"); };

async function dictate(button) {
  if (at?.button === button) return at.finish();
  at?.cancel();
  const box = document.getElementById(button.dataset.dictate);
  if (micOpen() || S.transcription.opening) return note(t("Stop the other recording first."));
  const bar = barAfter(button), m = writer();
  if (!m) return say(bar, t("Dictation needs a speech-to-text model. Download one first."), `<a class="chip" href="#transcribe">${t("Speech to text")}</a>`);
  hush();
  bar.innerHTML = `<span role="status"></span><time dir="ltr"></time><label class="check"><input type="checkbox" ${tidy ? "checked" : ""}> ${t("Remove ums and repeats")}</label><button type="button" class="chip">${t("Cancel")}</button>`;
  const [status, time] = bar.children, check = bar.querySelector("input");
  check.addEventListener("change", () => {
    tidy = check.checked;
    try { localStorage.setItem(TIDY, tidy ? "on" : "off"); } catch { /* keep it for this tab */ }
  });
  const controller = new AbortController(), {signal} = controller, page = location.hash, parts = [];
  let samples = 0, stop;
  const stopped = new Promise(done => { stop = done; signal.addEventListener("abort", done); });
  const wanted = () => !signal.aborted && location.hash === page && box.getClientRects().length > 0;
  const me = at = {button, finish: () => samples ? stop() : me.cancel(), cancel() { controller.abort(); over(); bar.remove(); }};
  const watch = setInterval(() => {
    if (!wanted()) return me.cancel();
    if (samples) time.textContent = clock(samples / RATE);
  }, 200);
  function over() {
    clearInterval(watch);
    show(button, false);
    if (at === me) at = null;
  }
  bar.querySelector("button").addEventListener("click", () => { me.cancel(); box.focus(); });
  show(button, true);
  status.textContent = t("Starting microphone…");
  try {
    const cancelled = new Promise(done => signal.addEventListener("abort", () => done())); // a permission prompt need not settle
    const close = await Promise.race([openMic(RATE, data => {
      if (!samples) status.textContent = t("Listening");
      parts.push(Int16Array.from(data, s => Math.max(-1, Math.min(1, s)) * 32767));
      samples += data.length;
      if (samples >= LONGEST * RATE) stop();
    }, () => stop(), wanted, signal), cancelled]);
    if (!close || !wanted()) { close?.(); return signal.aborted ? undefined : me.cancel(); }
    await stopped;
    close();
    if (signal.aborted) return;
    show(button, false);
    button.disabled = true;
    status.textContent = t("Writing it down…");
    time.textContent = "";
    let text = "";
    if (samples >= RATE / 2) {
      const full = await manifest(m.id), set = S.values[m.id] ?? {}, body = new FormData();
      const quiet = leavesOutSilence(full) && set.vad !== false;
      for (const [name, value] of Object.entries({model: keyOf(m.id), ...deviceField(m.id), ...threadField(m.id), response_format: "json",
        ...set.language && {language: set.language}, ...quiet && {vad: true, ...set.vad_threshold && {vad_threshold: set.vad_threshold}}}))
        body.append(name, value);
      body.append("file", new Blob([wavHeader(samples * 2, RATE), ...parts], {type: "audio/wav"}), "sound.wav");
      ({text} = await (await api("/v1/audio/transcriptions", {body, signal})).json());
    }
    if (!wanted()) return me.cancel();
    const words = (check.checked ? tidied(text) : text).trim();
    over();
    if (!words) return say(bar, t("No words were heard."));
    bar.remove();
    type(box, words);
  } catch (error) {
    if (signal.aborted) return;
    over();
    say(bar, [error.message, error.hint].filter(Boolean).join(" "));
  } finally { button.disabled = false; }
}

document.addEventListener("click", event => {
  const button = event.target.closest("[data-dictate]");
  if (button) dictate(button);
});
// Escape ends a dictation and nothing else, so a dialog with the text box stays.
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !at) return;
  event.preventDefault();
  event.stopPropagation();
  at.cancel();
}, true);
