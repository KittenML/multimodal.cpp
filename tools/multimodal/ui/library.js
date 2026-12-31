import {t} from "./i18n.js";
// Earlier results: search, favourites, and saving or deleting several at once.
import {$, $$, S, amend, current, discard, download, drawPlayer, drawTake, drawTakes, drawVoices, esc, fileName, icon, note, replyOf, screenOf, soundOf, who} from "./app.js";
import {drawTiles, retile} from "./pictures.js";
import {FILES} from "./transcribe.js";

const FEW = 6; // up to here everything is in sight, and the tools would only be in the way
const clean = () => ({text: "", star: false, chosen: null, asking: false});
let look = clean();
const all = () => S.takes.filter(t => screenOf(t) === S.screen);
const chosen = () => all().filter(t => look.chosen.has("t-" + t.id));
const leaving = () => chosen().filter(t => !t.star); // favourites are deleted one by one, in the player
const busy = () => look.text || look.star || look.chosen;
export const listed = kind => S.takes.filter(t => screenOf(t) === kind && (!look.star || t.star) && `${t.text} ${t.lyrics ?? ""} ${who(t)}`.toLowerCase().includes(look.text.toLowerCase())).reverse();
export const star = take => take.star ? icon("star", true) : "";

function drawTools() {
  const n = look.chosen?.size, go = n ? leaving().length : 0, chip = (act, text, more = "") => `<button type="button" class="chip" id="l-${act}" data-library="${act}" ${more}>${text}</button>`;
  $("#library").innerHTML = (look.asking ? `<b>${t("Delete {0} for good?", go)}${n > go ? " " + (n - go === 1 ? t("The favourite stays.") : t("{0} favourites stay.", n - go)) : ""}</b><button type="button" class="chip danger" data-library="delete">${t("Delete")}</button>${chip("keep", t("Keep"))}`
    : look.chosen ? `<b role="status">${t("{0} selected", n)}</b>${chip("all", t("Select all"))}${chip("save", t("Save"), n ? "" : "disabled")}${chip("ask", t("Delete"), go ? "" : "disabled")}${chip("done", t("Done"))}`
    : `<input type="search" id="look" placeholder="${t("Search results")}" aria-label="${t("Search results")}" value="${esc(look.text)}">${chip("star", icon("star", look.star), `aria-pressed="${look.star}" aria-label="${t("Favourites only")}" title="${t("Favourites only")}"`)}${chip("choose", t("Select"))}`) + `<p role="status"></p>`;
  showTools();
}
export function showTools() {
  if (look.chosen) mark(); // the list was drawn anew
  $("#library").hidden = !busy() && all().length < FEW;
  if ($("#library p")) $("#library p").textContent = busy() && !listed(S.screen).length ? t("Nothing matches.") : look.saving ? t("Saving…") : "";
}
export function openLibrary() { // on another screen, or back on this one
  if (busy()) { look = clean(); drawTakes(); } // the other lists are drawn anew anyway
  drawTools();
}
export function drawList() {
  if (S.kind === "speech" || S.kind === "music") drawTakes(); else if (S.kind === "transcription") drawVoices(); else drawTiles();
  mark();
  showTools();
}
function mark() {
  for (const el of $$("#takes>li,#tiles>li,#transcripts [id^='t-']")) {
    const button = el.matches("button") ? el : $("[data-tool=select]", el), on = !!look.chosen?.has(el.id);
    el.toggleAttribute("data-chosen", on);
    if (look.chosen) button.setAttribute("aria-pressed", on); else button.removeAttribute("aria-pressed");
  }
}
export function search(text) { look.text = text; drawList(); }
export function choose(take) { // true while results are being chosen
  if (!look.chosen) return false;
  const id = "t-" + take.id;
  if (!look.chosen.delete(id) && take.done) look.chosen.add(id);
  look.asking = false;
  mark();
  drawTools();
  return true;
}

// Several results are saved as one ZIP file. It is not compressed: sounds, pictures and videos are already.
const CRC = Uint32Array.from({length: 256}, (_, n) => { for (let i = 0; i < 8; i++) n = n >>> 1 ^ (n & 1 && 0xEDB88320); return n; });
const pack = fields => { // [bytes, value] pairs, as the ZIP format wants them
  const view = new DataView(new ArrayBuffer(fields.reduce((sum, [bytes]) => sum + bytes, 0)));
  let at = 0;
  for (const [bytes, value] of fields) { if (bytes === 2) view.setUint16(at, value, true); else view.setUint32(at, value, true); at += bytes; }
  return view;
};
async function zip(files) { // [name, blob, date] each
  const parts = [], index = [];
  let at = 0, size = 0;
  for (const [title, blob, day] of files) {
    const name = new TextEncoder().encode(title);
    let crc = -1;
    for (const byte of new Uint8Array(await blob.arrayBuffer())) crc = crc >>> 8 ^ CRC[(crc ^ byte) & 255];
    const about = [[2, 20], [2, 0x800], [2, 0], [2, day.getHours() << 11 | day.getMinutes() << 5 | day.getSeconds() >> 1],
      [2, day.getFullYear() - 1980 << 9 | day.getMonth() + 1 << 5 | day.getDate()], [4, ~crc], [4, blob.size], [4, blob.size], [2, name.length], [2, 0]];
    parts.push(pack([[4, 0x04034B50], ...about]), name, blob);
    index.push(pack([[4, 0x02014B50], [2, 20], ...about, [2, 0], [2, 0], [2, 0], [4, 0], [4, at]]), name);
    at += 30 + name.length + blob.size;
    size += 46 + name.length;
  }
  return new Blob([...parts, ...index, pack([[4, 0x06054B50], [2, 0], [2, 0], [2, files.length], [2, files.length], [4, size], [4, at], [2, 0]])], {type: "application/zip"});
}
async function saveChosen() { // oldest first; transcripts as text, and as subtitles when their times are known
  const takes = chosen(), kind = S.screen, files = [];
  let lost = 0, empty = 0;
  if (look.saving) return;
  const add = (take, name, blob, type) => files.push([`${String(takes.indexOf(take) + 1).padStart(String(takes.length).length, "0")}-${fileName(name, type)}`, blob, new Date(take.id)]);
  look.saving = true;
  showTools();
  for (const take of takes) {
    if (kind === "transcription") {
      const name = take.voice.replace(/\.[^.]*$/, ""), reply = take.whole && await replyOf(take).catch(() => null);
      if (!take.numbers?.embedding) for (const type of take.lines[0]?.start === undefined ? ["txt"] : ["txt", "srt"]) add(take, name, new Blob([FILES[type](take)]), type);
      if (reply) add(take, name, reply, "json"); else if (take.numbers?.embedding) lost++;
    }
    else if (take.lineEdit && !take.cast.length) empty++;
    else { const sound = await soundOf(take).catch(() => null); if (sound) add(take, (take.kind === "upscale" ? take.text.replace(/\.[^.]*$/, "") : take.text).slice(0, 40), sound, take.format); else lost++; }
  }
  // shortcut: a plain ZIP file ends at 4 GB, ZIP64 when somebody keeps more than that.
  if (files.reduce((sum, [, blob]) => sum + blob.size, 0) > 4e9) note(t("These are more than 4 GB together. Save fewer at once."));
  else if (files.length) download(await zip(files), `${{speech: "speech", transcription: "transcripts", image: "pictures", video: "videos", music: "music"}[kind]} ${takes.length - lost - empty}`, "zip");
  if (lost) note(lost === 1 ? t("1 of them is no longer in the browser.") : t("{0} of them are no longer in the browser.", lost));
  else if (empty) note(empty === 1 ? t("1 recording has no speech lines to save.") : t("{0} recordings have no speech lines to save.", empty));
  look.saving = false;
  const back = document.activeElement?.id;
  drawTools();
  if (back === "l-save") $("#l-save")?.focus({preventScroll: true});
}
const NEXT = {ask: "keep", keep: "ask", choose: "all", done: "choose", delete: "choose"}; // where the keyboard goes on
export function useLibrary(act) {
  if (act === "star") { look.star = !look.star; drawList(); }
  else if (act === "choose") look.chosen = new Set();
  else if (act === "done") look.chosen = null;
  else if (act === "all") look.chosen = new Set(listed(S.kind).filter(t => t.done).map(t => "t-" + t.id));
  else if (act === "save") saveChosen();
  else if (act === "ask" || act === "keep") look.asking = act === "ask";
  else if (act === "delete") {
    const gone = leaving();
    Object.assign(look, {chosen: null, asking: false});
    discard(gone);
  }
  mark();
  drawTools();
  $("#l-" + (NEXT[act] ?? act))?.focus({preventScroll: true});
}
export function favour(take) {
  take.star = !take.star;
  if (look.chosen) drawTools(); // how many would be deleted
  amend(take, {star: take.star});
  if (take.kind === "speech" || take.kind === "music") drawTake(take); else if (take.kind === "transcription") drawVoices(); else retile(take);
  showTools();
  if (take === current()) { drawPlayer(); $("#tool-star").focus({preventScroll: true}); }
}
