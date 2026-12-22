// Earlier results: search, favourites, and deleting several at once.
import {$, $$, S, amend, current, discard, drawPlayer, drawTake, drawTakes, drawVoices, esc, icon, who} from "./app.js";
import {drawTiles, retile} from "./pictures.js";

const FEW = 6; // up to here everything is in sight, and the tools would only be in the way
const clean = () => ({text: "", star: false, chosen: null, asking: false});
let look = clean();
const all = () => S.takes.filter(t => t.kind === S.kind);
const busy = () => look.text || look.star || look.chosen;
export const listed = kind => S.takes.filter(t => t.kind === kind && (!look.star || t.star) && `${t.text} ${who(t)}`.toLowerCase().includes(look.text.toLowerCase())).reverse();
export const star = take => take.star ? icon("star", true) : "";

function drawTools() {
  const n = look.chosen?.size, chip = (act, text, more = "") => `<button type="button" class="chip" id="l-${act}" data-library="${act}" ${more}>${text}</button>`;
  $("#library").innerHTML = (look.asking ? `<b>Delete ${n} for good?</b><button type="button" class="chip danger" data-library="delete">Delete</button>${chip("keep", "Keep")}`
    : look.chosen ? `<b role="status">${n} selected</b>${chip("all", "Select all")}${chip("ask", "Delete", n ? "" : "disabled")}${chip("done", "Done")}`
    : `<input type="search" id="look" placeholder="Search results" aria-label="Search results" value="${esc(look.text)}">${chip("star", icon("star", look.star), `aria-pressed="${look.star}" aria-label="Favourites only" title="Favourites only"`)}${chip("choose", "Select")}`) + `<p role="status"></p>`;
  showTools();
}
export function showTools() {
  if (look.chosen) mark(); // the list was drawn anew
  $("#library").hidden = !busy() && all().length < FEW;
  if ($("#library p")) $("#library p").textContent = busy() && !listed(S.kind).length ? "Nothing matches." : "";
}
export function openLibrary() { // on another screen, or back on this one
  if (busy()) { look = clean(); drawTakes(); } // the other lists are drawn anew anyway
  if (S.kind === "transcription") $("#voices").before($("#library")); else $("#results").prepend($("#library"));
  drawTools();
}
export function drawList() {
  if (S.kind === "speech") drawTakes(); else if (S.kind === "transcription") drawVoices(); else drawTiles();
  mark();
  showTools();
}
function mark() {
  for (const el of $$("#takes>li,#tiles>li,#voices [id^='t-']")) {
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
const NEXT = {ask: "keep", keep: "ask", choose: "all", done: "choose", delete: "choose"}; // where the keyboard goes on
export function useLibrary(act) {
  if (act === "star") { look.star = !look.star; drawList(); }
  else if (act === "choose") look.chosen = new Set();
  else if (act === "done") look.chosen = null;
  // Favourites are for keeping, so they are chosen one by one, or all when only they are listed.
  else if (act === "all") look.chosen = new Set(listed(S.kind).filter(t => t.done && (!t.star || look.star)).map(t => "t-" + t.id));
  else if (act === "ask" || act === "keep") look.asking = act === "ask";
  else if (act === "delete") {
    const gone = all().filter(t => look.chosen.has("t-" + t.id));
    Object.assign(look, {chosen: null, asking: false});
    discard(gone);
    if (S.kind === "transcription") drawVoices();
  }
  mark();
  drawTools();
  if (act === "all" && listed(S.kind).some(t => t.star && !look.star)) $("#library p").textContent = "Favourites are left out. Select them one by one.";
  $("#l-" + (NEXT[act] ?? act))?.focus({preventScroll: true});
}
export function favour(take) {
  take.star = !take.star;
  if (take.star && look.chosen?.delete("t-" + take.id)) drawTools(); // it is not to be deleted with the others
  amend(take, {star: take.star});
  if (take.kind === "speech") drawTake(take); else if (take.kind === "transcription") drawVoices(); else retile(take);
  showTools();
  if (take === current()) { drawPlayer(); $("#tool-star").focus({preventScroll: true}); }
}
