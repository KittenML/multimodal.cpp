// "Design a voice", for the models that make a voice from a description, and "Keep this voice", which saves the sound and
// the words of a result as a voice to copy.
import {t} from "./i18n.js";
import {$, S, api, decode, drawBox, drawEmpty, drawSettings, esc, icon, inCloud, note, onDevice, ready, soundOf, speak, value, wavHeader, where} from "./app.js";
import {pickModel} from "./pictures.js";
import {addVoice, findVoices} from "./voices.js";

// OmniVoice takes only these words, one of each group, and either an accent or a dialect.
export const TRAITS = [
  ["Gender", ["female", "male"]],
  ["Age", ["child", "teenager", "young adult", "middle-aged", "elderly"]],
  ["Pitch", ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]],
  ["Style", ["whisper"]],
  ["English accent", ["american", "australian", "british", "canadian", "chinese", "indian", "japanese", "korean", "portuguese", "russian"].map(x => x + " accent")],
  ["Chinese dialect", ["河南话", "陕西话", "四川话", "贵州话", "云南话", "桂林话", "济南话", "石家庄话", "甘肃话", "宁夏话", "青岛话", "东北话"]],
];
const SHOWN = {female: "Female", male: "Male", child: "Child", teenager: "Teenager", "young adult": "Young adult", "middle-aged": "Middle-aged", elderly: "Elderly",
  "very low pitch": "Very low", "low pitch": "Low", "moderate pitch": "Medium", "high pitch": "High", "very high pitch": "Very high", whisper: "Whisper",
  "american accent": "American", "australian accent": "Australian", "british accent": "British", "canadian accent": "Canadian", "chinese accent": "Chinese",
  "indian accent": "Indian", "japanese accent": "Japanese", "korean accent": "Korean", "portuguese accent": "Portuguese", "russian accent": "Russian"};
// Examples: a name, the traits and the description in words.
export const STARTERS = [
  ["Storyteller", "male, middle-aged, low pitch, british accent", "A warm, deep male voice that tells a story slowly and calmly."],
  ["News anchor", "female, middle-aged, moderate pitch, american accent", "A clear, confident female news anchor who speaks at a steady pace."],
  ["Cheerful guide", "female, young adult, high pitch, american accent", "A bright, cheerful young woman who sounds happy to help."],
  ["Grandparent", "female, elderly, low pitch", "A gentle elderly woman with a soft voice who speaks slowly."],
];
const traitsOnly = m => m.id === "omnivoice";

export const nonCommercial = license => /non-?commercial|\bNC\b/i.test(license ?? "");

const items = text => String(text ?? "").split(/[,，]/).map(x => x.trim()).filter(Boolean);
const groupOf = item => TRAITS.findIndex(([, all]) => all.includes(item.toLowerCase()));
// A trait is put in or taken out. It takes the place of another of its group, and an accent that of a dialect.
export function toggleTrait(text, trait) {
  const had = items(text), group = groupOf(trait), rival = {4: 5, 5: 4}[group];
  if (had.some(x => x.toLowerCase() === trait)) return had.filter(x => x.toLowerCase() !== trait).join(", ");
  const kept = [...had.filter(x => groupOf(x) !== group && (rival === undefined || groupOf(x) !== rival)), trait];
  const place = x => (groupOf(x) + 1 || TRAITS.length + 1);
  return kept.sort((a, b) => place(a) - place(b)).join(", ");
}

// The models of the catalog that design a voice, the Apache-2.0 ones first. The list of models does not say which do.
export const DESIGNERS = ["qwen3-tts-design-1.7b", "voxcpm2", "breeze", "omnivoice"];
// Whether the model on screen takes a description here. KittenML Cloud does not take one.
const offers = m => S.kind === "speech" && !!m?.params?.instructions && DESIGNERS.includes(m.id) && !inCloud(m.id)
  && onDevice(m, m.params.instructions).status !== "unsupported";

let open = false;
const seeds = new Map(); // by model, the seed of the last try
export const designChip = m => offers(m) ? `<button type="button" class="chip" id="c-design" aria-controls="design" aria-expanded="${open}">${t("Design a voice")}</button>` : "";

const chips = (all, attribute, label, value = x => x) => `<div class="chips">${all.map(x => `<button type="button" class="chip" ${attribute}="${esc(value(x))}">${esc(label(x))}</button>`).join("")}</div>`;
function build(m) {
  const all = DESIGNERS.map(id => S.models.get(id)).filter(Boolean), licence = m.license;
  return `<div class="ph"><h2 id="design-title">${t("Design a voice")}</h2><button type="button" class="chip" data-design-close>${t("Close")}</button></div>
    ${all.length > 1 ? chips(all, "data-design-model", x => nonCommercial(x.license) ? t("{0}, non-commercial", x.name) : x.name, x => x.id) : ""}
    ${licence ? `<p${nonCommercial(licence) ? ' class="warn"' : ""}>${esc(nonCommercial(licence) ? t("Non-commercial use only: {0}", licence) : t("Licence: {0}", licence))}</p>` : ""}
    <div class="dictated"><label>${t(traitsOnly(m) ? "Traits of the voice" : "Describe the voice")}<textarea id="design-text" data-param="instructions" rows="2" dir="${traitsOnly(m) ? "ltr" : "auto"}"></textarea></label>${traitsOnly(m) ? "" : `<button type="button" class="mic-type" data-dictate="design-text" aria-label="${t("Dictate")}" title="${t("Dictate")}" aria-pressed="false">${icon("record")}</button>`}</div>
    ${traitsOnly(m) ? `<p>${t("This model understands only the traits below.")}</p>` + TRAITS.map(([group, list]) =>
      `<fieldset><legend>${t(group)}</legend>${chips(list, "data-design-trait", x => SHOWN[x] ? t(SHOWN[x]) : x)}</fieldset>`).join("") : ""}
    <fieldset><legend>${t("Examples")}</legend>${chips(STARTERS, "data-design-starter", x => t(x[0]), x => STARTERS.indexOf(x))}</fieldset>
    <div class="chips"><button type="button" class="get" id="design-go"></button></div>
    <p id="design-status" role="status"></p>`;
}

export function drawDesign(m) {
  const panel = document.getElementById("design");
  panel.hidden = !(open && offers(m));
  if (panel.hidden) return;
  if (panel.dataset.model !== m.id) { panel.innerHTML = build(m); panel.dataset.model = m.id; }
  const box = panel.querySelector("#design-text");
  if (document.activeElement !== box) box.value = value(m, "instructions");
  state(m, box.value);
}
// What follows the description: the pressed traits and models, and the button.
function state(m, text) {
  const panel = document.getElementById("design"), has = items(text).map(x => x.toLowerCase()), here = ready(m.id);
  for (const b of panel.querySelectorAll("[data-design-trait]")) b.setAttribute("aria-pressed", has.includes(b.dataset.designTrait));
  for (const b of panel.querySelectorAll("[data-design-model]")) b.setAttribute("aria-pressed", b.dataset.designModel === m.id);
  // Only a try that made a sound has a voice to keep: not one that failed, still runs or was never asked for.
  const go = panel.querySelector("#design-go"), tried = seeds.get(m.id);
  const seed = S.takes.some(take => take.done && take.model === m.id && take.values?.seed === tried) ? tried : undefined;
  go.textContent = seed === undefined ? t("Try this voice") : t("Try again with a new seed");
  go.disabled = !here || !text.trim();
  panel.querySelector("#design-status").textContent = !here ? t("Download the model first, with the button below.")
    : !text.trim() ? t("Describe the voice first.")
    : seed === undefined ? t("It reads your text, or a short sample if there is none.")
    : t("Seed {0}. If you like the voice, press “Keep this voice” on the result.", seed);
}

function describe(m, text) {
  (S.values[m.id] ??= {}).instructions = text;
  document.querySelector("#design-text").value = text;
  drawSettings();
  state(m, text);
}
// A new voice: a new seed, and no voice or recording to copy. What was chosen stays chosen.
function tryVoice(m) {
  const had = S.values[m.id] ??= {}, ref = S.ref, seed = crypto.getRandomValues(new Uint32Array(1))[0];
  S.values[m.id] = {...had, instructions: value(m, "instructions"), voice: "", seed};
  S.ref = null;
  try {
    const own = $("#text").value.trim();
    speak(own || t("Hello there. This is how I sound when I read a whole sentence for you."), !own);
    seeds.set(m.id, seed);
  } finally {
    S.values[m.id] = had;
    S.ref = ref;
    drawBox();
  }
}

document.addEventListener("click", async event => {
  const b = event.target.closest?.("#c-design, #design button"), m = S.manifests[S.model];
  if (!b || !m) return;
  const d = b.dataset;
  if (b.id === "c-design" || d.designClose !== undefined) {
    open = b.id === "c-design" && !open;
    drawBox();
    document.querySelector(open ? "#design-text" : "#c-design")?.focus();
  } else if (d.designTrait) describe(m, toggleTrait(document.querySelector("#design-text").value, d.designTrait));
  else if (d.designStarter) describe(m, STARTERS[d.designStarter][traitsOnly(m) ? 1 : 2]);
  else if (d.designModel && d.designModel !== m.id) {
    where(d.designModel, false);
    await pickModel(d.designModel);
    drawBox();
    drawEmpty();
    document.querySelector(`[data-design-model="${CSS.escape(S.model)}"]`)?.focus();
  } else if (b.id === "design-go") tryVoice(m);
});
document.addEventListener("input", ({target: el}) => {
  const m = S.manifests[S.model];
  if (el.id === "design-text") state(m, el.value);
  else if (el.id === "f-instructions" && open && offers(m)) { document.querySelector("#design-text").value = el.value; state(m, el.value); }
});
document.addEventListener("change", ({target: el}) => { if (el.id === "design-text") drawSettings(); });

// Keep this voice

const RATE = 24000;
// A recording to copy holds one person: a result that several voices read is not offered.
export const keepable = take => take.kind === "speech" && take.done && !!take.bars.length
  && new Set((take.cast ?? []).map(line => line.voice)).size <= 1;
// The words that were spoken: without the pauses, the tags and the marks of emphasis.
export function spokenWords(take) {
  let text = take.cast ? take.cast.map(line => line.text).join(" ") : take.text;
  if (take.model === "voxcpm2") text = text.replace(/^\s*\([^()]*\)/, ""); // a description in front is not spoken
  if (take.model === "breeze") text = text.replace(/\((?:laughs?|sighs?|coughs?|clears throat)\)/gi, " ");
  return text.replace(/\[([^\]\n]*)\]\(\/[^)\n]*\/\)/g, "$1") // Kokoro's [word](/sounds/) says the word
    .replace(/\(\(\(([^()]*)\)\)\)/g, "$1").replace(/\[[^\]\n]*\]|<[a-z][^<>\n]*>/gi, " ").replace(/[ \t]+/g, " ").replace(/ ([,.!?])/g, "$1").trim();
}

let kept = null; // the recording of the open dialog
const part = id => document.getElementById("keep-voice" + id);
const wrong = text => { part("-error").textContent = text; part("-error").hidden = !text; };
export async function keepVoice(take) {
  let sound;
  try {
    const blob = await soundOf(take);
    sound = await decode(blob, RATE);
  } catch { return note(t("This sound is no longer in the browser.")); }
  const {pcm, seconds} = sound, fits = seconds >= 1 && seconds <= 60; // what the server saves
  kept = {wav: new Blob([wavHeader(pcm.length * 2, RATE), pcm], {type: "audio/wav"}), fits};
  const licence = S.models.get(take.model)?.license;
  part("-name").value = "";
  part("-words").value = spokenWords(take);
  part("-note").textContent = [fits ? t("{0} s long. 5 to 30 seconds works best.", seconds.toFixed(1)) : t("A saved voice is 1 to 60 seconds long. This result is {0} s.", seconds.toFixed(1)),
    nonCommercial(licence) && t("This sound was made with a model that is for non-commercial use only.")].filter(Boolean).join(" ");
  part("-save").disabled = !fits;
  wrong("");
  part("").showModal();
}
async function save() {
  const name = part("-name").value.trim(), button = part("-save");
  if (!kept?.fits || button.disabled) return;
  if (!name) return part("-name").focus();
  button.disabled = true;
  wrong("");
  try {
    await addVoice(name, part("-words").value.trim(), kept.wav);
  } catch (error) {
    button.disabled = false;
    return wrong([error.message, error.hint].filter(Boolean).join(". "));
  }
  part("").close();
  note(t("{0} is saved. Models that copy voices can use it.", name));
  await findVoices(S.manifests[S.speech.model]).catch(() => {});
  drawBox();
}
part("-save").addEventListener("click", save);
part("-cancel").addEventListener("click", () => part("").close());
part("-name").addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); save(); } });
