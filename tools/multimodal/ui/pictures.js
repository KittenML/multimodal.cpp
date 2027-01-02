// The Images and Video screens: a prompt, pictures to start from, a queue, and what came out.
import {t} from "./i18n.js";
import {$, WORDLESS, amend, S, TONES, api, base64, choose, clock, curl, curlJson, current, decode, download, drawBox, drawDock, drawEmpty, drawPlayer, drop, esc, eventsOf, fields, fileName, giveBack, grow, has, hashOf, holds, icon, imagesWith, inCloud, isCold, isLoading, jsonText, keep, keepText, keyOf, letters, list, loadPictures, manifest, moveToCloud, missing, note, onDevice, openHash, params, placed, precisionOf, problem, quote, said, screenOf, select, sentDevice, soundOf, tool, useDevice, value, wavHeader, where} from "./app.js";
import {cloud, cloudFetch, cloudRequest} from "./cloud.js";
import {listed, star} from "./library.js";
import {micOpen} from "./transcribe.js";
import {addSources, drawSources, upscaleAll, upscaleCommand, upscaleRequest} from "./upscale.js";

export const PICTURES = {image: t("Describe a picture and see it"), video: t("Describe a scene and watch it"), upscale: t("Add a picture or a video to upscale")};
const SHAPES = [["Square", 1, t("Square")], ["Landscape", 4 / 3, t("Landscape")], ["Portrait", 3 / 4, t("Portrait")], ["Wide", 16 / 9, t("Wide")], ["Tall", 9 / 16, t("Tall")]];
const STEP = 32; // the page's sides are multiples of 32, or of a model's larger step
const PIXELS = 160e6; // the most a video may have in all its frames
const PICTURE = 36864 * 256; // and in one of them, or it cannot be saved as H.264
const queue = [];
// Keep only request settings and references to the already prepared Blobs in this tab.
const failed = new WeakMap(), retrying = new WeakMap(), revealRetry = new WeakSet();
let now = null; // the one the model is working on
export const picturesBusy = () => !!now || queue.length > 0;
export const picturesAsked = () => [...now ? [now.take] : [], ...queue];
const previewTakes = new WeakSet(); // opt-in is per request and never stored with a result
const previews = {image: {enabled: false, generation: 0}, video: {enabled: false, generation: 0}, upscale: {enabled: false, generation: 0}};
// An upscaled video is one too, and so is an upscaled GIF.
const isClip = take => take.kind === "video" || !!take.film;
// A large picture or video: Uint8Array.from would first make an array of every byte, which can end the tab.
function bytesOf(base64) {
  const text = atob(base64), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}
// The queue lives in this page only, so the browser asks before a reload or a closed tab loses it.
addEventListener("beforeunload", event => { if (picturesBusy()) event.preventDefault(); });

// Size and length
const ORDER = ["image", "mask", "end_image", "audio", "video"]; // the server lists them by name
const isSound = input => input.types.includes("wav"), isFilm = input => input.types.includes("mp4");
// The server says where its engine can change a part of a video.
const changesVideo = m => !inCloud(m.id) && !!precisionOf(m.id)?.changes_video;
// Background removal takes no words. Its picture is the main input, and each added picture is cut out on its own.
export const cutsOut = m => !!m?.features?.background_removal;
const most = (m, role) => cutsOut(m) ? Infinity : m.inputs[role].max_items ?? 1;
const roles = m => Object.entries(m.inputs).filter(([, input]) => (!input.main || cutsOut(m)) && (!isFilm(input) || changesVideo(m))).sort(([a], [b]) => ORDER.indexOf(a) - ORDER.indexOf(b));
// A video to change is used alone: it hides the other places, and they hide its place.
const filled = (m, film) => roles(m).find(([role, input]) => isFilm(input) === film && S[S.kind].refs[role]?.length)?.[0];
export const source = m => S[S.kind].refs[filled(m, true)]?.[0];
const offered = m => { const film = filled(m, true); return roles(m).filter(([, input]) => isFilm(input) ? film || !filled(m, false) : !film); };
// Attached files that this model does not take where it runs. They stay in sight, and no request leaves one out.
const unused = m => Object.entries(S[S.kind].refs).flatMap(([role, list]) => {
  return list.map((ref, i) => [role, ref, i]).slice(offered(m).some(([name]) => name === role) ? most(m, role) : 0);
});
const cannotUse = (m, [, ref]) => ({message: t("With these settings, {0} cannot be used.", ref.name),
  hint: source(m) ? t("A video to change is used without other files.") : ref.film && Object.values(m.inputs).some(isFilm) ? t("Changing a video needs an NVIDIA graphics card and Linux.") : t("Remove it, or choose another model.")});
// Its size, length, frame rate and sound are kept, and the page asks for the part to change.
const KEPT = ["width", "height", "frames", "fps", "strength", "audio", "audio_start_time"], PART = ["retake_start_time", "retake_end_time"];
// What of that part changes, and whether the rest stays. All are on until the person unticks them.
const CHOICES = ["retake_video", "retake_audio", "retake_keep_source"];
export const fromVideo = (m, name) => KEPT.includes(name) && m.kind === "video" && !!source(m);
// What a setting waits for before it can change anything: until then the engine ignores it, or refuses the request.
export function needs(m, name) {
  const files = (...roles) => roles.some(role => S[m.kind].refs[role]?.length), qwen = m.id.startsWith("qwen-image");
  switch (name) {
    case "strength": return m.kind === "video" ? files("image", "end_image") ? "" : t("Needs a first or last frame.")
      : m.id === "flux-2-klein-4b" ? files("mask") ? "" : t("Needs a mask.") : files("image") ? "" : t("Needs a picture.");
    case "audio_start_time": return files("audio") ? "" : t("Needs a sound.");
    case "snapback": case "output_resolution": return files("image") ? "" : t("Needs a picture.");
    case "guidance_scale": return qwen && !value(m, "negative_prompt") ? t("Needs text under Leave out.") : "";
    case "negative": case "negative_prompt": case "cfg_normalization": case "cfg_truncation": {
      if (qwen && !value(m, "negative_prompt")) return ""; // Guidance waits for it
      const now = Number(value(m, "guidance" in m.params ? "guidance" : "guidance_scale"));
      const off = m.id === "z-image-turbo" ? 0 : 1; // a clip follows any other guidance, also a smaller one
      return (m.kind === "video" ? now !== off : now > off) ? "" : t("Needs Guidance above {0}.", off);
    }
  }
  return "";
}
// A video of unknown length: the largest number stands for its end.
const partOf = (m, {seconds}) => PART.map((name, end) => { const v = value(m, name), last = seconds ?? m.params[name].max; return v === "" ? end ? last : 0 : Math.min(v, last); });
const MOST = 18 * 2 ** 20; // bytes of files in one request
// A very wide or tall picture is clamped to the longest side, which loses area. While its size stands, the area is the one before.
const sizedBy = m => S.before[m.id]?.now === `${value(m, "width")}x${value(m, "height")}` ? S.before[m.id].was : null;
const areaOf = (m, was = sizedBy(m)) => ["width", "height"].reduce((area, side) => area * (was ? was[side] ?? m.params[side].default : value(m, side)), 1);
const sidesOf = m => ["width", "height"].map(side => onDevice(m, m.params[side]));
function sizeFor(m, ratio, area = areaOf(m) || 1024 * 1024) { // no area: a model with no size of its own
  const [width, height] = sidesOf(m), w = Math.sqrt(area * ratio), h = w / ratio, over = Math.max(1, w / width.max, h / height.max);
  const side = (v, p) => { const step = Math.max(STEP, p.step ?? STEP); return Math.min(p.max, Math.max(p.min, 2 * STEP, Math.round(v / over / step) * step)); };
  const wide = side(w, width);
  return [wide, Math.min(side(h, height), tallest(m, wide))];
}
// Beside a wide picture it is the height that gives way.
const tallest = (m, w) => { const {max, step = 1} = onDevice(m, m.params.height); return m.kind === "video" ? Math.min(max, Math.floor(PICTURE / Math.min(w, m.params.width.max) / step) * step) : max; };
export const heightLimit = m => { const most = m.kind === "video" ? tallest(m, value(m, "width")) : Infinity; return most < onDevice(m, m.params.height).max ? t("An H.264 video of this width can be up to {0} high.", most) : ""; };
// A clip is one frame plus a multiple of the model's step.
const longest = (m, w, h) => { const {max, step = 1} = m.params.frames; return Math.min(max, step * Math.floor((PIXELS / (w * h) - 1) / step) + 1); };
export const lengthOf = (m, frames) => t("{0} seconds", (frames / (value(m, "fps") || m.params.fps.default)).toFixed(1));
const set = (m, more) => Object.assign(S.values[m.id] ??= {}, more);
const pictured = kind => Object.values(S[kind].refs).some(list => list.some(ref => ref.url && !ref.film));
const canPreview = (m, there) => !there && m.kind === S.kind &&
  (S.kind === "video" ? ["wan2.2-ti2v-5b", "ltx-2.5-dev", "ltx-2.5-distilled"]
    : ["flux-2-klein-4b", "flux-3-image-klein", "z-image-turbo", "qwen-image-2.1", "qwen-image-2.1-turbo"]).includes(m.id)
  && !Object.values(S[S.kind].refs).some(list => list.length);
function takeShape(m, ratio) { // of a picture; S.before keeps what the model had
  if (!m.params.width || m.params.width.default === undefined && !value(m, "width")) return; // the model takes its size from the picture
  const was = sizedBy(m) ?? {width: S.values[m.id]?.width, height: S.values[m.id]?.height};
  const [width, height] = sizeFor(m, ratio);
  set(m, {width, height});
  S.before[m.id] = {now: `${width}x${height}`, was};
}
function giveShapeBack(m) { // no picture is left, also after a reload: unless another size was chosen since
  const was = sizedBy(m);
  delete S.before[m.id];
  if (was) for (const side of ["width", "height"]) if (was[side] === undefined) delete S.values[m.id][side]; else set(m, {[side]: was[side]});
}
export const ltr = text => `\u2066${text}\u2069`; // or Arabic shows 768 x 448 as 448 x 768
const howMany = m => S.values[m.id]?.count ?? 1; // pictures from one press
export function drawShapes(m) {
  if (cutsOut(m)) return ""; // what comes out has the size of what went in
  if (m.kind === "upscale") return ""; // the input gives the shape
  const film = source(m);
  if (film) {
    const now = partOf(m, film);
    if (!film.seconds && value(m, PART[1]) === "") now[1] = "";
    return `<h2>${t("Video to change")}</h2><div class="pair">${[t("From second"), t("To second")].map((name, i) => `<label>${name}<input type="number" id="f-${PART[i]}" data-param="${PART[i]}" step="any" min="0" max="${film.seconds ?? m.params[PART[i]].max}" value="${now[i]}"${i ? ` placeholder="${t("End")}"` : ""}></label>`).join("")}</div>
      ${[t("Change the picture"), t("Change the sound"), t("Keep the rest of your video")].map((name, i) => `<label class="check"><input type="checkbox" id="f-${CHOICES[i]}" data-param="${CHOICES[i]}" ${value(m, CHOICES[i]) === false ? "" : "checked"}> ${name}</label>`).join("")}
      <p class="dim">${t("Describe the scene and what happens in a few sentences. This works best when the part runs to the end of the video.")}</p>`;
  }
  if (!m.params.height) return ""; // no size to choose
  if (value(m, "height") > tallest(m, value(m, "width"))) set(m, {width: value(m, "width"), height: tallest(m, value(m, "width"))});
  const {frames} = m.params, [width, height] = sidesOf(m), w = value(m, "width"), h = value(m, "height"), now = frames && Math.min(Math.max(value(m, "frames"), 1 + (frames.step ?? 1)), longest(m, w, h));
  if (frames && now !== Number(value(m, "frames"))) set(m, {frames: now});
  const areas = [1, 2.25, 4].map(k => k * width.default * height.default).filter(area => area <= width.max * height.max);
  const sizes = [...new Set([[w, h], ...areas.map(area => sizeFor(m, w / h, area))].map(size => size.join(" x ")))].sort((a, b) => a.split(" x ")[0] - b.split(" x ")[0]);
  const shape = ratio => { const [a, b] = ratio > 1 ? [20, 20 / ratio] : [20 * ratio, 20]; return `<svg class="shape" viewBox="0 0 24 24" aria-hidden="true"><rect x="${12 - a / 2}" y="${12 - b / 2}" width="${a}" height="${b}" rx="2.5"/></svg>`; };
  const preview = canPreview(m, inCloud(m.id))
    ? `<label class="check"><input type="checkbox" id="${S.kind}-preview" ${previews[S.kind].enabled ? "checked" : ""}> ${S.kind === "video" ? t("Show rough preview frame while generating") : t("Show rough preview while generating")}</label>` : "";
  return `<h2>${t("Shape")}</h2><div class="cards shapes">${SHAPES.map(([name, ratio, label]) => `<button type="button" id="s-${name}" title="${esc(label)}" aria-label="${esc(label)}" data-shape="${ratio}" aria-pressed="${Math.abs(Math.log(w / h / ratio)) < .1}">${shape(ratio)}<b dir="ltr">${({Square:"1:1",Landscape:"4:3",Portrait:"3:4",Wide:"16:9",Tall:"9:16"})[name]}</b></button>`).join("")}</div>
    <div class="pair"><label>${t("Size")}<select id="size">${sizes.map(size => `<option value="${size.trim() === "x" ? "Automatic" : size}" ${size === `${w} x ${h}` ? "selected" : ""}>${size.trim() === "x" ? t("Automatic") : ltr(size)}</option>`).join("")}</select></label>${frames ? `<label><span>${t("Length")} <output>${lengthOf(m, now)}</output></span><input type="range" id="frames" aria-label="${t("Length")}" aria-valuetext="${lengthOf(m, now)}" min="${1 + (frames.step ?? 1)}" max="${longest(m, w, h)}" step="${frames.step ?? 1}" value="${now}"></label>` : `<label>${t("How many")}<select id="count">${Array.from({length: 10}, (_, i) => `<option ${i + 1 === howMany(m) ? "selected" : ""}>${i + 1}</option>`).join("")}</select></label>`}</div>${preview}`;
}
export function pickSize(m, {shape, size, frames, count}) {
  if (frames) return set(m, {frames: Number(frames)});
  if (count) return set(m, {count: Number(count)});
  const [width, height] = size ? size.split(" x ").map(Number) : sizeFor(m, Number(shape));
  delete S.before[m.id]; // chosen by hand, so it stays when the picture goes
  set(m, {width, height});
  drawBox();
}

// A model picked by hand takes the shape on screen while pictures are attached: its own would crop them.
export async function pickModel(id) {
  const at = S[S.models.get(id).kind], before = S.manifests[at.model];
  const ratio = pictured(S.models.get(id).kind) && value(before, "width") / value(before, "height");
  await choose(id);
  // Back from a remover to a model with words: its pictures are back, and the remover's go.
  if (at.kept && at.model === id && !WORDLESS.includes(id)) {
    for (const ref of Object.values(at.refs).flat()) if (ref.url) URL.revokeObjectURL(ref.url);
    [at.refs, at.kept] = [at.kept, null];
  }
  if (ratio && at.model === id) { takeShape(S.manifests[id], ratio); drawBox(); }
}
export function setPreview(enabled) { previews[S.kind].enabled = Boolean(enabled); }
export function resetPreview(kind = S.kind) {
  previews[kind].enabled = false;
  previews[kind].generation++;
  for (const take of queue) if (take.kind === kind) previewTakes.delete(take);
  if (now?.take.kind === kind && previewTakes.delete(now.take)) { now.preview = false; tell(); }
  if (S.kind !== kind) return;
  try {
    const canvas = $("#stage canvas");
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  } catch {}
}

// What a picture starts from
const slot = (kind, role, input) => isFilm(input) ? t("Video to change") : isSound(input) ? t("Sound") : role === "mask" ? t("Mask") : role === "end_image" ? t("Last frame") : kind === "video" ? t("First frame") : t("Add a picture");
export function drawRefs(m) {
  if (m.kind === "upscale") return drawSources();
  const {refs} = S[S.kind];
  if (!pictured(S.kind)) giveShapeBack(m);
  const film = source(m), left = unused(m);
  // The part to change belongs to the video: it goes with it to another model, and is gone when the video is.
  if (film ? film.of && film.of !== m.id : !left.some(([, ref]) => ref.film)) for (const name of [...PART, ...CHOICES]) {
    const v = film && S.values[film.of]?.[name];
    if (v === undefined) delete S.values[m.id]?.[name]; else set(m, {[name]: v});
  }
  if (film) film.of = m.id;
  const tile = (role, ref, i, off) => `<div class="shot${off}">${ref.url ? `<img src="${ref.url}" alt="${esc(ref.name)}">` : `${icon(ref.film ? "video" : "speech")}<span>${esc(ref.name)}</span>`}<button type="button" data-unref="${role} ${i}" aria-label="${esc(t("Remove {0}", ref.name))}" title="${t("Remove")}">${icon("close")}</button></div>`;
  // A picture made here has its button beside it, also where the lines wrap.
  const shot = (role, ref, i, off = "") => ref.saved ? `<div class="made">${tile(role, ref, i, off)}<button type="button" class="chip" id="use-settings-${i}" data-act="use-settings" data-i="${i}" aria-label="${esc(`${t("Use its settings")}: ${ref.name}`)}">${t("Use its settings")}</button></div>` : tile(role, ref, i, off);
  $("#refs").innerHTML = offered(m).map(([role, input]) => {
    const have = refs[role] ?? [], room = most(m, role), name = slot(S.kind, role, input);
    return have.slice(0, room).map((ref, i) => shot(role, ref, i)).join("")
      + (have.length < room ? `<label class="shot">${icon(isFilm(input) ? "video" : isSound(input) ? "speech" : "image")}<span>${name}</span><input type="file" data-ref="${role}" aria-label="${name}" accept="${isFilm(input) ? "video/*,.mkv" : isSound(input) ? "audio/*,video/*" : "image/*"}" ${room > 1 ? "multiple" : ""}></label>` : "");
  }).join("") + left.map(([role, ref, i]) => shot(role, ref, i, " off")).join("")
    + left.slice(0, 1).map(file => { const {message, hint} = cannotUse(m, file); return `<p class="dim">${esc(message)} ${esc(hint)}</p>`; }).join("");
}
// Things with a place of their own. The engine takes a box as [top, left, bottom, right] from 0 to 1; the page shows percent.
const SIDES = [[1, t("Left")], [0, t("Top")], [3, t("Right")], [2, t("Bottom")]];
const percent = side => String(+(side * 100).toFixed(1)); // the engine rounds to a tenth too
const mark = ({desc}, i) => `<div data-mark="${i}"><span dir="auto">${esc(desc || i + 1)}</span><i></i></div>`;
// The browser takes no style from the markup here. A smaller thing lies on top of a larger one.
function lay(i, [top, left, bottom, right]) {
  const el = $(`#draw [data-mark="${i}"]`);
  if (el) el.style.cssText = `inset:${[top, 1 - right, 1 - bottom, left].map(side => side * 100 + "%").join(" ")};z-index:${1 + Math.round(999 * (1 - (right - left) * (bottom - top)))}`;
  return el;
}
export function layBoxes(m) {
  const ratio = value(m, "width") / value(m, "height"), area = $("#draw");
  if (!area) return;
  area.style.cssText = `aspect-ratio:${ratio};width:min(100%,${Math.round(340 * ratio)}px)`;
  (value(m, "boxes") || []).forEach(({bbox}, i) => lay(i, bbox));
}
export function boxList(m) {
  const row = ({desc, bbox}, i) => `<div class="place" role="group" aria-label="${esc(desc || i + 1)}"><input type="text" id="box-${i}" data-box="${i}" aria-label="${t("What to draw there")}" placeholder="${t("What to draw there")}" value="${esc(desc)}"><button type="button" class="icon" data-act="box-delete" data-row="${i}" aria-label="${esc(t("Remove {0}", desc || i + 1))}" title="${t("Remove")}">${icon("close")}</button>${SIDES.map(([side, name]) =>
    `<label>${name}<input type="number" id="box-${i}-${side}" data-box="${i} ${side}" min="0" max="100" step="any" value="${percent(bbox[side])}"></label>`).join("")}</div>`;
  const rows = value(m, "boxes") || [], under = S[m.kind].refs.image?.[0]?.url;
  return `<div class="places" role="group" aria-labelledby="boxes"><h2 id="boxes">${t("Things and their places")}</h2>${rows.length ? `<p class="dim">${t("Drag across the picture to place a thing, then say what it is.")}</p>
    <div id="draw" aria-hidden="true">${under ? `<img src="${under}" alt="">` : ""}${rows.map(mark).join("")}</div><p class="dim">${t("In percent of the picture, from its top left corner.")}</p>` : ""}${rows.map(row).join("")}${rows.length < 64 ? `<button type="button" class="chip" id="box-add" data-act="box-add">${t("Add a thing")}</button>` : ""}</div>`; // the engine takes 64
}
// Every change makes a new list: a finished picture keeps the one it was made with. A field without a number moves nothing.
export function setBox(m, i, side, v) {
  if (side !== undefined && (!v.trim() || !Number.isFinite(Number(v)))) return;
  const at = Math.round(Math.min(100, Math.max(0, v)) * 10) / 1000;
  changeBox(m, i, box => side === undefined ? {...box, desc: v} : {...box, bbox: box.bbox.map((old, edge) => edge === side ? at : old)});
}
function changeBox(m, i, change) {
  const boxes = value(m, "boxes").map((box, row) => row === i ? change(box) : box);
  set(m, {boxes});
  const el = lay(i, boxes[i].bbox);
  if (el) el.firstChild.textContent = boxes[i].desc || i + 1;
}
// On leaving, the field shows the side that is sent: the nearest one that fits, or the one before if it holds no number.
export function leaveBox(m, i, side, el) {
  setBox(m, i, side, el.value || el.defaultValue);
  el.value = el.defaultValue = percent(value(m, "boxes")[i].bbox[side]);
}
export function addBox(m, bbox = [.25, .25, .75, .75]) { set(m, {boxes: [...value(m, "boxes") || [], {bbox, desc: ""}]}); }
export function removeBox(m, i) { set(m, {boxes: value(m, "boxes").filter((_, at) => at !== i)}); }
// A drag on the picture makes a thing. On a thing it moves it, and on its corner it changes its size; the fields below follow.
// Beside the things a finger that goes up or down scrolls the page, as anywhere else.
let drag = null;
const spot = event => { const {top, left, width, height} = $("#draw").getBoundingClientRect(); return [(event.clientY - top) / height, (event.clientX - left) / width]; };
export function startDrag(event) {
  if (event.button || !event.isPrimary || !event.target.closest("#draw")) return;
  const m = S.manifests[S.model], boxes = value(m, "boxes") || [], on = event.target.closest("[data-mark]"), i = on ? Number(on.dataset.mark) : boxes.length, [y, x] = spot(event);
  if (i < 64) drag = {m, i, id: event.pointerId, y, x, fresh: !on, sizes: !on || event.target.matches("i"), from: on ? boxes[i].bbox : [y, x, y, x]};
}
export function moveDrag(event) {
  if (!drag || event.pointerId !== drag.id) return;
  if (!$("#draw")) { drag = null; return; } // another page was opened
  const {m, i, fresh, sizes, from: [top, left, bottom, right]} = drag, [y, x] = spot(event).map((at, axis) => at - (axis ? drag.x : drag.y));
  const area = $("#draw"), fit = (low, high, by) => Math.min(high, Math.max(low, by));
  if (!drag.box && Math.hypot(y * area.clientHeight, x * area.clientWidth) < 4) return; // so far it is a click
  const [down, across] = [fit(-top, 1 - bottom, y), fit(-left, 1 - right, x)], [low, far] = [fit(0, 1, bottom + y), fit(0, 1, right + x)];
  drag.box = (sizes ? [Math.min(top, low), Math.min(left, far), Math.max(top, low), Math.max(left, far)] : [top + down, left + across, bottom + down, right + across]).map(side => Math.round(side * 1000) / 1000);
  if (!fresh) moveBox(m, i, drag.box);
  else if (!lay(i, drag.box)) { area.insertAdjacentHTML("beforeend", mark({}, i)); lay(i, drag.box); }
}
function moveBox(m, i, bbox) {
  changeBox(m, i, box => ({...box, bbox}));
  bbox.forEach((side, edge) => { const el = $(`#box-${i}-${edge}`); if (el) el.value = el.defaultValue = percent(side); });
}
// Gives the number of the thing whose words come next: a new one, or one that was only clicked.
export function endDrag(event) {
  if (!drag || event.pointerId !== drag.id) return;
  const {m, i, fresh, from, box} = drag, cancelled = event.type === "pointercancel";
  drag = null;
  if (!fresh) {
    if (cancelled && box) moveBox(m, i, from);
    return box || cancelled ? undefined : i;
  }
  if (!box || cancelled || box[2] - box[0] < .01 || box[3] - box[1] < .01) return void $(`#draw [data-mark="${i}"]`)?.remove();
  addBox(m, box);
  return i;
}
export const sentBoxes = boxes => boxes.map(({bbox, desc}) => ({bbox, desc: desc.trim()}));
// What stops Generate in these settings: the field, what is wrong there and what helps
function unusable({sigmas = [], boxes = []}) {
  if (!sigmas.every(x => x > 0 && x <= 1)) return ["f-sigmas", t("Noise levels are numbers above 0, up to 1."), t("Put commas between them, for example {0}.", ltr("1, 0.6, 0.2"))];
  for (const [i, {desc, bbox: [top, left, bottom, right]}] of boxes.entries()) {
    if (!desc) return [`box-${i}`, t("One thing in the list has no words."), t("Say what to draw there, or remove it.")];
    if (left >= right || top >= bottom) return [`box-${i}-${left >= right ? 3 : 2}`, t("{0} needs a width and a height.", desc), t("Right must be larger than Left, and Bottom larger than Top.")];
  }
}
const isBoxes = v => Array.isArray(v) && v.every(box => typeof box?.desc === "string" && Array.isArray(box.bbox) && box.bbox.length === 4 && box.bbox.every(side => Number.isFinite(side) && side >= 0 && side <= 1));
const drawn = blob => createImageBitmap(blob).catch(() => { throw {message: t("That file could not be read as a picture."), hint: t("Try a PNG, JPEG or WebP file.")}; });
// In a single-file slot the last choice wins, even if an older file finishes decoding later.
const latest = new WeakMap();
let selection = 0;
// What an MP4 or MOV says about its picture. A browser does not tell the number of frames, and may not open H.265.
function tables(data) {
  const view = new DataView(data), word = at => String.fromCharCode(...new Uint8Array(data, at, 4));
  let scale, film;
  const walk = (at, end, track) => {
    for (let size; at + 8 <= end; at += size) {
      const name = word(at + 4);
      let from = at + 8;
      size = view.getUint32(at) || end - at;
      if (size === 1) [size, from] = [Number(view.getBigUint64(from)), from + 8];
      if (name === "mdat" && at + size > end) throw new Error("cut short");
      if (size < 8 || at + size > end) return;
      const long = from < end && view.getUint8(from) === 1, time = at => long ? Number(view.getBigUint64(at)) : view.getUint32(at);
      if (name === "trak") { const own = {}; walk(from, at + size, own); if (own.pictures) film ??= own; }
      else if (["moov", "mdia", "minf", "stbl"].includes(name)) walk(from, at + size, track);
      else if (name === "mvhd") scale = view.getUint32(from + (long ? 20 : 12));
      else if (name === "tkhd") Object.assign(track, {shown: time(from + (long ? 28 : 20)), width: view.getUint32(from + (long ? 88 : 76)) >>> 16, height: view.getUint32(from + (long ? 92 : 80)) >>> 16});
      else if (name === "mdhd") track.lasts = time(from + (long ? 24 : 16)) / view.getUint32(from + (long ? 20 : 12));
      else if (name === "vmhd") track.pictures = true;
      else if (name === "stsd") {
        track.codec = word(from + 12);
        for (let i = from; i + 12 < at + size; i++) if (word(i) === "colr") track.hdr = [16, 18].includes(view.getUint16(i + 10)); // the two curves of HDR
      }
      else if (name === "stsz") track.count = view.getUint32(from + 8);
    }
  };
  walk(0, data.byteLength);
  const {shown, width, height, lasts, codec, hdr, count} = film, seconds = Math.min(shown / scale || lasts, lasts); // a trimmed video keeps frames that it does not show
  return {width, height, codec, hdr, seconds, frames: Math.round(count * seconds / lasts)};
}
const unreadable = () => ({message: t("That file could not be read as a video."), hint: t("Try an MP4, MOV, MKV or WebM file.")});
const tooLong = most => ({message: t("This video is too long for its size."), hint: most ? t("At this size it can last {0} seconds. Make it shorter or smaller, then add it again.", most) : t("Make it shorter or smaller, then add it again.")});
// The first frame of a video to change stands for it, and its length limits the part. A browser that cannot open it still sends it.
async function filmed(ref, m) {
  const data = await ref.blob.arrayBuffer(), start = String.fromCharCode(...new Uint8Array(data.slice(0, 8)));
  let told = {};
  if (start.endsWith("ftyp")) try { told = tables(data); } catch { throw unreadable(); }
  else if (!start.startsWith("\x1a\x45\xdf\xa3")) throw unreadable(); // not Matroska or WebM
  if (told.hdr || /^(av01|ap..)$/.test(told.codec)) throw {message: t("The model cannot read this kind of video."), hint: t("Save it as H.264 without HDR, then add it again.")}; // nor AV1 and ProRes
  const whole = side => Math.floor(side / STEP) * STEP, most = longest(m, whole(told.width), whole(told.height)); // the engine counts every frame, also outside the part
  if (told.frames > most) throw tooLong((Math.floor(most * told.seconds / told.frames * 10) / 10).toFixed(1));
  const seen = await see("video", ref.blob).catch(error => { if (error?.code === 3 && !/^h[ev]/.test(told.codec)) throw unreadable(); }); // 3: damaged; some browsers say it of good H.265 too
  const seconds = Math.round((told.seconds || seen?.seconds) * 100) / 100;
  return Object.assign(ref, {film: true}, seen && {width: seen.width, height: seen.height, url: URL.createObjectURL(seen.thumb)}, seconds > 0 && seconds < Infinity && {seconds});
}
// With no role, the first free place takes the file.
export async function addRefs(files, role) {
  if (S.kind === "upscale") return addSources(files);
  const {kind} = S, at = S[kind], m = S.manifests[at.model], order = ++selection;
  let stale = () => false;
  at.problem = null;
  resetPreview(kind);
  try {
    for (const file of files) {
      const film = /^video\//.test(file.type) || /\.mkv$/i.test(file.name), sound = /^audio\//.test(file.type);
      const fits = roles(m).filter(([, input]) => isFilm(input) === film && isSound(input) === sound);
      // A mask goes only where it was put: another picture replaces the first one.
      const to = role ?? (fits.find(([name, input]) => name !== "mask" && (at.refs[name]?.length ?? 0) < (input.max_items ?? 1)) ?? fits[0])?.[0];
      // Never a video for its sound alone, unless it was chosen there.
      if (!to && film && Object.values(m.inputs).some(isFilm)) throw {message: t("Changing a video needs an NVIDIA graphics card and Linux."), hint: t("To use only its sound, choose the file under Sound.")};
      if (!to) throw {message: t("This model cannot use that file."), hint: t("Choose another model, or continue without it.")};
      const change = isFilm(m.inputs[to]);
      if (filled(m, !change)) throw {message: t("A video to change is used without other files."), hint: t("Remove what is there, then add the file again.")};
      if (change && file.size > MOST) throw {message: t("This video is too large."), hint: t("It can have up to 18 MB. Make it shorter or smaller, then add it again.")};
      const room = most(m, to), ref = {name: file.name || t("Picture"), blob: file};
      const list = at.refs[to] ??= [];
      // One new file may replace the one that is there. The rest of a drop may not.
      if (list.length >= room && (room > 1 || file !== files[0])) {
        const all = role ? room : fits.reduce((sum, [name, input]) => sum + (name === "mask" ? 0 : input.max_items ?? 1), 0);
        if (!stale()) at.problem = {message: all > 1 ? t("This model takes up to {0} pictures.", all) : t("This model takes one file of this kind."), hint: t("The others were not added.")};
        continue; // a file of another kind may still have its place
      }
      if (room === 1 && latest.get(list) > order) continue;
      if (room === 1) latest.set(list, order);
      stale = () => at.refs[to] !== list || (room === 1 && latest.get(list) !== order);
      if (change) {
        await filmed(ref, m);
        if (stale()) { if (ref.url) URL.revokeObjectURL(ref.url); continue; }
        for (const name of [...PART, ...CHOICES]) delete S.values[m.id]?.[name];
      } else if (isSound(m.inputs[to])) {
        await decode(file, 48000).catch(() => { throw {message: t("That file could not be read as sound."), hint: t("Try a WAV or MP3 file.")}; });
        if (stale()) continue;
      } else {
        const image = await drawn(file), ratio = image.width / image.height;
        Object.assign(ref, {width: image.width, height: image.height});
        image.close?.();
        if (stale()) continue;
        // A picture made here, worked from with the seed that made it, comes out almost unchanged.
        const saved = kind === "image" && await settingsIn(file).catch(() => null); // a damaged one is an ordinary picture
        if (stale()) continue;
        const seed = S.values[m.id]?.seed; // text when typed, a number when restored
        if (to === "image" && typeof saved?.prompt === "string" && S.models.get(saved.model)?.kind === "image") ref.saved = saved;
        if (!pictured(kind)) takeShape(m, ratio);
        if (seed !== undefined && seed !== "" && saved?.settings?.seed === Number(seed)) {
          delete S.values[m.id].seed;
          note(t("Seed cleared, so that the picture can change."));
        }
        ref.url = URL.createObjectURL(file);
      }
      if (list.length >= room) unref(kind, to, room - 1);
      list.push(ref);
    }
  } catch (error) { if (!stale()) at.problem = error.message ? error : {message: String(error), hint: ""}; }
  if (S.kind === kind) drawBox();
}
// A picture made here carries its model, prompt and settings: a PNG text chunk named multimodal.
async function settingsIn(file) {
  const bytes = new Uint8Array(await file.arrayBuffer()), view = new DataView(bytes.buffer), text = (from, to) => new TextDecoder().decode(bytes.subarray(from, to));
  if (text(1, 4) !== "PNG") return;
  for (let at = 8; at + 12 <= bytes.length; at += 12 + view.getUint32(at))
    if (text(at + 4, at + 19) === "iTXtmultimodal\0") return JSON.parse(text(at + 23, at + 8 + view.getUint32(at)));
}
// Its button brings the settings back, and the prompt into an empty box. The picture leaves with that: working from it would make another one.
export async function useSettings(i) {
  const {refs} = S.image, ref = refs.image[i], {saved} = ref, here = () => S.kind === "image" && refs.image.includes(ref);
  await choose(saved.model, here);
  if (!here()) return;
  const m = S.manifests[saved.model], set = {};
  if (!m) return drawBox(); // choose() says why
  for (const [name, p] of Object.entries(m.params)) { // the file may come from anywhere: only values of the right type and range
    const v = saved.settings?.[p.server || name];
    const right = name === "boxes" ? isBoxes(v) : name === "sigmas" ? Array.isArray(v) && v.every(Number.isFinite) : p.type === "int" || p.type === "float" ? Number.isFinite(v) : typeof v === (p.type === "bool" ? "boolean" : "string");
    if (right && !(v > p.max || v < p.min)) set[name] = name === "sigmas" ? v.join(", ") : v;
  }
  if (S.values[m.id]?.embed_settings === false) set.embed_settings = false;
  if (S.values[m.id]?.text_encoder) set.text_encoder = S.values[m.id].text_encoder;
  if (S.values[m.id]?.offload) set.offload = true;
  unref("image", "image", refs.image.indexOf(ref));
  S.values[m.id] = set;
  delete S.before[m.id]; // or the size would go with the picture
  if (!$("#text").value.trim()) $("#text").value = saved.prompt;
  $("#text").focus();
  grow();
  drawBox();
  note(saved.images ? t("Settings are back. Add the pictures it was made from.") : t("Settings are back. Add it again to work from the picture."));
}
export function unref(kind, role, i) {
  const [ref] = S[kind].refs[role].splice(i, 1);
  if (ref?.url) URL.revokeObjectURL(ref.url);
}
// Models refuse pictures of an odd size. A frame fills the video; a picture to change keeps its own shape, up to the largest side.
// shortcut: ten detailed pictures can pass the 18 MB of one request; send JPEG once the image route takes it.
async function prepare(m, kind, ref, input, {width, height, frames, fps, audio_start_time: from = 0}) {
  if (isFilm(input)) return {name: ref.name, blob: ref.blob}; // as it is
  if (isSound(input)) { // no whole song, since one request holds a few minutes at most, but enough to make the video longer later
    const all = (await decode(ref.blob, 48000)).pcm, pcm = all.slice(0, Math.ceil((from + Math.max(30, frames / fps + .1)) * 48000));
    return {name: ref.name, blob: new Blob([wavHeader(pcm.length * 2, 48000), pcm], {type: "audio/wav"})};
  }
  const image = await drawn(ref.blob), most = Math.min(2048, m.params.width.max), k = Math.min(1, most / Math.max(image.width, image.height));
  const side = v => Math.max(2 * STEP, Math.round(v * k / STEP) * STEP), [w, h] = kind === "video" ? [width, height] : [side(image.width), side(image.height)];
  return {name: ref.name, blob: await cut(image, image.width, image.height, w, h).convertToBlob({type: "image/png"})};
}
function cut(image, from, high, w, h) { // the middle of the picture, in the shape asked for
  const canvas = new OffscreenCanvas(w, h), k = Math.max(w / from, h / high);
  canvas.getContext("2d").drawImage(image, (w - from * k) / 2, (h - high * k) / 2, from * k, high * k);
  return canvas;
}

// The queue
// A download can outlast work on the prompt or attachments. A newly chosen file
// counts immediately, even before decoding finishes and it appears in refs.
export function sameDraftAfterDownload() {
  const {kind} = S, at = S[kind], {model} = at;
  const state = () => JSON.stringify([selection, $("#text").value, S.values[model], S.runOn[model], previews[kind].enabled]);
  const files = () => Object.values(at.refs).flat();
  const draft = state(), original = files();
  return () => {
    const current = files();
    return S.kind === kind && at.model === model && state() === draft &&
      original.length === current.length && original.every((file, i) => file === current[i]);
  };
}
const sentEncoder = take => take.text_encoder ? {text_encoder: take.text_encoder} : {};
const chance = () => Math.floor(Math.random() * 2 ** 31);
// Every picture is a result of its own.
function cutOut(m) {
  const at = S.image, pictures = at.refs.image ?? [], [left] = unused(m);
  if (!pictures.length) return $("#refs input")?.click();
  at.problem = null;
  if (left) {
    at.problem = cannotUse(m, left);
    drawBox();
    return $("#refs .off button").focus();
  }
  const there = inCloud(m.id), set = params(m);
  for (const ref of pictures)
    add({kind: "image", cutout: true, text: ref.name, tone: letters(m.id) % TONES, key: keyOf(m.id), model: m.id, ...placed(m, {...set}, there), values: {...S.values[m.id]}, refs: {image: [ref]}, format: "png", width: ref.width, height: ref.height});
}
// The route of the model takes the file itself: a PNG or a JPEG goes unchanged, and may be as large as curl may send.
// It reads no other kind, so what else the browser reads goes as a PNG of the same size.
async function upload(take) {
  const form = new FormData(), [{blob, name}] = take.refs.image;
  for (const [field, v] of Object.entries({model: take.key, ...sentDevice(take), ...take.set, stream: true})) form.append(field, v);
  let picture = blob;
  if (!/^image\/(png|jpeg)$/.test(blob.type)) {
    const image = await drawn(blob);
    picture = await cut(image, image.width, image.height, image.width, image.height).convertToBlob({type: "image/png"});
  }
  form.append("image", picture, name);
  return form;
}
let preparing = false;
export async function create() {
  if (S.kind === "upscale") return upscaleAll();
  const {kind} = S, at = S[kind], text = $("#text").value.trim(), m = S.manifests[at.model];
  if (cutsOut(m)) return cutOut(m);
  if (!text) return $("#text").focus();
  at.problem = null;
  const there = inCloud(m.id); // before the pictures are prepared: the model may be moved meanwhile
  const all = params(m, true), refs = {}, film = source(m), [left] = unused(m);
  if (left) {
    at.problem = cannotUse(m, left);
    drawBox();
    return $("#refs .off button").focus();
  }
  if (film) {
    const [from, to] = partOf(m, film);
    if (!(from < to)) {
      at.problem = {message: t("The part to change must end after it starts."), hint: t("Check From second and To second.")};
      drawBox();
      return $("#f-" + PART[1]).focus();
    }
    const off = CHOICES.filter(name => value(m, name) === false);
    if (off.includes("retake_video") && off.includes("retake_audio")) {
      at.problem = {message: t("Nothing is chosen to change."), hint: t("Tick Change the picture, Change the sound, or both.")};
      drawBox();
      return $("#f-retake_video").focus();
    }
    for (const name of KEPT) delete all[name];
    [all[PART[0]], all[PART[1]]] = [from, to];
    for (const name of off) all[name] = false;
  }
  const wrong = unusable(all);
  if (wrong) {
    const [field, message, hint] = wrong;
    at.problem = {message, hint};
    drawBox();
    $("#settings").open = true;
    const el = $("#" + field);
    el.focus();
    // On a phone the message beside Generate is out of sight from here.
    return (el.closest(".place") ?? el.parentNode).insertAdjacentHTML("afterend", `<div class="beside" aria-hidden="true">${problem(at.problem)}</div>`);
  }
  const preview = previews[kind], requestedPreview = preview.enabled && canPreview(m, there);
  const requestedPreviewGeneration = preview.generation;
  preview.enabled = false;
  if (!(all.seed >= 0)) all.seed = chance(); // none, or -1
  const count = kind === "image" ? howMany(m) : 1;
  if (preparing) return; // a second press while the pictures are prepared does not ask twice
  preparing = true;
  keepText();
  try {
    // Freeze all roles before preparing the first file. The next run can already be edited.
    const selected = offered(m).map(([role, input]) => [role, input, at.refs[role]?.slice(0, input.max_items ?? 1)]);
    for (const [role, input, files] of selected) if (files?.length)
      refs[role] = await Promise.all(files.map(ref => prepare(m, kind, ref, input, all)));
  } catch (error) { at.problem = error; giveBack(kind, text); return drawBox(); }
  finally { preparing = false; }
  for (let i = 0; i < count; i++) // each picture is a result of its own, with the next seed
    add({kind, text, tone: letters(m.id) % TONES, key: keyOf(m.id), model: m.id, ...placed(m, {...all, seed: all.seed + i}, there), values: {...S.values[m.id]}, before: sizedBy(m), refs, format: m.outputs.default, width: film ? film.width : all.width, height: film ? film.height : all.height, preview: requestedPreview && requestedPreviewGeneration === preview.generation});
}
export function add(what) {
  const take = {voice: "", seconds: 0, bars: [], ...what, id: Math.max(Date.now(), (S.takes.at(-1)?.id ?? 0) + 1), done: false};
  if (take.kind === "video") take.silent = silentVideo(take); // History can open before the model loads.
  if (take.preview) previewTakes.add(take);
  delete take.preview;
  S.takes.push(take);
  queue.push(take);
  const open = screenOf(take) === S.screen; // preparing pictures takes a moment, and the other screen may be open by now
  if (open) $("#tiles").prepend(tile(take));
  if (now?.take.kind !== take.kind || current()?.done) select(take);
  if (open && matchMedia("(max-width:860px)").matches) $("#stage").scrollIntoView({block: "start"}); // there the results are under the form
  drawQueue();
  drawEmpty();
  drawBox();
  work();
}
async function work() {
  if (now || !queue.length) return;
  const take = queue.shift(), job = now = {take, stop: new AbortController(), began: performance.now(), step: 0}, watch = setInterval(tell, 500);
  const asked = isCold(job), made = take.kind === "upscale";
  redraw(take);
  const replay = retrying.get(take);
  retrying.delete(take);
  let snapshot = replay, response, terminal, last;
  try {
    const m = replay && !take.cloud ? null : await manifest(take.model); // Cloud's request is built from the model each time
    const fields = replay || made || take.cutout ? null
      : {model: take.key, ...sentDevice(take), ...sentEncoder(take), prompt: take.text, params: {...take.set, stream: true}};
    const own = take.cutout && !take.cloud; // its request is made of the take
    const roles = own || made ? [] : replay?.roles ?? Object.entries(take.refs).map(([role, list]) =>
      ({role, multiple: m.inputs[role].max_items > 1, blobs: list.map(ref => ref.blob)}));
    if (!replay && !made && (take.kind === "image" || !take.cloud)) snapshot = {settings: JSON.stringify(fields), roles};
    const inputs = {};
    for (const {role, multiple, blobs} of roles) {
      const all = await Promise.all(blobs.map(async blob => base64(new Uint8Array(await blob.arrayBuffer()))));
      inputs[role] = multiple ? all : all[0];
    }
    if (made) await asked, response = await upscaleRequest(take, m, job.stop.signal);
    else if (take.cloud) {
      const [path, body] = cloudRequest(m, {prompt: take.cutout ? undefined : take.text, params: {...take.set, stream: true}, inputs});
      response = await cloudFetch(path, {body, signal: job.stop.signal, take});
    } else if (own) await asked, response = await api("/v1/images/edits", {body: await upload(take), signal: job.stop.signal});
    else await asked, response = await api("/v1/generate", {body: {...(snapshot ? JSON.parse(snapshot.settings) : fields), ...previewTakes.has(take) && {preview: true}, inputs}, signal: job.stop.signal});
    for await (const event of eventsOf(response)) {
      if (event.error) {
        if (event.type === "error") terminal = event.error;
        throw event.error;
      }
      if (!event.steps) { last = event; continue; }
      if (event.preview_b64 && previewTakes.has(take)) {
        const shown = await paintPreview($("#stage canvas"), event.preview_b64, job.stop.signal, () => now === job &&
          previewTakes.has(take) && S.screen === screenOf(take) && S[take.kind].model === take.model && current() === take);
        if (shown) { job.preview = true; tell(); }
      }
      abortIfStopped(job);
      job.at = performance.now();
      if (!job.step || event.step <= job.step) { job.first = event.step; job.since = job.at; }
      Object.assign(job, {step: event.step, steps: event.steps});
      tell();
    }
    abortIfStopped(job);
    if (!last?.b64_json) throw {message: t("The model stopped before the end."), hint: t("Try again, or choose a smaller size.")};
    const file = new Blob([bytesOf(last.b64_json)], {type: isClip(take) ? "video/mp4" : made ? `image/${take.format === "jpg" ? "jpeg" : take.format}` : "image/png"});
    abortIfStopped(job);
    take.took = performance.now() - job.began;
    if (last.effective?.retake) Object.assign(take, {fps: last.effective.fps, silent: !last.effective.audio}); // those of the video it changed
    if (made) Object.assign(take, {width: last.effective?.width, height: last.effective?.height, fps: last.effective?.fps});
    take.done = true;
    await keep(take, file);
    look(isClip(take) ? "video" : "image", file).then(seen => { // not awaited: a hidden tab opens no video until somebody looks
      if (!seen || !S.takes.includes(take)) return;
      Object.assign(take, seen);
      retile(take);
      if (S.screen === screenOf(take) && S.on === take.id) drawPlayer();
      return amend(take, seen);
    });
  } catch (error) {
    const cancelled = error.name === "AbortError" || job.stop.signal.aborted;
    const offer = snapshot && !cancelled && !replay && !last?.b64_json && ["media_generation_failed", "runner_out_of_memory"].includes(terminal?.code);
    // A file that could not be upscaled keeps its tile: of several, it says which one. A deleted model is not its fault.
    const bad = made && !cancelled && error.code !== "model_not_pulled";
    const words = !take.cutout && !made;
    if (words) giveBack(take.kind, take.text);
    // If the box has other words by now, the failed one keeps its tile, with its words and what went wrong.
    const kept = offer || bad || words && !replay && !cancelled && holds(take.kind) !== take.text; // a Retry is offered once
    if (kept) failed.set(take, {snapshot: offer || bad ? snapshot : undefined, message: offer ? terminal.message || (take.kind === "video" ? t("Video generation failed.") : t("Picture generation failed.")) : error.message || String(error)});
    else {
      if (replay && !cancelled && document.getElementById("t-" + take.id)?.contains(document.activeElement)) $("#text").focus();
      drop(take);
    }
    if (!cancelled) S[take.kind].problem = take.kind === "image" && response && !terminal && !last?.b64_json && !["runner_unavailable", "runner_out_of_memory"].includes(error.code)
      ? {message: t("The picture outcome is unknown."), hint: t("The connection ended without a result or a confirmed generation error.")}
      : take.refs.video && /too large|longer than/.test(error.message) ? tooLong() // the engine names settings that a video to change hides
      : made && /memory/i.test(error.message) ? {...error, hint: t("Set Tile size, for example 512, and try again.")}
      : error.message ? error : {message: String(error), hint: ""};
    if (bad) S.upscale.problem = {...S.upscale.problem, message: t("{0}: {1}", S.upscale.problem.message, take.text)};
  }
  clearInterval(watch);
  previewTakes.delete(take); // Retry reuses the same take, without another opt-in.
  now = null;
  rememberRetryFocus(take, replay);
  drawQueue();
  if (take.done || failed.has(take)) redraw(take, take.done);
  if (S.kind === take.kind) drawBox();
  else if (!picturesBusy()) drawDock();
  work();
}
const abortIfStopped = job => {
  if (job.stop.signal.aborted) throw new DOMException(t("The request was cancelled."), "AbortError");
};
export async function paintPreview(canvas, encoded, signal, current) {
  let bitmap;
  try { bitmap = await createImageBitmap(new Blob([Uint8Array.from(atob(encoded), c => c.charCodeAt(0))], {type: "image/png"})); }
  catch { return false; }
  try {
    if (!canvas?.isConnected || signal.aborted || !current()) return false;
    const context = canvas.getContext("2d"), scale = Math.min(canvas.width / bitmap.width, canvas.height / bitmap.height);
    if (!context) return false;
    const width = bitmap.width * scale, height = bitmap.height * scale;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
    return true;
  } catch {
    return false;
  } finally { try { bitmap.close?.(); } catch {} }
}
const picture = async (kind, url) => {
  if (kind === "image") { const image = new Image(); image.src = url; await image.decode(); return image; }
  const film = document.createElement("video");
  Object.assign(film, {muted: true, preload: "auto", src: url});
  await new Promise((done, fail) => { film.onloadeddata = done; film.onerror = () => fail(film.error); });
  return film;
};
export async function see(kind, file) { // a small copy for the grid
  const url = URL.createObjectURL(file);
  try {
    const image = await picture(kind, url), width = image.videoWidth ?? image.naturalWidth, height = image.videoHeight ?? image.naturalHeight, k = Math.min(1, 320 / Math.min(width, height));
    return {width, height, seconds: image.duration ?? 0, thumb: await cut(image, width, height, Math.round(width * k), Math.round(height * k)).convertToBlob({type: "image/webp", quality: .8})};
  } finally { URL.revokeObjectURL(url); }
}
const look = (kind, file) => see(kind, file).catch(() => {}); // a browser that cannot open it can still save it
// On WebKitGTK a seek (including a loop) can read the wrong bytes once a blob: clip exceeds the 2 MiB ring buffer.
function videoData(file) {
  if (file.size <= 2 * 1024 * 1024 || !navigator.platform.startsWith("Linux") || !navigator.vendor.startsWith("Apple")) return;
  return new Promise(done => {
    const reader = new FileReader();
    reader.onloadend = () => done(reader.result); // fall back to the blob URL if the read fails
    reader.readAsDataURL(file);
  });
}
async function lastFrame(file) {
  const data = await videoData(file), url = data || URL.createObjectURL(file);
  try {
    const film = await picture("video", url);
    await new Promise((done, fail) => { film.onseeked = done; film.onerror = fail; film.currentTime = Math.max(0, film.duration - .01); });
    return await cut(film, film.videoWidth, film.videoHeight, film.videoWidth, film.videoHeight).convertToBlob({type: "image/png"});
  } finally { if (!data) URL.revokeObjectURL(url); }
}

// Results
function state(take) {
  if (now?.take !== take) return now && now.take.kind !== take.kind && take.kind !== "upscale" && now.take.kind !== "upscale" ? now.take.kind === "image" ? t("Waiting for the picture to finish") : t("Waiting for the video to finish") : t("Waiting");
  const elapsed = clock((performance.now() - now.began) / 1000);
  if (!now.steps) {
    if (take.cloud) return cloud.status?.state === "starting" ? t("Cloud is starting, {0}", elapsed) : t("Waiting for a free GPU, {0}", elapsed);
    if (isLoading(now)) return t("Loading the model, {0}", elapsed);
    if (take.cutout) return t("Removing the background, {0}", elapsed);
    if (take.kind === "upscale") return t("Upscaling, {0}", elapsed);
    if (now.cold === undefined) return t("Starting, {0}", elapsed);
    return Object.keys(take.refs).length ? t("Reading the prompt and your files, {0}", elapsed) : t("Reading the prompt, {0}", elapsed);
  }
  // A video to upscale counts the frames that are done, the others the step being computed.
  const step = now.step === now.steps ? t("Finishing") : take.kind === "upscale" ? t("Frame {0} of {1}", now.step, now.steps) : t("Step {0} of {1}", now.step + 1, now.steps);
  const status = now.preview ? t("Rough preview, {0}", step) : step;
  const left = now.step > now.first ? ((now.at - now.since) / (now.step - now.first) * (now.steps - now.step) - (performance.now() - now.at)) / 1000 : 0;
  return left >= 90 ? t("{0}, {1} min left", status, Math.round(left / 60)) : left >= 1 ? t("{0}, {1} s left", status, Math.round(left)) : t("{0}, {1}", status, elapsed);
}
function tell() {
  if (!now) return;
  const {take, step, steps = 1} = now;
  for (const el of document.querySelectorAll(`[data-of="${take.id}"]`)) if (el.tagName === "PROGRESS") el.value = step / steps; else el.textContent = state(take);
  // What the others wait for changes when a job ends, so their words are told again too.
  for (const other of queue) for (const el of document.querySelectorAll(`[data-of="${other.id}"]:not(progress)`)) el.textContent = state(other);
}
const waiting = take => `<progress data-of="${take.id}" value="${now?.take === take ? now.step / (now.steps ?? 1) : 0}" aria-label="${t("Progress")}"></progress>`;
const squares = take => take.cutout && !take.set.mask_only ? ' class="clear"' : "";
const inside = take => take.thumb ? `<img${squares(take)} src="${URL.createObjectURL(take.thumb)}" alt="" loading="lazy">` : take.done ? icon(take.kind) : failed.has(take) ? t("Failed") : waiting(take);
function tile(take) {
  const el = document.createElement("li");
  el.id = "t-" + take.id;
  const label = failed.has(take) ? t("{0}, failed", take.text) : take.text;
  el.innerHTML = `<button type="button" data-tool="select" aria-label="${esc(label)}" title="${esc(take.text)}">${inside(take)}${star(take)}${take.seconds ? `<small>${t("{0} s", take.seconds.toFixed(1))}</small>` : ""}</button>`;
  $("img", el)?.addEventListener("load", event => URL.revokeObjectURL(event.target.src));
  if (take.id === S.on) el.setAttribute("aria-current", "true");
  return el;
}
// What runs or waits for Cloud is cancelled, as by each tile's Cancel. Without a kind, pictures and clips alike.
export function cancelCloud(kind) {
  const held = take => take.cloud && (!kind || take.kind === kind);
  for (const take of queue.filter(held).reverse()) usePicture(take, "cancel"); // the waiting ones first, so that none starts
  if (now && held(now.take)) now.stop.abort();
}
export const drawTiles = () => { drawQueue(); $("#tiles").replaceChildren(...listed(S.screen).map(tile)); };
// One press for the whole queue of the screen on show, once there is more than one.
function drawQueue() {
  const n = picturesAsked().filter(take => screenOf(take) === S.screen).length, button = $("#cancel-all");
  button.hidden = n < 2;
  button.textContent = t("Cancel all {0}", n);
}
export function cancelAll() {
  // The waiting ones first, so that none of them starts, the newest of them first, so that its words are the ones given back.
  for (const take of queue.filter(take => screenOf(take) === S.screen).reverse()) usePicture(take, "cancel");
  if (now && screenOf(now.take) === S.screen) usePicture(now.take, "cancel");
}
export function retile(take) {
  const old = document.getElementById("t-" + take.id), focus = old?.contains(document.activeElement);
  old?.replaceWith(tile(take));
  if (focus) $("button", document.getElementById("t-" + take.id)).focus({preventScroll: true});
}
function redraw(take, fresh) {
  retile(take);
  if (S.screen === screenOf(take) && S.on === take.id) select(take, S.screen, fresh);
}
// A completed image or video can grow the stage after the focused tile was restored.
function rememberRetryFocus(take, replay) {
  const focused = document.activeElement;
  if (!replay || !take.done || !document.getElementById("t-" + take.id)?.contains(focused)) return;
  // Wide screens scroll #results and phones scroll #create. A tile the user has scrolled fully away from stays there.
  const at = focused.getBoundingClientRect();
  if (["#create", "#results"].every(query => { const view = $(query).getBoundingClientRect(); return at.top < view.bottom && at.bottom > view.top; })) revealRetry.add(take);
}
function revealRetryFocus(take) {
  requestAnimationFrame(() => {
    const tile = document.getElementById("t-" + take.id), focused = document.activeElement;
    if (current() === take && tile?.contains(focused)) focused.scrollIntoView({block: "nearest", inline: "nearest"});
  });
}
function silentVideo(take) {
  if (take.silent != null) return take.silent;
  if (take.set?.audio != null) return !take.set.audio;
  const params = S.manifests[take.model]?.params;
  return !!params && (!params.audio || params.audio.default === false);
}
// Use the browser's controls until there is a timeline, and again in full screen.
export function enhanceVideo(film, fps = Number(film.dataset.fps), silent = false) {
  if (film.nextElementSibling?.classList.contains("clip-controls")) return;
  film.controls = true;
  const bar = document.createElement("div");
  bar.className = "clip-controls";
  bar.hidden = true;
  bar.dir = "ltr";
  bar.setAttribute("role", "group");
  bar.setAttribute("aria-label", t("Video playback"));
  const seek = document.createElement("input"), time = document.createElement("span"), speed = document.createElement("select");
  Object.assign(seek, {type: "range", min: 0, step: "any"});
  seek.setAttribute("aria-label", t("Video position"));
  speed.setAttribute("aria-label", t("Playback speed"));
  for (const rate of [.25, .5, 1, 1.5, 2]) speed.add(new Option(rate + "×", rate));
  speed.value = film.playbackRate;
  speed.onchange = () => { film.playbackRate = Number(speed.value); };
  const button = (label, symbol, action) => {
    const el = document.createElement("button");
    el.type = "button";
    el.title = label;
    el.setAttribute("aria-label", label);
    el.innerHTML = symbol;
    el.onclick = action;
    bar.append(el);
    return el;
  };
  const glyph = path => `<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
  bar.append(seek);
  const toggle = () => film.paused ? film.play().catch(() => note(t("Press play to try again."))) : film.pause();
  const play = button(t("Play"), icon("play"), toggle);
  let frame;
  const tick = () => {
    if (film.paused || !film.isConnected) return;
    sync();
    frame = requestAnimationFrame(tick);
  };
  const state = () => {
    play.setAttribute("aria-label", play.title = film.paused ? t("Play") : t("Pause"));
    play.innerHTML = icon(film.paused ? "play" : "pause");
    cancelAnimationFrame(frame);
    tick();
  };
  const byFrame = Number.isFinite(fps) && fps > 0;
  function step(delta) {
    film.pause();
    const next = byFrame ? (Math.floor(film.currentTime * fps + .001) + delta) / fps : film.currentTime + delta / 10;
    film.currentTime = Math.max(0, Math.min(next, film.duration));
  }
  button(byFrame ? t("Previous frame") : t("Back 0.1 seconds"), glyph("M5 5v14M19 5 9 12l10 7z"), () => step(-1));
  button(byFrame ? t("Next frame") : t("Forward 0.1 seconds"), glyph("M19 5v14M5 5l10 7-10 7z"), () => step(1));
  bar.append(time, speed);
  if (!silent) {
    const mute = button(t("Mute"), "", () => { film.muted = !film.muted; });
    const sound = () => {
      mute.setAttribute("aria-label", mute.title = film.muted ? t("Unmute") : t("Mute"));
      mute.innerHTML = glyph("M3 9h4l5-4v14l-5-4H3z" + (film.muted ? "M16 9l6 6m0-6-6 6" : "M15 9q3 3 0 6M18 6q6 6 0 12"));
    };
    film.addEventListener("volumechange", sound);
    sound();
  }
  const sync = () => {
    if (bar.hidden || !Number.isFinite(film.duration)) return;
    seek.value = film.currentTime;
    time.textContent = t("{0} / {1} s", film.currentTime.toFixed(2), film.duration.toFixed(2));
    seek.setAttribute("aria-valuetext", time.textContent);
  };
  const layout = () => {
    bar.hidden = film.controls = !Number.isFinite(film.duration) || film.duration <= 0 || document.fullscreenElement === film || !!film.webkitDisplayingFullscreen;
    if (!bar.hidden) { seek.max = film.duration; sync(); }
  };
  if (film.requestFullscreen || film.webkitEnterFullscreen) {
    button(t("Full screen"), glyph("M9 4H4v5m11-5h5v5M9 20H4v-5m11 5h5v-5"), async () => {
      try {
        bar.hidden = film.controls = true;
        if (film.requestFullscreen) await film.requestFullscreen(); else film.webkitEnterFullscreen();
      } catch { layout(); note(t("Full screen is unavailable.")); }
    });
  }
  seek.oninput = () => { film.currentTime = seek.valueAsNumber; };
  film.addEventListener("click", () => { if (!film.controls) toggle(); });
  for (const event of ["play", "pause"]) film.addEventListener(event, state);
  for (const event of ["timeupdate", "seeking"]) film.addEventListener(event, sync);
  for (const event of ["durationchange", "loadedmetadata", "fullscreenchange", "webkitendfullscreen"]) film.addEventListener(event, layout);
  film.addEventListener("ratechange", () => { speed.value = film.playbackRate; });
  film.after(bar);
  state(); layout();
}
let shown = "";
// Keep examples separate from generation history.
const examples = {
  image: [
    ["lake", t("Mountain sunset"), t("A small sailboat on a mountain lake at sunset.")],
    ["sign", t("Garden sign"), t("A wooden sign that says HELLO in a sunny garden")],
    ["breezy-kite", t("Red kite"), t("A red kite above a green field under a deep blue sky.")]
  ],
  video: [
    ["flight", t("Drifting kite"), t("A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.")],
    ["orchard", t("Apple blossoms"), t("Pink apple blossoms on branches sway gently in spring sunshine, a background of green grass moving in the breeze. The camera follows the wind.")]
  ]
};
const selectedExample = {image: 0, video: 0};
let exampleOpen = false; // on a narrow window the example is folded until it is asked for
// Keep the original draft while trying several prompts. An edit starts a new draft.
const sampleDraft = {};
function syncSampleDraft() {
  const {kind} = S;
  if (!(kind in examples)) return;
  const text = $("#text").value;
  if (sampleDraft[kind]?.applied !== text) delete sampleDraft[kind];
  const undo = $("#stage [data-undo-prompt]");
  if (!undo) return;
  undo.hidden = !sampleDraft[kind];
  $("#stage [data-use-prompt]").hidden = !undo.hidden && text === examples[kind][selectedExample[kind]][2];
}
function showExample(el, kind, position) {
  let restored = !position;
  const list = examples[kind], index = selectedExample[kind], [file, title, prompt] = list[index];
  const video = kind === "video";
  el.innerHTML = `<button type="button" class="chip" data-fold aria-expanded="${exampleOpen}">${t("Show the example")}</button>` + (video ? `<video class="sample-media" playsinline controls loop preload="metadata" poster="/ui/examples/${file}.webp" aria-label="${esc(title)}"></video>`
    : `<img class="sample-media" alt="${esc(prompt)}" src="/ui/examples/${file}.webp">`) +
    `<div class="sample-line"><span><strong>${video ? t("Silent example") : t("Saved example")}</strong> ${esc(prompt)}</span>
      <button type="button" class="chip" data-undo-prompt hidden title="${t("Restore previous prompt")}">${t("Undo")}</button>
      <button type="button" class="chip" data-use-prompt>${t("Use prompt")}</button></div>
    <div class="sample-choices" role="group" aria-label="${video ? t("Compare clips at the same time") : t("Sample images")}">${list.map(([file, title],i) =>
      `<button type="button" aria-pressed="${i === index}" data-example="${i}">${video ? `<b>${i ? "B" : "A"}</b>` : `<img alt="" src="/ui/examples/${file}.webp">`}<span>${esc(title)}</span></button>`).join("")}</div>`;
  if (video) {
    const film = $("video", el);
    enhanceVideo(film, 24, true);
    fetch(`/ui/examples/${file}.webm`).then(response => {
      if (!response.ok) throw Error();
      return response.blob();
    }).then(blob => {
      if (!film.isConnected) return;
      if (shown) URL.revokeObjectURL(shown);
      if (position) film.addEventListener("loadedmetadata", () => {
        film.playbackRate = position.playbackRate;
        film.currentTime = Math.min(position.currentTime, film.duration);
        restored = true;
      }, {once:true});
      film.src = shown = URL.createObjectURL(blob);
    }).catch(() => { if (film.isConnected) film.replaceWith(t("This clip is unavailable.")); });
  }
  $("[data-fold]", el).onclick = ({currentTarget: button}) => button.setAttribute("aria-expanded", exampleOpen = !exampleOpen);
  const input = $("#text");
  input.addEventListener("input", syncSampleDraft);
  syncSampleDraft();
  function replace(text, selection) {
    input.setRangeText(text, 0, input.value.length, "end");
    if (selection) input.setSelectionRange(...selection);
    input.dispatchEvent(new Event("input", {bubbles:true}));
    input.focus();
  }
  $("[data-use-prompt]", el).onclick = () => {
    if (input.value === prompt) return input.focus();
    syncSampleDraft();
    sampleDraft[kind] ??= {text: input.value, selection: [input.selectionStart, input.selectionEnd, input.selectionDirection]};
    sampleDraft[kind].applied = prompt;
    replace(prompt);
  };
  $("[data-undo-prompt]", el).onclick = () => {
    syncSampleDraft();
    const draft = sampleDraft[kind];
    if (!draft) return;
    delete sampleDraft[kind];
    replace(draft.text, draft.selection);
  };
  for (const button of el.querySelectorAll("[data-example]")) button.onclick = () => {
    const next = Number(button.dataset.example);
    if (next === index) return;
    const film = video && $("video", el);
    // Pause on the same frame, even when switching again before the clip loads.
    if (film) {
      film.pause();
      if (restored && film.readyState >= 1) {
        const {currentTime, playbackRate} = film;
        position = {currentTime, playbackRate};
      }
    }
    selectedExample[kind] = next;
    showExample(el, kind, position);
    $('[aria-pressed=true]',el)?.focus({preventScroll:true});
  };
}
export async function drawStage(fresh) {
  const take = current(), el = $("#stage"), url = shown, focus = el.contains(document.activeElement);
  if (!take) { if (examples[S.kind] && !(S.kind === "image" && cutsOut(S.manifests[S.model]))) showExample(el, S.kind); else el.replaceChildren(); }
  else if (failed.has(take)) el.innerHTML = `<p id="picture-failure" role="status" tabindex="-1">${esc(failed.get(take).message)}</p><p>${esc(take.text)}</p><div class="chips"><button type="button" class="chip" data-tool="retry" aria-describedby="picture-failure">${t("Retry")}</button><button type="button" class="chip" data-tool="dismiss-failure">${t("Dismiss")}</button></div>`;
  else if (!take.done) {
    const side = previewTakes.has(take) ? 1024 : undefined; // FLUX.2 with automatic size and no reference
    el.innerHTML = `<div class="wait"><canvas width="${take.width ?? side}" height="${take.height ?? side}"></canvas><div><b data-of="${take.id}" role="status">${esc(state(take))}</b>${waiting(take)}<button type="button" class="chip" data-tool="cancel">${t("Cancel")}</button></div></div><p>${esc(take.text)}</p>`;
  } else {
    const file = await soundOf(take).catch(() => null);
    const data = file && isClip(take) && await videoData(file);
    if (current() !== take) { revealRetry.delete(take); return; }
    if (!file) { revealRetry.delete(take); el.innerHTML = `<p>${t("This one is no longer in the browser.")}</p>`; missing(take, t("This one is no longer in the browser.")); }
    else {
      shown = data ? "" : URL.createObjectURL(file);
      el.innerHTML = isClip(take) ? `<video controls loop playsinline></video>` : take.format === "tiff" ? `<p>${t("This browser cannot show a TIFF. Save the file instead.")}</p>` : `<button type="button" data-tool="large" title="${t("Full screen")}"><img${squares(take)} src="${shown}" alt="${esc(take.text)}"></button>`;
      const film = $("video", el);
      if (revealRetry.delete(take)) (film ?? $("img", el))?.addEventListener(film ? "loadedmetadata" : "load", () => revealRetryFocus(take), {once: true});
      if (film) {
        film.onerror = () => { if (film.isConnected) el.innerHTML = `<p>${t("This browser cannot play the video. Save the file instead.")}</p>`; };
        film.src = data || shown;
        enhanceVideo(film, Number(take.fps ?? take.set?.fps ?? S.manifests[take.model]?.params.fps?.default), silentVideo(take));
        if (fresh && S.page === "video" && !micOpen()) film.play().catch(() => {});
      }
    }
  }
  if (focus) $("#picture-failure,button:not([hidden]),video", el)?.focus({preventScroll: true}); // never from Cancel onto Retry
  if (url && url !== shown) URL.revokeObjectURL(url);
}
// A cutout made again would be the same, so it offers its settings in place of another one.
export const pictureTools = take => take.cutout
  ? tool("edit", t("Change the settings")) + (take.set.mask_only ? "" : tool("video", t("Make a video from it")))
    + tool("save", esc(t("Save {0}", take.format.toUpperCase())))
  : (take.kind === "upscale" ? tool("again", t("Upscale again")) + tool("edit", t("Change the settings")) : tool("again", t("Make another")) + tool("edit", t("Change the prompt")))
  + (take.kind === "image" || take.kind === "upscale" && !take.film ? tool("image", t("Use as a reference")) + tool("video", t("Make a video from it")) : take.kind === "video" ? tool("next", t("Continue from the last frame")) : "")
  + (canCut(take) ? `<button type="button" class="chip" id="tool-cutout" data-tool="cutout">${icon("cutout")}<span>${t("Remove background")}</span></button>` : "")
  + (list("upscale").length ? `<button type="button" class="chip" id="tool-upscale" data-tool="upscale">${icon("upscale")}<span>${t("Upscale")}</span></button>` : "") + tool("save", esc(t("Save {0}", take.format.toUpperCase())));
export const pictureFacts = take => [take.name, take.kind === "video" && silentVideo(take) && t("No audio"), take.width && ltr(`${take.width} x ${take.height}`), take.seconds && t("{0} s long", take.seconds.toFixed(1)), take.set.steps && t("{0} steps", take.set.steps), take.set.seed !== undefined && t("seed {0}", take.set.seed), take.took && t("made in {0} s", (take.took / 1000).toFixed(1))].filter(Boolean).join(", ");

// Whether background removal is offered under a result: a still picture, and a model that removes backgrounds.
const canCut = take => (take.kind === "image" || take.kind === "upscale" && !take.film) && list("image").some(m => WORDLESS.includes(m.id));

// Returns nothing where the common tools of every result do the work.
const start = (kind, blob, name, media) => { // from a result
  for (const role of ["image", "video"]) S[kind].refs[role]?.slice().forEach(() => unref(kind, role, 0));
  openHash(hashOf(kind, media));
  return addRefs([new File([blob], name, {type: blob.type || "image/png"})], "image").then(() => $($("#text").hidden ? "#go" : "#text")?.focus());
};
export function usePicture(take, name) {
  if (name === "select" && failed.has(take)) {
    select(take);
    // Let Tab reach Retry from the error. Repeating Enter on the tile cannot start a request.
    $("#picture-failure")?.focus();
  } else if (name === "retry" || name === "dismiss-failure") {
    const failure = failed.get(take);
    if (!failure || !S.takes.includes(take)) return true;
    failed.delete(take);
    const focus = $("#stage").contains(document.activeElement);
    if (name === "dismiss-failure") {
      if (focus) $("#text").focus();
      drop(take);
    } else {
      moveToCloud(take);
      retrying.set(take, failure.snapshot);
      S[take.kind].problem = null;
      queue.push(take);
      redraw(take);
      drawQueue();
      drawBox();
      if (focus) $(`#t-${take.id} button`)?.focus(); // after the running stage is drawn, so all of the tile is in view
      work();
    }
  } else if (name === "cancel") {
    if (failed.has(take)) return true;
    retrying.delete(take);
    if (now?.take === take) now.stop.abort(); else { queue.splice(queue.indexOf(take), 1); drop(take); if (!take.cutout && take.kind !== "upscale") giveBack(take.kind, take.text); drawQueue(); }
  } else if (name === "again") {
    if (take.cloud && !cloud.opened) note(t("Open KittenML Cloud from the model list first."));
    else if (!S.models.has(take.model) || !take.cloud && !has(take.model, take.key.split(":")[1], take.text_encoder ?? "")) note(t("Download that model again first."));
    else { moveToCloud(take); add({...take, thumb: null, took: 0, set: take.kind === "upscale" ? {...take.set} : {...take.set, seed: chance()}}); }
  } else if (name === "edit") edit(take);
  else if (name === "large") { if (document.fullscreenElement) document.exitFullscreen(); else $("#stage").requestFullscreen?.(); }
  else if (["image", "video", "next", "upscale", "cutout", "save"].includes(name)) soundOf(take).then(async file => {
    if (name === "save") download(file, take.cutout ? `${take.text.replace(/\.[^.]*$/, "").slice(0, 40)}-${take.set.mask_only ? "mask" : "cutout"}` : take.kind === "upscale" ? `${take.text.replace(/\.[^.]*$/, "").slice(0, 40)}-upscaled` : take.text.slice(0, 40), take.format);
    else if (name === "upscale") await start("upscale", file, fileName((take.kind === "upscale" ? take.text.replace(/\.[^.]*$/, "") : take.text).slice(0, 40), take.format), screenOf(take));
    else if (name === "next") await start("video", await lastFrame(file), "last-frame.png");
    else if (name === "cutout") await imagesWith(list("image").find(m => WORDLESS.includes(m.id)).id, [new File([file], fileName((take.kind === "upscale" ? take.text.replace(/\.[^.]*$/, "") : take.text).slice(0, 40), take.format), {type: file.type || "image/png"})]);
    else await start(name, file, "picture.png");
  }).catch(() => missing(take, t("This one is no longer in the browser.")));
  else return;
  return true;
}
async function edit(take) {
  resetPreview(take.kind);
  if (!S.models.has(take.model)) return note(t("That model is not in this version."));
  if (take.cloud && !cloud.opened) return note(t("Open KittenML Cloud from the model list first."));
  if (!take.cloud && await useDevice(take.model, take.device) === false) return;
  openHash(hashOf(take.kind, screenOf(take))); // the form of this result, before it is filled
  const at = S[take.kind];
  S.picked[take.model] = take.key.slice(take.model.length + 1);
  S.values[take.model] = {...take.values, ...take.set.width && {width: take.set.width, height: take.set.height}};
  // A size that came from a picture goes back when the picture does, as it did when the result was made.
  if (take.before) S.before[take.model] = {now: `${take.set.width}x${take.set.height}`, was: take.before}; else delete S.before[take.model];
  for (const role in at.refs) while (at.refs[role].length) unref(take.kind, role, 0);
  if (!take.cutout) at.kept = null; // this result's own files stand, not ones that waited
  await loadPictures(take); // the form must not hold a stored picture: writing the record again takes it away
  // The files to upscale are added as before: that gives each its look, where a browser has one.
  if (take.kind === "upscale") await addSources(take.refs.image.map(ref => new File([ref.blob], ref.name, {type: ref.blob.type})));
  else for (const role in take.refs) at.refs[role] = role === "video" ? [await filmed({...take.refs[role][0]}, await manifest(take.model))]
    : take.refs[role].map(ref => ({...ref, ...ref.blob.type.startsWith("image/") && {url: URL.createObjectURL(ref.blob)}}));
  where(take.model, !!take.cloud);
  if (await choose(take.model) === false) return;
  if (!take.cutout && take.kind !== "upscale") $("#text").value = take.text;
  grow();
  drawBox();
  $(take.cutout || take.kind === "upscale" ? "#go" : "#text")?.focus();
}
function cutoutCommand(take, view) {
  const [{name}] = take.refs.image, {device, threads} = sentDevice(take), out = `${name.replace(/\.[^.]*$/, "")}-${take.set.mask_only ? "mask" : "cutout"}.png`;
  const settings = Object.entries(take.set);
  if (view === "Command") return ["multimodal run", take.key, quote(name), ...device ? [`--device ${device}`] : [], ...take.offload ? [`--offload ${take.offload}`] : [], ...threads ? [`--threads ${threads}`] : [], ...settings.map(([field, v]) => `--set ${field}=${v}`), "-o", quote(out)].join(" ");
  const file = /[,;"]/.test(name) ? `image=@"${name.replace(/["\\]/g, "\\$&")}"` : `image=@${name}`; // as curl reads a form
  return [`${curl()} ${location.origin}/v1/images/edits`, `-F model=${quote(take.key)}`, ...device ? [`-F device=${device}`] : [], ...threads ? [`-F threads=${threads}`] : [], ...settings.map(([field, v]) => `-F ${field}=${v}`), `-F ${quote(file)}`].join(" ");
}
export function pictureCommand(take, m, view) {
  if (take.cutout) return cutoutCommand(take, view);
  if (take.kind === "upscale") return upscaleCommand(take, m, view);
  // The terminal fills in what is left out: some defaults go by its hardware, and with output_resolution it leaves out the size.
  const usual = (name, v = take.set[name]) => name !== "seed" && v === m.params[name].default && !Object.values(m.params[name].$backend ?? {}).some(own => "default" in own);
  const sized = "output_resolution" in take.set && !usual("output_resolution");
  const chosen = Object.fromEntries(Object.entries(take.set).filter(([name, v]) => !usual(name, v) || sized && ["width", "height"].includes(name))), files = Object.entries(take.refs).flatMap(([role, list]) => list.map((ref, i) => [role, isFilm(m.inputs[role]) ? quote(ref.name) : isSound(m.inputs[role]) ? "sound.wav" : `${role}-${i + 1}.png`]));
  if (view === "Command") return ["multimodal run", take.key, ...said(take.text, [...sentDevice(take).device ? [`--device ${take.device}`] : [], ...take.text_encoder ? [`--text-encoder ${take.text_encoder}`] : [], ...take.offload ? [`--offload ${take.offload}`] : [], ...take.threads ? [`--threads ${take.threads}`] : [], ...Object.entries(chosen).map(([name, v]) => m.params[name].flag ? `${m.params[name].flag} ${quote(String(v))}` : `--set ${name}=${quote(Array.isArray(v) ? jsonText(v) : String(v))}`), ...files.map(([role, file]) => `--in ${role}=${file}`), "-o", `${take.kind}.${take.format}`])].join(" ");
  const inputs = Object.fromEntries(Object.entries(take.refs).map(([role, list]) => [role, m.inputs[role].max_items > 1 ? list.map(() => "...") : "..."]));
  const body = {model: take.key, ...sentDevice(take), ...sentEncoder(take), prompt: take.text, params: take.set, ...files.length && {inputs}}; // only the terminal fills in what is left out
  return curlJson("/v1/generate", body);
}
