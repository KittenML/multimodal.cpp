// Upscaling, on Images and on Video: pictures and videos in, larger ones out. It shares their queue, grid and preview.
import {t} from "./i18n.js";
import {$, S, TONES, api, base64, curlJson, drawBox, esc, fields, icon, keyOf, letters, params, placed, quote, sentDevice} from "./app.js";
import {add, see} from "./pictures.js";

// As the CLI tells them apart: a GIF is a video there.
const FILM = /\.(mp4|mov|mkv|webm|avi|flv|gif|ts|m4v)$/i;
const ACCEPT = "image/*,video/*,.mkv,.ts,.flv,.avi,.m4v,.tif,.tiff";

// The files that wait, each with a small look of it, and the place to add more.
export function drawSources() {
  $("#refs").innerHTML = (S.upscale.refs.image ?? []).map((ref, i) => `<div class="shot">${ref.url ? `<img src="${ref.url}" alt="${esc(ref.name)}">` : `${icon(ref.film ? "video" : "image")}<span>${esc(ref.name)}</span>`}<button type="button" data-unref="image ${i}" aria-label="${esc(t("Remove {0}", ref.name))}" title="${t("Remove")}">${icon("close")}</button></div>`).join("")
    + `<label class="shot">${icon("upscale")}<span>${t("Add pictures or videos")}</span><input type="file" data-ref="image" aria-label="${t("Add pictures or videos")}" accept="${ACCEPT}" multiple></label>`;
}
export async function addSources(files) {
  const at = S.upscale, list = at.refs.image ??= [];
  at.problem = null;
  for (const file of files) {
    const film = FILM.test(file.name) || /^video\//.test(file.type);
    if (!film && !/^image\//.test(file.type) && !/\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name)) {
      at.problem = {message: t("This model cannot use that file."), hint: t("Add a picture or a video.")};
      continue;
    }
    const ref = {name: file.name || t("Picture"), blob: file, film};
    list.push(ref);
    // A browser shows no TIFF, and no film of some kinds: the name stands for it then.
    if (!film) { if (!/\.tiff?$/i.test(ref.name)) ref.url = URL.createObjectURL(file); }
    else see("video", file).then(seen => { if (seen && list.includes(ref)) { ref.url = URL.createObjectURL(seen.thumb); if (S.kind === "upscale") drawBox(); } }, () => {});
  }
  if (S.kind === "upscale") drawBox();
}

// The file type of a picture that comes out: the chosen one, or the input's. The packages cannot write WebP.
export const fileType = (m, name) => S.values[m.id]?.output_format || ({jpg: "jpg", jpeg: "jpg", bmp: "bmp", tif: "tiff", tiff: "tiff"}[name.split(".").pop().toLowerCase()] ?? "png");

// Every file is a result of its own.
export function upscaleAll() {
  const at = S.upscale, m = S.manifests[at.model], files = at.refs.image ?? [];
  if (!files.length) return $("#refs input")?.click();
  at.problem = null;
  const set = params(m);
  for (const {name, blob, film} of files) {
    const own = {...set};
    if (!film) delete own.fps; // the engine refuses a frame rate for a picture
    add({kind: "upscale", screen: S.media, text: name, film, silent: false, tone: letters(m.id) % TONES, key: keyOf(m.id), model: m.id, ...placed(m, own, false),
      values: {...S.values[m.id]}, refs: {image: [{name, blob, film}]}, format: film ? "mp4" : fileType(m, name)});
  }
}

const route = take => `/v1/${take.film ? "videos" : "images"}/upscale`;
const body = (take, m, file) => ({model: take.key, ...sentDevice(take), [take.film ? "video" : "image"]: file, ...fields(m, take.set), ...!take.film && {output_format: take.format}});
export async function upscaleRequest(take, m, signal) {
  const file = await base64(new Uint8Array(await take.refs.image[0].blob.arrayBuffer()));
  return api(route(take), {body: {...body(take, m, file), stream: true}, signal});
}

// The request of a result, for a terminal or a program.
export function upscaleCommand(take, m, view) {
  if (view !== "Command") return curlJson(route(take), body(take, m, "..."));
  const {device, offload, threads} = sentDevice(take), {name} = take.refs.image[0];
  const options = Object.entries(take.set).map(([key, v]) => m.params[key]?.flag ? `${m.params[key].flag} ${quote(String(v))}` : `--set ${key}=${quote(String(v))}`);
  return ["multimodal run", take.key, quote(name), ...options, ...device ? [`--device ${device}`] : [], ...offload ? [`--offload ${offload}`] : [], ...threads ? [`--threads ${threads}`] : [],
    "-o", quote(`${name.replace(/\.[^.]*$/, "")}_out.${take.format}`)].join(" ");
}
