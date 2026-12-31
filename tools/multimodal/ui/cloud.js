import {builtIn} from "./cast.js";
import {t} from "./i18n.js";
// KittenML Cloud: a model runs there instead of on this computer. The page sends it nothing until the user opens it or
// saves a key. Every call carries the user's own key, and a request holds only the fields the service accepts.
export const cloud = {url: "", opened: false, key: "", models: new Set(), status: null, problem: null, since: 0, changed() {}, allows: () => false};
const stored = {
  get: () => { try { return localStorage.getItem("cloud-key") ?? ""; } catch { return ""; } },
  set: key => { try { if (key) localStorage.setItem("cloud-key", key); else localStorage.removeItem("cloud-key"); } catch { /* private window */ } },
};
export const cloudReady = () => !!cloud.key && !!cloud.status?.deployed;

// The API's names that each route takes. It refuses anything else.
const TAKES = {
  speech: "input voice language speed seed stream stream_format response_format temperature top_p top_k max_tokens cfg_scale repetition_penalty reference_audio_b64 reference_text",
  transcription: "language prompt temperature stream response_format timestamp_granularities[] vad",
  image: "prompt n size width height steps seed guidance_scale negative_prompt response_format stream output_format output_compression embed_settings image",
  video: "prompt size width height steps seed guidance_scale negative_prompt num_frames fps stream response_format image end_image",
};
const takes = (kind, name) => TAKES[kind].split(" ").includes(name);
const apiName = (m, name) => m.params[name]?.server || name;
export const cloudTakes = (m, name) => takes(m.kind, apiName(m, name));
// Of the settings that are set, the ones Cloud knows.
export const cloudSet = (m, set) => Object.fromEntries(Object.entries(set).filter(([name]) => cloudTakes(m, name)));

// What the server here would get at /v1/generate, as Cloud takes it: [route, body]. `inputs` are base64, by role.
export function cloudRequest(m, {prompt, params, inputs = {}}) {
  const body = {model: m.id, [m.kind === "speech" ? "input" : "prompt"]: prompt};
  for (const [name, v] of Object.entries(cloudSet(m, params))) body[apiName(m, name)] = v;
  const copies = Object.values(m.inputs).some(input => input.server === "reference_audio_b64");
  if (copies && body.voice && !builtIn(m, body.voice)) throw {message: t("The voice {0} is saved on this computer only.", body.voice), hint: t("Choose a built-in voice, or record the voice again.")};
  for (const [role, data] of Object.entries(inputs)) {
    const name = m.inputs[role].server || role;
    if (!takes(m.kind, name)) throw {message: t("Cloud does not take a {0}.", role.replaceAll("_", " ")), hint: t("Remove it, or run on this computer.")};
    body[name] = name === "reference_text" ? new TextDecoder().decode(Uint8Array.from(atob(data), c => c.charCodeAt(0))) : data;
  }
  const path = m.kind === "speech" ? "/v1/audio/speech" : m.kind === "video" ? "/v1/videos" : body.image ? "/v1/images/edits" : "/v1/images/generations";
  return [path, body];
}

const wait = (seconds, signal) => new Promise((done, stop) => {
  signal?.throwIfAborted();
  const abort = () => { clearTimeout(timer); stop(signal.reason); };
  const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); done(); }, seconds * 1000);
  signal?.addEventListener("abort", abort, {once: true});
});

async function send(path, body, signal, take) {
  if (!cloud.key) throw {message: t("There is no KittenML key."), hint: t("Add your key again to use Cloud.")}; // nothing goes without one
  // A prompt, sound or picture goes only for a job started for Cloud, and only while its screen is still there.
  if (body && path !== "/v1/deploy" && !cloud.allows(take)) throw {message: t("It was not sent to Cloud."), hint: t("This screen now runs on your computer.")};
  const form = body instanceof FormData;
  try {
    return await fetch(cloud.url + path, {
      method: body ? "POST" : "GET", signal,
      headers: {Authorization: "Bearer " + cloud.key, ...body && !form && {"Content-Type": "application/json"}},
      body: !body || form ? body : JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw {message: t("Cloud is not answering."), hint: t("Check the connection to the internet, and try again.")};
  }
}

// A GPU is coming up. Ask every 5 seconds until it is there.
let waiting = 0;
async function started(signal) {
  waiting++;
  cloud.since ||= Date.now();
  cloud.status = {...cloud.status, state: "starting"};
  cloud.changed();
  try {
    do {
      await wait(5, signal);
      if (!cloud.key) break; // removed meanwhile: whoever asks next is told so
      const reply = await send("/v1/status", null, signal).catch(error => { if (error.name === "AbortError") throw error; });
      if (reply?.ok) cloud.status = await reply.json();
      else if (reply?.status === 401) break; // the request that follows says so
      cloud.changed();
    } while (cloud.status?.state === "starting");
  } finally { // also when the user stops waiting: once nobody asks, the page stops saying "starting"
    if (!--waiting) {
      if (cloud.status?.state === "starting") cloud.status = {...cloud.status, state: ""};
      cloud.since = 0;
    }
    cloud.changed();
  }
}

const HINTS = {
  insufficient_credit: t("Add credit under Billing at platform.kittenml.com."),
  daily_limit_reached: t("The limit starts again at 00:00 UTC."),
  timeout: t("Try a shorter text, a smaller size or fewer steps."),
};
// One call. It waits out what passes by itself: a GPU that is starting or busy, and the limit on the rate.
export async function cloudFetch(path, {body, signal, take} = {}) {
  for (let tries = 0;;) {
    const response = await send(path, body, signal, take);
    if (response.ok) return response;
    const {error = {message: t("Cloud answered HTTP {0}.", response.status)}} = await response.json().catch(() => ({}));
    if (error.code === "starting") { await wait(1, signal); await started(signal); continue; }
    if (["busy", "rate_limited", "too_many_requests"].includes(error.code) && ++tries <= 3) {
      await wait(Number(response.headers.get("Retry-After")) || 5, signal);
      continue;
    }
    if (response.status === 401) forgetKey();
    if (error.code === "not_deployed") cloud.status = {...cloud.status, deployed: false};
    if (error.code === "model_not_found" && path !== "/v1/models") loadCloud();
    const id = response.headers.get("X-Request-Id");
    const failure = {code: error.code, message: error.message, hint: [HINTS[error.code] ?? error.hint, id && t("Request {0}.", id)].filter(Boolean).join(" ")};
    if (response.status === 401) cloud.problem = failure;
    cloud.changed();
    throw failure;
  }
}

// The user asked for Cloud. With a key from before, this is the first call.
export function openCloud() {
  cloud.opened = true;
  cloud.key = stored.get();
  return loadCloud();
}
export async function loadCloud() {
  if (cloud.key) try {
    const [models, status] = await Promise.all(["/v1/models", "/v1/status"].map(path => cloudFetch(path).then(reply => reply.json())));
    cloud.models = new Set(models.data.map(model => model.id));
    cloud.status = status;
    cloud.problem = null;
    if (status.state === "starting" && !waiting) started().catch(() => {});
  } catch (error) { cloud.problem = error; }
  cloud.changed();
}
export function forgetKey() {
  cloud.key = "";
  cloud.status = cloud.problem = null;
  cloud.models = new Set();
  stored.set("");
}
export async function saveKey(typed) {
  forgetKey();
  const key = typed.trim();
  if (!/^[!-~]+$/.test(key)) { cloud.problem = {message: t("That is not a KittenML API key."), hint: t("Copy it again, with no spaces.")}; return cloud.changed(); }
  cloud.opened = true;
  cloud.key = key;
  stored.set(key);
  cloud.changed();
  await loadCloud();
}
export async function deploy() {
  try {
    cloud.status = {...cloud.status, ...await (await cloudFetch("/v1/deploy", {body: {}})).json()};
    cloud.problem = null;
    cloud.changed();
    if (cloud.status.state === "starting") await started();
  } catch (error) { cloud.problem = error; cloud.changed(); }
}
