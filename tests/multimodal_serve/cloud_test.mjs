// What the page sends to KittenML Cloud, and how it waits and fails there (tools/multimodal/ui/cloud.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/cloud.js", import.meta.url), "utf8");
const {cloud, cloudFetch, cloudReady, cloudRequest, openCloud, saveKey} = await import("data:text/javascript," + encodeURIComponent(source));
const model = (id, kind) => ({...JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8")), id, kind});
const b64 = text => Buffer.from(text).toString("base64");

// Only the fields Cloud takes, under the API's names. No precision, no device.
assert.deepEqual(cloudRequest(model("kokoro", "speech"), {prompt: "Hi", params: {voice: "af_heart", speed: 1.2, stream: true, response_format: "pcm"}}),
  ["/v1/audio/speech", {model: "kokoro", input: "Hi", voice: "af_heart", speed: 1.2, stream: true, response_format: "pcm"}]);
const qwen = model("qwen3-tts-base", "speech");
assert.deepEqual(cloudRequest(qwen, {prompt: "Hi", params: {x_vector_only: true, seed: 3}, inputs: {ref_audio: "AAAA", ref_text: b64("héllo")}})[1],
  {model: "qwen3-tts-base", input: "Hi", seed: 3, reference_audio_b64: "AAAA", reference_text: "héllo"});
assert.throws(() => cloudRequest(qwen, {prompt: "Hi", params: {voice: "George"}}), {message: /saved on this computer/});
const flux = model("flux-2-klein-4b", "image");
assert.deepEqual(cloudRequest(flux, {prompt: "a kite", params: {width: 512, height: 512, steps: 4, sigmas: "1,0.5", stream: true}}),
  ["/v1/images/generations", {model: "flux-2-klein-4b", prompt: "a kite", width: 512, height: 512, steps: 4, stream: true}]);
assert.equal(cloudRequest(flux, {prompt: "x", params: {}, inputs: {image: ["AAAA"]}})[0], "/v1/images/edits");
assert.throws(() => cloudRequest(flux, {prompt: "x", params: {}, inputs: {image: ["AAAA"], mask: "AAAA"}}), {message: /mask/});
assert.deepEqual(cloudRequest(model("wan2.2-ti2v-5b", "video"), {prompt: "a kite", params: {frames: 33, fps: 16, flow_shift: 5}}),
  ["/v1/videos", {model: "wan2.2-ti2v-5b", prompt: "a kite", num_frames: 33, fps: 16}]);

// A fake service: each call takes the next answer for its path.
globalThis.setTimeout = run => { queueMicrotask(run); return 0; };
let answers = {}, calls = [];
globalThis.fetch = async (url, {headers, method} = {}) => {
  const path = url.replace("https://cloud.test", "");
  calls.push([method ?? "GET", path, headers?.Authorization]);
  const [status, body, more = {}] = answers[path].length > 1 ? answers[path].shift() : answers[path][0];
  return new Response(JSON.stringify(body), {status, headers: more});
};
const fail = (code, message = code) => ({error: {code, message, hint: "a hint"}});
cloud.url = "https://cloud.test";
// Opened with no key from before, the page sends nothing.
await openCloud();
assert.ok(cloud.opened && !calls.length);
cloud.key = "sk_kitten_live_x";

// Nothing of the user's goes unless the page says that this job may, at the moment of sending.
await assert.rejects(cloudFetch("/v1/audio/speech", {body: {}, take: {cloud: true}}), {message: "It was not sent to Cloud."});
assert.ok(!calls.length);
cloud.allows = () => true;

// A GPU that is starting: the status is asked until it is there, then the request goes once more.
let states = [];
cloud.changed = () => states.push(cloud.status?.state);
answers = {"/v1/audio/speech": [[503, fail("starting"), {"Retry-After": "15"}], [200, {}]],
  "/v1/status": [[200, {state: "starting", deployed: true}], [200, {state: "ready", deployed: true}]]};
assert.ok((await cloudFetch("/v1/audio/speech", {body: {}})).ok);
assert.deepEqual(calls.map(([, path]) => path), ["/v1/audio/speech", "/v1/status", "/v1/status", "/v1/audio/speech"]);
assert.ok(calls.every(([, , key]) => key === "Bearer sk_kitten_live_x"));
assert.ok(states.includes("starting") && cloud.status.state === "ready" && cloud.since === 0 && cloudReady());

// Busy is tried again a few times; a daily limit is not. The request's id comes with the failure.
calls = [];
answers = {"/v1/images/generations": [[503, fail("busy"), {"Retry-After": "10"}]]};
await assert.rejects(cloudFetch("/v1/images/generations", {body: {}}), {code: "busy"});
assert.equal(calls.length, 4);
calls = [];
answers = {"/v1/videos": [[429, fail("daily_limit_reached"), {"X-Request-Id": "abc"}]]};
await assert.rejects(cloudFetch("/v1/videos", {body: {}}), {code: "daily_limit_reached", hint: "The limit starts again at 00:00 UTC. Request abc."});
assert.equal(calls.length, 1);

// Stop ends the waiting.
const stop = new AbortController();
globalThis.setTimeout = () => 0;
answers = {"/v1/videos": [[503, fail("busy")]]};
const waiting = cloudFetch("/v1/videos", {body: {}, signal: stop.signal});
queueMicrotask(() => stop.abort());
await assert.rejects(waiting, {name: "AbortError"});

// Not deployed shows Deploy again; a refused key is asked for again.
answers = {"/v1/videos": [[403, fail("not_deployed")]]};
await assert.rejects(cloudFetch("/v1/videos", {body: {}}), {code: "not_deployed"});
assert.ok(!cloudReady());
answers = {"/v1/videos": [[401, fail("invalid_api_key")]]};
await assert.rejects(cloudFetch("/v1/videos", {body: {}}), {code: "invalid_api_key"});
assert.equal(cloud.key, "");
assert.equal(cloud.problem.code, "invalid_api_key");

// A pasted key with a line break or other oddity is not sent anywhere.
calls = [];
await saveKey("sk_kitten\nlive");
assert.equal(calls.length, 0);
assert.match(cloud.problem.message, /not a KittenML API key/);
