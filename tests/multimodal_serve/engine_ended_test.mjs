// The page says that an engine has ended while it worked, not "network error".
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8").replaceAll("\r\n", "\n"); // Git on Windows
const code = source.slice(source.indexOf("async function api("), source.indexOf("// The model of a screen runs in KittenML Cloud."));
const {api, eventsOf, partOf} = new Function("t", code + "return {api, eventsOf, partOf};")((text, ...values) => text.replace("{0}", values[0]));
const stopped = "The engine stopped while it worked. The next request starts it again.";
const full = "The engine ran out of memory. The next request starts it again.";
const broken = first => new Response(new ReadableStream({
  start(to) { to.enqueue(new TextEncoder().encode(first)); },
  pull(to) { to.error(new TypeError("network error")); }, // the words of Chrome
}));
const failed = (error, status = 503) => Response.json({error}, {status});
const all = async response => { for await (const _ of eventsOf(response)); };
let answer, alive = true, requests = [];
globalThis.fetch = async path => {
  if (path === "/v1/generate") return answer();
  if (!alive) throw new TypeError("Failed to fetch");
  return Response.json({data: requests});
};
const said = async (reply, read) => {
  answer = reply;
  try { await read(await api("/v1/generate", {body: {model: "voice:f32"}})); } catch (error) { return [error.message, error.hint]; }
};
const events = 'data: {"step":1}\n\n', sound = response => partOf(response, response.blob());

// Before the answer, in the middle of its events, and in the middle of a file.
assert.deepEqual(await said(() => failed({code: "runner_unavailable", message: "The model runner did not return a valid HTTP response.", hint: "Check the runner log and retry."})), [stopped, ""]);
assert.deepEqual(await said(() => broken(events), all), [stopped, ""]);
assert.deepEqual(await said(() => broken("RIFF"), sound), [stopped, ""]);
requests = [{model: "other:f32", status: 200, error: "out of memory", hint: "Not this one."}, {model: "voice:f32", status: 200},
  {model: "voice:f32", status: 200, error: "the model runner stopped: out of memory", hint: "Unload idle models.", code: "runner_out_of_memory"}];
assert.deepEqual(await said(() => broken(events), all), [full, "Unload idle models."]);
assert.deepEqual(await said(() => broken("RIFF"), sound), [full, "Unload idle models."]);
requests[2] = {model: "voice:f32", status: 200, error: "the model runner stopped during the answer", code: "runner_unavailable"};
assert.deepEqual(await said(() => broken("RIFF"), sound), [stopped, ""]);
// Out of memory keeps the hint, which can name a smaller precision.
assert.deepEqual(await said(() => failed({code: "runner_out_of_memory", message: "decode failed: out of memory", hint: "Choose q4_k."}, 500)), [full, "Choose q4_k."]);
assert.deepEqual(await said(() => new Response(events + 'data: {"type":"error","error":{"code":"runner_out_of_memory","message":"decode failed: out of memory","hint":"Choose q4_k."}}\n\n'),
  async response => { for await (const event of eventsOf(response)) if (event.error) throw event.error; }), [full, "Choose q4_k."]);
// Any other error stays as it is, also one about memory: that engine goes on.
for (const [message, hint] of [["not enough free runner memory for voice:f32: flux:q8_0 still working", "retry later, or raise --max-memory"],
  ["not enough device memory for this: use a smaller size or a smaller picture to edit", ""],
  ["not enough memory to decode the video: choose a smaller size or fewer frames", ""], ["decode failed: out of memory", "Choose q4_k."]])
  assert.deepEqual(await said(() => failed({code: "runner_error", message, hint}, 503)), [message, hint]);
assert.deepEqual(await said(() => failed({code: "bad", message: "No such voice.", hint: "See the list."}, 400)), ["No such voice.", "See the list."]);
answer = () => new Response("");
const cancelled = new DOMException("The user aborted a request.", "AbortError");
await assert.rejects(partOf(await api("/v1/generate"), Promise.reject(cancelled)), cancelled);
await assert.rejects(all(broken(events)), {message: "network error"}); // an answer of KittenML Cloud
alive = false;
assert.equal((await said(() => broken(events), all))[0], "The server is not answering.");
console.log("PASS an engine that ends while it works is named");
