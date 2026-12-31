// Upscaling (tools/multimodal/ui/upscale.js): a result for every file, its request and its command.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import "./english_test.mjs";
const source = readFileSync(new URL("../../tools/multimodal/ui/upscale.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const m = JSON.parse(readFileSync(new URL("../../models/catalog/real-esrgan-x4plus.json", import.meta.url), "utf8"));
const S = {kind: "upscale", media: "video", values: {[m.id]: {tile: 256, fps: 30}}, manifests: {[m.id]: m}, upscale: {model: m.id, refs: {}}};
const takes = [], calls = [];
Object.assign(globalThis, {
  S, TONES: 8, letters: () => 1, keyOf: id => id + ":f16", drawBox() {}, add: take => takes.push(take), see: async () => null,
  params: () => Object.fromEntries(Object.entries(S.values[m.id]).filter(([name]) => name in m.params)),
  placed: (m, set) => ({name: m.name, set}), sentDevice: () => ({}), quote: text => `'${text}'`,
  curlJson: (path, body) => `curl ${path} -d ${JSON.stringify(body)}`,
  fields: (m, set) => Object.fromEntries(Object.entries(set).map(([name, v]) => [m.params[name].server, v])),
  api: async (path, {body}) => { calls.push([path, body]); return {}; }, base64: () => "BYTES",
});
const {addSources, fileType, upscaleAll, upscaleCommand, upscaleRequest} = await import("data:text/javascript," + encodeURIComponent(source));

// Pictures and videos are told apart as the CLI does it; anything else is refused.
await addSources([new File(["x"], "photo.jpg", {type: "image/jpeg"}), new File(["x"], "clip.mov"), new File(["x"], "loop.gif", {type: "image/gif"}), new File(["x"], "notes.txt", {type: "text/plain"})]);
assert.deepEqual(S.upscale.refs.image.map(ref => [ref.name, ref.film]), [["photo.jpg", false], ["clip.mov", true], ["loop.gif", true]]);
assert.equal(S.upscale.problem.message, "This model cannot use that file.");
assert.deepEqual(["a.JPG", "a.webp", "a.tif", "a.bmp", "a"].map(name => fileType(m, name)), ["jpg", "png", "tiff", "bmp", "png"]);

// Every file is a result. A frame rate goes with a video only, and a video comes out as MP4.
upscaleAll();
assert.deepEqual(takes.map(take => [take.text, take.format, take.set]), [["photo.jpg", "jpg", {tile: 256}], ["clip.mov", "mp4", {tile: 256, fps: 30}], ["loop.gif", "mp4", {tile: 256, fps: 30}]]);

// Each stays listed on the screen it was made from, a picture among the videos too.
assert.deepEqual(takes.map(take => take.screen), ["video", "video", "video"]);

await upscaleRequest(takes[0], m);
await upscaleRequest(takes[1], m);
assert.deepEqual(calls, [["/v1/images/upscale", {model: "real-esrgan-x4plus:f16", image: "BYTES", tile: 256, output_format: "jpg", stream: true}],
  ["/v1/videos/upscale", {model: "real-esrgan-x4plus:f16", video: "BYTES", tile: 256, fps: 30, stream: true}]]);
assert.equal(upscaleCommand(takes[0], m, "Command"), "multimodal run real-esrgan-x4plus:f16 'photo.jpg' --set tile='256' -o 'photo_out.jpg'");
assert.ok(upscaleCommand(takes[1], m, "API").startsWith("curl /v1/videos/upscale "));
// A result made with chosen CPU threads says so in its command.
globalThis.sentDevice = take => take.threads ? {threads: take.threads} : {};
assert.ok(upscaleCommand({...takes[0], threads: 6}, m, "Command").includes(" --threads 6 -o "));
