// The first run: which speech model the setup screen offers, and how fast a download is said to be.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const start = source.indexOf(from), end = source.indexOf(to, start); assert.ok(start >= 0 && end > start, from); return source.slice(start, end); };

const model = (id, device, extra = {}) => [id, {id, device, default_precision: "q8", precisions: [{id: "q8", available: true, ...extra}]}];
const offered = ({big = "cuda", small = "cpu", extra = {}, tooBig = false, without = []} = {}) => {
  const models = new Map([model("kitten-tts-2-gguf", big, extra), model("kitten-tts-mini-0.8", small)].filter(([id]) => !without.includes(id)));
  return runInNewContext(cut("function setupModel()", "const LICENSES") + "setupModel()?.id", {
    S: {models}, precisionAt: (id, tag) => models.get(id).precisions.find(p => p.id === tag),
    placeOf: (m, p) => p.device ?? m.device, short: m => tooBig && m.id === "kitten-tts-2-gguf" ? "too large" : "",
  });
};
assert.equal(offered(), "kitten-tts-2-gguf");
assert.equal(offered({big: "metal"}), "kitten-tts-2-gguf");
assert.equal(offered({big: "cpu"}), "kitten-tts-mini-0.8"); // no graphics card
assert.equal(offered({extra: {device: "cpu"}}), "kitten-tts-mini-0.8"); // its precision runs on the processor
assert.equal(offered({extra: {available: false}}), "kitten-tts-mini-0.8");
assert.equal(offered({tooBig: true}), "kitten-tts-mini-0.8");
assert.equal(offered({without: ["kitten-tts-2-gguf"]}), "kitten-tts-mini-0.8");
assert.equal(offered({big: "cpu", without: ["kitten-tts-mini-0.8"]}), undefined); // a server without either: no offer
console.log("PASS one fixed rule for the offered speech model");

const speed = runInNewContext(cut("const seen = {};", "const active = pull =>") + "speed", {});
const at = (ms, done, more) => speed({model: "a:b", state: "downloading", done, ...more}, ms);
assert.equal(at(0, 0), undefined);
assert.equal(at(500, 5e6), undefined); // not a second yet
assert.equal(at(1000, 1e7), 1e7);
for (const ms of [2000, 3000, 4000, 5000]) at(ms, ms * 1e4);
assert.equal(at(6000, 8e7), (8e7 - 3e7) / 3000 * 1000); // the last three seconds
assert.equal(at(6100, 8e7, {retrying: true}), undefined);
assert.equal(at(9000, 8e7), undefined); // it starts again
console.log("PASS the speed of a download");

// Processor threads under Settings: a count that the server has goes with what this browser starts.
const counted = (stored, computer, precision = {}) => runInNewContext(cut("const threadCount = ", "\nfunction deviceName") + "[threadCount(), JSON.stringify(threadField('m'))]", {
  S: {computer}, store: {get: () => stored}, precisionOf: () => precision,
});
assert.equal(counted("8", {max_threads: 16}, {threads: false})[1], "{}"); // an engine without a count: nothing is named
assert.deepEqual([...counted("8", {max_threads: 16})], [8, '{"threads":8}']);
assert.equal(counted("", {max_threads: 16})[0], 0); // Automatic
assert.equal(counted(null, {max_threads: 16})[0], 0);
assert.equal(counted("20", {max_threads: 16})[0], 0); // more than this server has
assert.equal(counted("8", {max_threads: 16, threads: 8})[0], 0); // the server's own --threads
assert.equal(counted("8", {})[0], 0); // a server that others reach names no count
assert.equal(counted("8", undefined)[0], 0);
const sent = runInNewContext(cut("const sentDevice = ", "\n") + "JSON.stringify(sentDevice({model: 'a', threads: 4}))", {S: {models: new Map()}});
assert.equal(sent, '{"threads":4}');
const row = (max_threads, chosen) => runInNewContext(cut("function threadsRow()", "async function openSettings") + "threadsRow()", {
  S: {computer: {max_threads}}, threadCount: () => chosen, automatic: ["Kokoro: 8"], esc: text => text, t: (text, value) => text.replace("{0}", value),
});
assert.equal(row(undefined, 0), "");
assert.match(row(4, 2), /<select id="setup-threads"[^>]*><option value="">Automatic<\/option><option>1<\/option><option selected>2<\/option><option>3<\/option><option>4<\/option><\/select>/);
assert.match(row(4, 0), /Automatic takes, by model: Kokoro: 8\./);
console.log("PASS the processor threads that this browser asks for");
