// The Music screen (tools/multimodal/ui/music.js): the request of a song, its progress, its command and its settings.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import "./english_test.mjs";
const ui = name => readFileSync(new URL(`../../tools/multimodal/ui/${name}.js`, import.meta.url), "utf8");
const source = ui("music").replace(/^import .*$/gm, ""), app = ui("app");
const m = JSON.parse(readFileSync(new URL("../../models/catalog/ace-step-1.5.json", import.meta.url), "utf8"));
const part = (from, to) => app.slice(app.indexOf(from), app.indexOf(to));

// Every setting of the catalog is on the page: lyrics in its own box, the others under Settings, noise schedule too.
const fixed = new Function(part("const fixed = ", "const isRefText") + "return fixed")();
assert.deepEqual(Object.entries(m.params).filter(([, p]) => fixed(p)).map(([name]) => name), []);

const S = {kind: "music", page: "music", values: {}, manifests: {[m.id]: m}, takes: [], music: {model: m.id, job: null}};
const element = {"#text": {value: "a calm piano ballad", focus() {}}, "#lyrics": {value: "[verse]\nrain"}};
const calls = [], kept = [];
let events = [], win = false;
const value = (m, name) => S.values[m.id]?.[name] ?? m.params[name].default ?? "";
const params = (m, all) => Object.fromEntries(Object.keys(m.params).map(name => [name, value(m, name)])
  .filter(([name, v]) => v !== "" && (all || v !== m.params[name].default)));
Object.assign(globalThis, {
  S, TONES: 8, value, params, $: query => element[query], letters: () => 1, keyOf: id => id + ":bf16", placed: (m, set) => ({name: m.name, set}),
  addTake() {}, drawDock() {}, drawPlayer() {}, drawTake() {}, isCold() {}, select() {}, play() {}, note() {}, drop: take => S.takes.splice(S.takes.indexOf(take), 1),
  sentDevice: take => take.threads ? {threads: take.threads} : {}, keep: async (take, sound) => kept.push([take, sound]), meterOf: () => ({heights: []}), measure() {}, squeeze: () => [1],
  OfflineAudioContext: class { async decodeAudioData() { return {duration: 12, sampleRate: 48000, getChannelData: () => []}; } },
  api: async (path, {body}) => { calls.push([path, body]); return {}; }, eventsOf: async function* () { yield* events; },
  quote: text => `'${text}'`, said: (text, options) => [`'${text}'`, ...options], jsonText: JSON.stringify, windows: () => win,
  curlJson: (path, body) => `curl ${path} -d ${JSON.stringify(body)}`,
  fields: (m, set) => Object.fromEntries(Object.entries(set).map(([name, v]) => [m.params[name].server, v])),
});
const {compose, denoisingSteps, musicCommand, musicPhase} = await import("data:text/javascript," + encodeURIComponent(source));

// The engine drops the zeros that end a custom schedule and keeps at most 20 steps.
assert.deepEqual([[1, 0.6, 0.2, 0], Array(25).fill(1), [0], undefined].map(timesteps => denoisingSteps({timesteps, steps: 8})), [3, 20, 8, 8]);
assert.equal(musicPhase({step: 75, steps: 150}, 8), "Writing the song, 50%");
assert.equal(musicPhase({step: 2, steps: 8}, 8), "Making the sound, step 3 of 8");
assert.equal(musicPhase({step: 8, steps: 8}, 8), "Finishing");

// A song goes to /v1/generate with its words and every setting, and is kept with what the model wrote.
events = [{type: "music_generation.progress", step: 1, steps: 8},
  {type: "music_generation.completed", b64_json: btoa("RIFF"), effective: {bpm: 72, seed: 42, audio_codes: [1, 2], caption: "a calm piano ballad"}}];
await compose();
let [path, body] = calls.pop();
assert.equal(path, "/v1/generate");
assert.deepEqual([body.model, body.prompt, body.params.lyrics, body.params.stream, body.params.steps], ["ace-step-1.5:bf16", "a calm piano ballad", "[verse]\nrain", true, 8]);
assert.equal(S.music.job, null);
const [take, sound] = kept.pop();
assert.deepEqual([take.done, take.seconds, take.lyrics, take.set.lyrics, take.made.bpm, sound.type], [true, 12, "[verse]\nrain", "[verse]\nrain", 72, "audio/wav"]);
assert.equal(musicCommand(take, m, "Command"), "multimodal run ace-step-1.5:bf16 'a calm piano ballad' --lyrics '[verse]\nrain' -o song.wav");
assert.match(musicCommand({...take, threads: 3}, m, "Command"), / --threads 3 -o song\.wav$/);
assert.match(musicCommand({...take, threads: 3}, m, "API"), /"threads":3/);
assert.ok(musicCommand(take, m, "API").startsWith("curl /v1/audio/music "));
assert.ok(musicCommand(take, m, "API").endsWith(" | jq -er .audio_b64 | base64 -d > song.wav"));
// A command line on Windows cannot hold two lines of lyrics: the request is shown, which keeps them.
win = true;
assert.ok(musicCommand(take, m, "Command").startsWith("curl /v1/audio/music ") && musicCommand(take, m, "Command").includes("[verse]\\nrain"));
assert.ok(musicCommand({...take, set: {...take.set, lyrics: "rain"}}, m, "Command").startsWith("multimodal run "));
win = false;

// An emptied seed is drawn here; "Make it again" keeps it, with the words of that song.
S.values[m.id] = {seed: ""};
await compose();
const drawn = calls.pop()[1].params.seed;
assert.ok(drawn >= 0);
element["#text"].value = element["#lyrics"].value = "";
await compose(kept.pop()[0]);
[, body] = calls.pop();
assert.deepEqual([body.prompt, body.params.lyrics, body.params.seed], ["a calm piano ballad", "[verse]\nrain", drawn]);

// A model that fails leaves no song behind, and says why.
element["#text"].value = "drums";
events = [{error: {message: "out of memory"}}];
const before = S.takes.length;
await compose();
assert.deepEqual([S.takes.length, S.music.problem.message, S.music.job], [before, "out of memory", null]);

// Speech and music share one list: it takes only the kind on the screen, and is drawn again when that changes.
const rows = [], page = {kind: "speech"};
const addTake = new Function("S", "$", "element", "dayNames", "drawEmpty", "tick", part("const otherList = ", "function drawTakes") + "return addTake")(
  page, () => ({prepend: row => rows.push(row)}), take => take.kind, () => {}, () => {}, () => {});
for (const kind of ["speech", "music", "speech"]) { page.kind = kind; addTake({kind: "speech"}); addTake({kind: "music"}); }
assert.deepEqual(rows, ["speech", "music", "speech"]);
assert.match(part("function show(kind)", "function route"), /if \(swapped\) drawTakes\(\);/);
