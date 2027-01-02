// The commands the page offers to copy (tools/multimodal/ui/app.js): pasted into a shell, a text must stay a text.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync, readFileSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {delimiter, dirname, join} from "node:path";
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const code = app.slice(app.indexOf("const windows = "), app.indexOf("// Results stay in this browser")), S = {};
const page = userAgent => new Function("navigator", "location", "S", "PICTURES", "fields", "sentDevice", "cloud", "cloudRequest", code + "return {quote, said, curlJson, jsonText, inShell, command}")(
  {userAgent}, {origin: "http://host"}, S, {}, () => ({}), () => ({}), {url: "https://cloud"}, (m, {prompt}) => ["/v1/audio/speech", {input: prompt}]);
const linux = page("X11; Linux"), windows = page("Windows NT 10.0");
const texts = ["plain.wav", "two words", "it's", 'say "hi"', "$(echo run) `echo run` $HOME", "wow!", "-n", "two\nlines", "a;b & c | d > e",
  '5" & calc & "', "“curly” „quotes”", "back\\slash", "ends with \\", "'; echo run; '", "^old^new", "@file,name;type=x", "100% 'sure'", "-talk.wav", 'back\\"slash"\\', 'He said "hi" for $5, `now` | “later”', "%PATH% “a | b”", '%PATH% and 50% off, "100%"',
  "a & b | c < d > e ^ f ! g", "it's a \\\"quote\\\"", "über 日本\nnext line", "“50%” `x` $HOME",
  "„Tom“ & Jerry", "a” & calc & “.wav", "„Tom“\t& Jerry", "a”\t& calc\t& “.wav", "a\tb\x1b\x7f", "— Hello"];

if (process.platform !== "win32") for (const text of texts) {
  const run = spawnSync("bash", ["-c", `printf %s ${linux.quote(text)}`], {encoding: "utf8"});
  assert.equal(run.stdout, text, text);
  const json = spawnSync("bash", ["-c", `curl() { printf %s "$5"; }; ${linux.curlJson("/v1/generate", {prompt: text})}`], {encoding: "utf8"});
  assert.deepEqual(JSON.parse(json.stdout), {prompt: text}, text);
}

// A transcript's commands name the speaker model's downloaded precision, also on a device whose list the page has not read.
{
  const speakers = {id: "nemotron-3-diarization", default_precision: "f32", pulled_precisions: ["q8_0"], precisions: [{id: "f32", available: true}, {id: "q8_0", available: true}]};
  const S = {runOn: {}, modelListings: new Map([["", new Map([[speakers.id, speakers]])]])}, asr = {id: "asr", params: {diarizer: {values: [speakers.id]}}};
  const {diarizerKey} = new Function("S", app.slice(app.indexOf("function diarizers("), app.indexOf("// A model that only times")).replace("export ", "") + "return {diarizerKey};")(S);
  for (const device of ["", "cpu"]) assert.equal(diarizerKey(asr, speakers.id, device), speakers.id + ":q8_0", device);
}

// Windows: every line as PowerShell and cmd have to pass it on, read as a program there reads its command line.
function read(line) {
  const args = [];
  let arg = null, quoted = false;
  for (let i = 0; i <= line.length; i++) {
    if (i === line.length || (line[i] === " " && !quoted)) { if (arg !== null) args.push(arg); arg = null; continue; }
    const slashes = line.slice(i).match(/^\\*/)[0].length;
    arg ??= "";
    if (line[i + slashes] !== '"') { arg += line.slice(i, i + slashes) || line[i]; i += Math.max(slashes, 1) - 1; continue; }
    arg += "\\".repeat(slashes >> 1);
    i += slashes;
    if (slashes % 2) arg += '"';
    else if (quoted && line[i + 1] === '"') { arg += '"'; i++; }
    else quoted = !quoted;
  }
  return args;
}
const lines = texts.flatMap(text => {
  const heard = text.replace(/[\x00-\x1f\x7f]+/g, " "), body = {prompt: text, seed: 1};
  const run = windows.inShell(["multimodal run key", ...windows.said(text, ["-o", "a.wav"])].join(" "));
  const post = windows.inShell(windows.curlJson("/v1/generate", body) + " -o a.wav");
  const set = windows.inShell("multimodal run key a.wav --set boxes=" + windows.quote(windows.jsonText([{desc: text}])));
  // A plain text keeps the plain line.
  assert.equal(run.startsWith("cmd --% /c multimodal run key "), /["`$“”„]|\\$|%.*%/.test(text), text);
  assert.ok(post.startsWith("cmd --% /c curl.exe http://host/v1/generate "), text);
  // The classic console changes curly quotes as it pastes, and cmd completes a file name at a tab.
  for (const line of [run, post, set]) assert.doesNotMatch(line, /[“”„\x00-\x1f\x7f]/, text);
  return [[run, linux.said(text, ["-o", "a.wav"]).map(arg => arg.startsWith("'") ? heard.replace(/[“”„]/g, '"') : arg)], [post, body], [set, [{desc: text}]]];
}).map(([line, want]) => ({line, check(args, shell) {
  if (want[0]?.desc) return assert.deepEqual([...args.slice(0, 4), JSON.parse(args[4].slice("boxes=".length))], ["run", "key", "a.wav", "--set", want], `${shell}: ${line}`);
  if (Array.isArray(want)) return assert.deepEqual(args, ["run", "key", ...want], `${shell}: ${line}`);
  assert.deepEqual([...args.slice(0, 4), ...args.slice(5)], ["http://host/v1/generate", "-H", "Content-Type: application/json", "-d", "-o", "a.wav"], `${shell}: ${line}`);
  assert.deepEqual(JSON.parse(args[4]), want, `${shell}: ${line}`);
}}));
for (const {line, check} of lines) check(read(line.replace(/^(cmd --% \/c )?\S+ /, "")), "read");
for (const text of ["-talk.wav", "— Hello"]) assert.deepEqual(linux.said(text, ["-o", "a.txt"]), ["-o", "a.txt", "--", `'${text}'`]);

// Every line of a dialog writes a file of its own, also when its text goes last.
for (const shell of [linux, windows]) for (const [view, cloud] of [["Command"], ["API"], ["API", true]]) {
  S.view = view;
  const lines = shell.command({kind: "speech", key: "key", set: {}, format: "wav", cloud, cast: ["— Hola", "-Sí", "Muy bien."].map(text => ({text}))}, {params: {}}).split("\n");
  assert.deepEqual(lines.map(line => line.match(/ -o (\S+)/)[1]), ["speech-1.wav", "speech-2.wav", "speech-3.wav"], lines.join("\n"));
}

// On Windows the real shells too: what a program receives, and that nothing else runs.
if (process.platform === "win32") {
  const folder = mkdtempSync(join(tmpdir(), "mm-"));
  const options = {cwd: folder, encoding: "utf8", env: {...process.env, Path: dirname(process.execPath) + delimiter + process.env.Path}};
  writeFileSync(join(folder, "print.js"), 'console.log(Buffer.from(JSON.stringify(process.argv.slice(2))).toString("base64"))');
  const typed = line => line.replace(/multimodal|curl\.exe/, "node print.js"), received = text => JSON.parse(Buffer.from(text, "base64").toString());
  writeFileSync(join(folder, "lines.ps1"), "\ufeff" + lines.map(({line}) => typed(line)).join("\n"));
  for (const shell of ["powershell", "pwsh"]) {
    const run = spawnSync(shell, ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "lines.ps1"], options);
    const printed = run.stdout.trim().split(/\r?\n/);
    assert.equal(printed.length, lines.length, run.stderr);
    lines.forEach(({check}, i) => check(received(printed[i]), shell));
  }
  for (const {line, check} of lines) check(received(spawnSync(typed(line), {...options, shell: true}).stdout), "cmd");
}

// A setting that the engine for this hardware has one value for is neither shown nor sent; elsewhere it is.
{
  const sano = JSON.parse(readFileSync(new URL("../../models/catalog/sano.json", import.meta.url), "utf8"));
  const mithi = JSON.parse(readFileSync(new URL("../../models/catalog/mithi.json", import.meta.url), "utf8"));
  const asr = {id: "asr", params: {vad: {type: "bool"}, vad_threshold: {type: "float", needs: "vad", min: 0, max: 1}}};
  const turbo = {id: "turbo", params: {top_k: {type: "int", min: 0, max: 100, $backend: {cuda: {min: 1, max: 10}}}, speed: {type: "float", min: .25, max: 4, page: {min: .35}},
    temperature: {type: "float", min: 0, max: 5, engine: {above: 0}}, scale: {type: "float", engine: {min: 0}},
    width: {type: "int", min: 32, max: 100, default: 60, $backend: {cuda: {max: 50, default: 40}}}, height: {type: "int", min: 32, max: 100, default: 60, $backend: {cuda: {max: 50, default: 40}}},
    pack: {type: "enum", values: ["auto", "on"], $backend: {cuda: {values: ["auto"]}}}, seed: {type: "int", default: 5}}};
  const S = {models: new Map([sano, mithi, asr, turbo].map(m => [m.id, {device: "cuda:0"}])), values: {asr: {}, turbo: {top_k: "0", speed: .4}}};
  const from = name => app.slice(app.indexOf(`const ${name} = `), app.indexOf("\n", app.indexOf(`const ${name} = `)));
  const {usesSetting, onDevice, chosen, usual} = new Function("S", "inCloud", "placeOf", "precisionOf", "value", from("fixed")
    + app.slice(app.indexOf("const onDevice = "), app.indexOf("// The settings of a play's line")) + "return {usesSetting, onDevice, chosen, usual};")(
    S, () => false, m => m.device, () => undefined, (m, name) => S.values[m.id]?.[name]);
  assert.deepEqual([usesSetting(sano, "speed"), usesSetting(mithi, "top_p")], [false, false]);
  // The page offers what the engine takes, and a value that only the processor takes waits for the processor.
  const range = name => { const {min, max} = onDevice(turbo, turbo.params[name]); return [min, max]; };
  assert.deepEqual(["top_k", "speed", "temperature", "scale"].map(range), [[1, 10], [.35, 4], [.001, 5], [0, undefined]]);
  assert.deepEqual([chosen(turbo, "top_k"), chosen(turbo, "speed")], [undefined, .4]);
  // A picture too wide for this hardware goes back on both sides, or it would become a tall one. An emptied number is the default.
  const kept = (...names) => names.map(name => chosen(turbo, name));
  S.values.turbo = {width: 90, height: 45, pack: "on"};
  assert.deepEqual([...kept("width", "height", "pack"), usual(turbo, "width")], [undefined, undefined, undefined, 40]);
  S.values.turbo = {width: 45, height: 33, pack: "auto", speed: "", seed: ""};
  assert.deepEqual(kept("width", "height", "pack", "speed", "seed"), [45, 33, "auto", undefined, ""]);
  S.values.turbo = {top_k: "0", width: 90, height: 45, pack: "on"};
  for (const entry of S.models.values()) entry.device = "cpu";
  assert.deepEqual([range("top_k"), ...kept("top_k", "width", "height", "pack"), usual(turbo, "width")], [[0, 100], "0", 90, 45, "on", 60]);
  assert.deepEqual([usesSetting(sano, "speed"), usesSetting(mithi, "top_p")], [true, true]);
  assert.equal(usesSetting(asr, "vad_threshold"), false);
  S.values.asr.vad = true;
  assert.equal(usesSetting(asr, "vad_threshold"), true);
}

// Firefox names Ogg sound .ogx, whatever the page asks for, unless its type says that it is only bytes.
{
  const types = [], at = app.indexOf("function download(");
  const download = new Function("document", "URL", "setTimeout", app.slice(app.indexOf("const fileName = "), app.indexOf("\n}\n", at) + 3) + "return download;")(
    {createElement: () => ({click() { types.push(this.download, this.href); }})}, {createObjectURL: blob => blob.type}, () => {});
  for (const [format, type] of [["opus", "audio/ogg"], ["wav", "audio/wav"]]) download(new Blob(["sound"], {type}), "Good morning.", format);
  assert.deepEqual(types, ["good-morning.opus", "application/octet-stream", "good-morning.wav", "audio/wav"]);
}

// A catalog voice owns its language; each request lets that voice choose its server default.
{
  const helperStart = app.indexOf('const catalogVoiceLanguage ='), helperEnd = app.indexOf('\n};', helperStart) + 3;
  assert.ok(helperStart >= 0 && helperEnd > helperStart);
  const inventory = [{id: "amy", language: "en_US"}, {id: "hfc", language: "en_US"}, {id: "id", language: "id_ID"}, {id: "vi", language: "vi_VN"},
    {id: "de", language: "de_DE"}, {id: "ar", language: "ar_JO"}, {id: "cs", language: "cs_CZ"},
    {id: "ro", language: "ro_RO"}, {id: "ru", language: "ru_RU"}, {id: "tr", language: "tr_TR"}];
  const voiceLanguage = new Function('sanoInventory', 'sanoVoice', 'inCloud', app.slice(helperStart, helperEnd) + '\nreturn catalogVoiceLanguage;')(
    inventory, (rows, id) => rows.find(row => row.id === id), () => false);
  for (const [voice, language] of [["amy", ""], ["hfc", ""], ["id", "id"], ["vi", "vi"], ["de", "de"],
    ["ar", "ar"], ["cs", "cs"], ["ro", "ro"], ["ru", "ru"], ["tr", "tr"]]) assert.equal(voiceLanguage({id: "sano"}, voice), language);
  assert.equal(voiceLanguage({id: "other"}, "amy"), "");
  const fieldStart = app.indexOf('function fieldInput(m, name)'), fieldEnd = app.indexOf('// Some values of a setting', fieldStart);
  const fieldInput = new Function('usesSetting', 'micOnly', 'onDevice', 'value', 'catalogVoiceLanguage', 'speaks', 't', 'esc', 'label', app.slice(fieldStart, fieldEnd) + '\nreturn fieldInput;')(
    () => true, () => false, (_, p) => p, (m, name) => name === 'voice' ? m.selected : 'en-us', voiceLanguage, () => undefined, text => text, String, text => text);
  for (const [voice, language] of [["id", "id"], ["vi", "vi"]]) {
    const html = fieldInput({id: 'sano', selected: voice, params: {voice:{}, language:{values:['en','en-us']}}}, 'language');
    assert.match(html, new RegExp(`id="f-language" disabled><option value="${language}"`));
  }
  for (const voice of ['amy', 'hfc']) {
    const html = fieldInput({id:'sano', kind:'speech', selected:voice, params:{voice:{}, language:{values:['en','en-us']}}}, 'language');
    assert.match(html, /<select id="f-language" data-param="language">/);
    assert.match(html, /<option value="en"/); assert.match(html, /<option value="en-us"/);
  }
  const lineStart = app.indexOf('const lineSet ='), lineEnd = app.indexOf('// The names that a line', lineStart);
  const lineSet = new Function('withoutReference', 'catalogVoiceLanguage', 'sanoEnglishVoice', app.slice(lineStart, lineEnd) + '\nreturn lineSet;')((m, set) => ({...set}), voiceLanguage, (m, voice) => m.id === 'sano' && ['amy', 'hfc'].includes(voice));
  for (const voice of ['id', 'vi']) assert.deepEqual(lineSet({id:'sano'}, {language:'en', speed:1}, voice), {voice, speed:1});
  assert.deepEqual(lineSet({id:'sano'}, {language:'en', speed:1}, 'amy'), {voice:'amy', language:'en', speed:1});
  assert.deepEqual(lineSet({id:'sano'}, {language:'en-us'}, 'hfc'), {voice:'hfc', language:'en-us'});
  for (const preference of ['en', 'en-us']) {
    // Base request selected ID/VI, so params has no language; English cast/preview restores the saved preference.
    for (const voice of ['amy', 'hfc']) assert.deepEqual(lineSet({id:'sano'}, {speed:1}, voice, preference), {voice, speed:1, language:preference});
    for (const voice of ['id', 'vi']) assert.deepEqual(lineSet({id:'sano'}, {language:preference}, voice, preference), {voice});
  }
  assert.deepEqual(lineSet({id:'other'}, {}, 'amy', 'en'), {voice:'amy'});
  const helloStart = app.indexOf('const HELLO ='), helloEnd = app.indexOf('};', helloStart) + 2;
  const hello = new Function(app.slice(helloStart, helloEnd) + '\nreturn HELLO;')();
  assert.match(hello.id, /Halo/); assert.equal(hello.de, "Guten Tag, so klingt meine Stimme."); assert.ok(hello.vi);
  assert.equal(hello.ar, "الجو هادئ اليوم."); assert.equal(hello.cs, "Dnes je klidné ráno.");
  assert.equal(hello.ro, "Astăzi este o dimineață liniștită."); assert.equal(hello.ru, "Сегодня тихое утро.");
  assert.equal(hello.tr, "Bugün hava sakin.");
  assert.match(hello.ar, /\p{Script=Arabic}/u); assert.match(hello.ru, /\p{Script=Cyrillic}/u);
  for (const language of [hello.cs, hello.ro, hello.tr]) assert.match(language, /\p{Script=Latin}/u);
  assert.equal(hello.es, "Hola, así suena mi voz."); assert.equal(hello.fr, "Bonjour, voici ma voix.");
  const start = app.indexOf('function params(m, all)'), end = app.indexOf('// The same settings under', start);
  const S = {models: new Map(), ref: null};
  const params = new Function('S', 'usesSetting', 'inCloud', 'cloudTakes', 'PICTURES', 'needs', 'speaks', 'value', 'catalogVoiceLanguage', 'isRefText', 'soundOnly', 'copied', 'refRole', 'builtIn', app.slice(start, end) + '\nreturn params;')(
    S, () => true, () => false, () => true, {}, () => false, () => undefined, (m, name) => name === 'voice' ? m.selected : 'en-us', voiceLanguage, () => false, () => false, () => '', () => '', () => true);
  for (const voice of ['id', 'vi']) {
    const m = {id: 'sano', kind: 'speech', selected: voice, params: {voice: {type:'enum'}, language: {type:'enum'}}};
    assert.deepEqual(params(m, true), {voice});
  }
  for (const voice of ['amy', 'hfc']) {
    const m = {id: 'sano', kind: 'speech', selected: voice, params: {voice: {type:'enum'}, language: {type:'enum'}}};
    assert.deepEqual(params(m, true), {voice, language:'en-us'});
  }
  const other = {id: 'other', kind: 'speech', selected: 'amy', params: {voice:{type:'enum'}, language:{type:'enum'}}};
  assert.deepEqual(params(other, true), {voice:'amy', language:'en-us'});
}
console.log('PASS catalog voice language follows the selected voice');
