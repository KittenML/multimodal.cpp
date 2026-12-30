// The commands the page offers to copy (tools/multimodal/ui/app.js): pasted into a shell, a text must stay a text.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync, readFileSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const code = app.slice(app.indexOf("const quote = "), app.indexOf("function command("));
const page = userAgent => new Function("navigator", "location", code + "return {quote, said, curlJson}")({userAgent}, {origin: "http://host"});
const linux = page("X11; Linux"), windows = page("Windows NT 10.0");
const texts = ["plain.wav", "two words", "it's", 'say "hi"', "$(echo run) `echo run` $HOME", "wow!", "-n", "two\nlines", "a;b & c | d > e",
  '5" & calc & "', "“curly” „quotes”", "back\\slash", "ends with \\", "'; echo run; '", "^old^new", "@file,name;type=x", "100% 'sure'", "-talk.wav"];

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
  const {diarizerKey} = new Function("S", app.slice(app.indexOf("function diarizers("), app.indexOf("export function speakerProblem(")).replace("export ", "") + "return {diarizerKey};")(S);
  for (const device of ["", "cpu"]) assert.equal(diarizerKey(asr, speakers.id, device), speakers.id + ":q8_0", device);
}

// Windows: inside the quotes every quote is doubled, so cmd stays inside them, and no "$" or "`" is left for PowerShell.
const unquote = arg => arg.slice(1, -1).replace(/`([`$])|(["“”„])\2/g, (_, escaped, quote) => escaped ?? quote);
for (const text of texts.filter(t => windows.quote(t) !== t)) {
  const arg = windows.quote(text), left = arg.slice(1, -1).replace(/`[`$]|(["“”„])\1/g, "");
  assert.doesNotMatch(left, /["“”„$`\r\n]/, text);
  assert.equal(unquote(arg), text.replace(/\n/g, " "), text);
  const curl = windows.curlJson("/v1/generate", {prompt: text}), json = curl.slice(curl.indexOf(" -d ") + 4);
  assert.ok(curl.startsWith("curl.exe ") && !unquote(json).includes('\\"'), text);
  assert.deepEqual(JSON.parse(unquote(json)), {prompt: text}, text);
}
assert.deepEqual(linux.said("-talk.wav", ["-o", "a.txt"]), ["-o", "a.txt", "--", "'-talk.wav'"]);

// On Windows the real shells too: what a program receives, and that nothing else runs.
if (process.platform === "win32") {
  const print = join(mkdtempSync(join(tmpdir(), "mm-")), "print.js");
  writeFileSync(print, 'process.stdout.write(Buffer.from(process.argv[2]).toString("base64"))');
  const received = run => Buffer.from(run.stdout, "base64").toString();
  // cmd reads a "\" at the very end as part of the quote; nothing runs, but the program does not get the text as it was.
  for (const text of texts.filter(t => !t.endsWith("\\"))) {
    const arg = windows.quote(text), line = text.replace(/\n/g, " ");
    const cmd = spawnSync(`"${process.execPath}" "${print}" ${arg}`, {shell: true, encoding: "utf8"});
    assert.equal(received(cmd), line.replace(/[`$]/g, "`$&").replace(/[“”„]/g, "$&$&"), `cmd: ${text}`);
    const script = Buffer.from(`& '${process.execPath}' '${print}' ${arg}`, "utf16le").toString("base64");
    assert.equal(received(spawnSync("pwsh", ["-NoProfile", "-EncodedCommand", script], {encoding: "utf8"})), line, `PowerShell: ${text}`);
  }
}
