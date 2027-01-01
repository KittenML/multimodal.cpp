import assert from "node:assert/strict";
import {readFileSync, readdirSync} from "node:fs";

const source = readFileSync(new URL("../../tools/multimodal/ui/i18n.js", import.meta.url), "utf8");
const moduleURL = "data:text/javascript;base64," + Buffer.from(source + "\nexport {translations};").toString("base64");
let stored = null, change, asked = 0, reloads = 0, unsaved = true;
const picker = {addEventListener(type, fn) { assert.equal(type, "change"); change = fn; }};
// The page asks in its own dialog: the window of the Mac app shows no confirm().
const ask = {on: {}, addEventListener(type, fn) { this.on[type] = fn; }, showModal() { assert.equal(this.returnValue, ""); ++asked; },
  close(value) { this.returnValue = value; this.on.close(); }};
function choose(value, answer) { // "reload" and "" are the two buttons, null is Escape
  picker.value = value;
  change();
  if (answer === null) return ask.on.close();
  ask.on.click({target: {closest: () => null}}); // beside the buttons
  ask.on.click({target: {value: answer, closest: () => true}});
}
globalThis.location = {href: "http://localhost:8000/#images", reload() { ++reloads; }, assign(href) { this.href = String(href); }};
globalThis.document = {documentElement: {}, getElementById: id => ({"ui-language": picker, "change-language": ask})[id], querySelectorAll: () => []};
globalThis.localStorage = {getItem: () => stored, setItem: (_, value) => { stored = value; }};
let visit = 0;
async function open(lang) {
  const {setupLanguage, t, translations} = await import(moduleURL + "#" + ++visit);
  setupLanguage(() => unsaved);
  assert.equal(document.documentElement.lang, lang);
  assert.equal(document.documentElement.dir, lang === "ar" ? "rtl" : "ltr");
  assert.equal(picker.value, lang);
  assert.equal(t("Unknown field"), "Unknown field");
  assert.equal(t("{0} / {1}", "$& {1}", "Name"), "$& {1} / Name");
  return {t, translations};
}
const {translations} = await open("en");
const slots = text => (text.match(/\{\d+\}/g) ?? []).sort();
for (const [key, values] of Object.entries(translations)) {
  assert.equal(values.length, 3, key);
  for (const value of values) {
    assert.ok(value.trim().length, key);
    assert.deepEqual(slots(value), slots(key), key);
  }
}
const ui = new URL("../../tools/multimodal/ui/", import.meta.url);
for (const file of readdirSync(ui).filter(name => name.endsWith(".js"))) {
  for (const [, key] of readFileSync(new URL(file, ui), "utf8").matchAll(/\bt\("([^"\\]+)"/g))
    assert.ok(key in translations || ["KittenML Cloud"].includes(key), `${file}: ${key}`);
}
// Every license in the catalog has its line in catalog.cc, which the server sends and the page translates.
const table = readFileSync(new URL("../../tools/multimodal/catalog.cc", import.meta.url), "utf8")
  .split("const LicenseUse* license_use(")[1].split("ranges::find")[0];
const shared = Object.fromEntries([...table.matchAll(/std::string_view (\w+) = "([^"]+)";/g)].map(found => [found[1], found[2]]));
const uses = new Map([...table.matchAll(/\{"([^"]+)", "\w+", (?:"([^"]+)"|(\w+))\}/g)].map(([, name, own, other]) => [name, own ?? shared[other]]));
const catalog = new URL("../../models/catalog/", import.meta.url);
for (const file of readdirSync(catalog).filter(name => name.endsWith(".json"))) {
  const {license} = JSON.parse(readFileSync(new URL(file, catalog), "utf8"));
  if (license) assert.ok(uses.has(license), `${file}: catalog.cc does not say what ${license} allows`);
}
for (const use of uses.values()) assert.ok(use in translations, use);
// The page shows what a tag means beside it.
const tags = JSON.parse(readFileSync(new URL("../../models/catalog/kitten-tts-2-gguf.json", import.meta.url), "utf8")).text_tags;
for (const word of [...tags.slice(0, -1).map(tag => tag.slice(1, -1)), "emphasis"]) assert.ok(word in translations, word);
for (const tag of JSON.parse(readFileSync(new URL("../../models/catalog/chatterbox-turbo.json", import.meta.url), "utf8")).text_tags) assert.ok(tag.slice(1, -1) in translations, tag);
picker.value = "en";
change();
assert.equal(asked, 0);
for (const answer of ["", null]) {
  choose("ar", answer);
  assert.equal(picker.value, "en");
}
assert.equal(asked, 2);
assert.equal(stored, null);
assert.equal(reloads, 0);
// With nothing to lose, the page changes its language at once.
unsaved = false;
picker.value = "es";
change();
assert.deepEqual([asked, stored, reloads], [2, "es", 1]);
unsaved = true;
stored = null;
reloads = 0;
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const search = new Function("t", "KIND", app.slice(app.indexOf("const searchKey ="), app.indexOf("function emptyModelSearch("))
  + "return (tasks, query) => matchesModel({tasks}, searchWords(query));");
for (const [lang, label] of [["es", "Modelos"], ["zh-Hans", "模型"], ["ar", "النماذج"], ["en", "Models"]]) {
  choose(lang, "reload");
  assert.equal(stored, lang);
  const {t} = await open(lang);
  assert.equal(t("Models"), label);
  const matches = search(t, {});
  assert.ok(matches(["transcribe"], t("Speech to text")), lang);
  assert.ok(matches(["t2v", "i2v"], t("Image to video")), lang);
  assert.ok(!matches(["t2v", "i2v"], t("Text to image")), lang);
  assert.ok(matches(["t2i"], t("Text to image")), lang);
  if (lang !== "en") {
    for (const key of ["Text to image", "Show matches across all tasks", "Clear search", "No matching models in {0}."]) {
      assert.notEqual(t(key), key);
    }
  }
  assert.notEqual(t("Recording"), t("Audio recording"));
}
assert.equal(reloads, 4);
stored = "unknown";
await open("en");
globalThis.localStorage = null;
choose("ar", "reload");
assert.equal(location.href, "http://localhost:8000/?lang=ar#images");
await open("ar");
