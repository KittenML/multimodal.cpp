import assert from "node:assert/strict";
import {readFileSync, readdirSync} from "node:fs";

const source = readFileSync(new URL("../../tools/multimodal/ui/i18n.js", import.meta.url), "utf8");
const moduleURL = "data:text/javascript;base64," + Buffer.from(source + "\nexport {translations};").toString("base64");
let stored = null, change, accepted = false, reloads = 0;
const picker = {addEventListener(type, fn) { assert.equal(type, "change"); change = fn; }};
globalThis.location = {href: "http://localhost:8000/#images", reload() { ++reloads; }, assign(href) { this.href = String(href); }};
globalThis.document = {documentElement: {}, getElementById: () => picker, querySelectorAll: () => []};
globalThis.localStorage = {getItem: () => stored, setItem: (_, value) => { stored = value; }};
globalThis.confirm = () => accepted;
let visit = 0;
async function open(lang) {
  const {setupLanguage, t, translations} = await import(moduleURL + "#" + ++visit);
  setupLanguage();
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
picker.value = "ar";
change();
assert.equal(picker.value, "en");
assert.equal(stored, null);
assert.equal(reloads, 0);
accepted = true;
const app = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const search = new Function("t", "KIND", app.slice(app.indexOf("const searchKey ="), app.indexOf("function emptyModelSearch("))
  + "return (tasks, query) => matchesModel({tasks}, searchWords(query));");
for (const [lang, label] of [["es", "Modelos"], ["zh-Hans", "模型"], ["ar", "النماذج"], ["en", "Models"]]) {
  picker.value = lang;
  change();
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
picker.value = "ar";
change();
assert.equal(location.href, "http://localhost:8000/?lang=ar#images");
await open("ar");
