// Design a voice and Keep this voice (tools/multimodal/ui/design.js): the traits, the licences and the words of a result.
import assert from "node:assert/strict";
import {readFileSync, readdirSync} from "node:fs";

const read = path => readFileSync(new URL("../../" + path, import.meta.url), "utf8");
const catalog = name => JSON.parse(read(`models/catalog/${name}.json`));
globalThis.document = {addEventListener() {}, getElementById: () => ({addEventListener() {}})};
const source = read("tools/multimodal/ui/design.js").replace(/^import .*$/gm, "") + "\nexport {SHOWN};";
const {DESIGNERS, TRAITS, STARTERS, SHOWN, toggleTrait, nonCommercial, keepable, spokenWords} = await import("data:text/javascript," + encodeURIComponent(source));

// One trait of each group, an accent or a dialect, and in the order of the groups whatever was pressed first.
assert.equal(toggleTrait("", "female"), "female");
assert.equal(toggleTrait("female, whisper", "male"), "male, whisper");
assert.equal(toggleTrait("Female, young adult", "female"), "young adult");
assert.equal(toggleTrait("british accent, female", "elderly"), "female, elderly, british accent");
assert.equal(toggleTrait("female, british accent", "四川话"), "female, 四川话");
assert.equal(toggleTrait("female, 四川话", "indian accent"), "female, indian accent");
assert.equal(toggleTrait("female，low pitch", "high pitch"), "female, high pitch");
assert.equal(toggleTrait("husky", "male"), "male, husky"); // what was typed stays
// Every example is one that OmniVoice takes.
const known = TRAITS.flatMap(([, all]) => all);
for (const [, traits] of STARTERS) for (const trait of traits.split(", ")) assert.ok(known.includes(trait), trait);

// The page's list is the catalog's: the models that design a voice and take a description.
const speech = readdirSync(new URL("../../models/catalog/", import.meta.url)).map(file => catalog(file.slice(0, -5)));
assert.deepEqual([...DESIGNERS].sort(), speech.filter(m => ["now", "partial"].includes(m.features?.voice_design) && m.params.instructions).map(m => m.id).sort());
// Which of them are for non-commercial use only.
assert.deepEqual(DESIGNERS.map(name => nonCommercial(catalog(name).license)), [false, false, true, true]);
assert.ok(!nonCommercial("Apache-2.0") && !nonCommercial(undefined));

// The words of a result are what was spoken.
assert.equal(spokenWords({model: "kt2n", text: "[happy] Hello <laugh> there (((friend))) [pause:2s]."}), "Hello there friend.");
assert.equal(spokenWords({model: "breeze", text: "Hello there! (laugh) Bye (for now)."}), "Hello there! Bye (for now).");
assert.equal(spokenWords({model: "omnivoice", text: "Anna: Hi.\n[pause:1s]\nAnna: Bye.", cast: [{voice: "Anna", text: "Hi."}, {voice: "Anna", text: "Bye."}]}), "Hi. Bye.");
assert.equal(spokenWords({model: "voxcpm2", text: "(A calm voice) Hello there (twice)."}), "Hello there (twice).");

// A word written with its sounds, as Kokoro takes it, was spoken as the word.
assert.equal(spokenWords({model: "kokoro", text: "I met [Siobhan](/ʃɪˈvɔːn/) in [Worcester](/ˈwʊstər/) [pause:1s] today."}), "I met Siobhan in Worcester today.");

// A result that one voice reads can be kept.
const take = {kind: "speech", done: true, bars: [1]};
assert.ok(keepable(take) && keepable({...take, cast: [{voice: "a"}, {voice: "a"}]}));
assert.ok(!keepable({...take, cast: [{voice: "a"}, {voice: "b"}]}));
assert.ok(!keepable({...take, done: false}) && !keepable({...take, bars: []}) && !keepable({...take, kind: "transcription"}));

// The names that are put together at run time are translated too.
const i18n = read("tools/multimodal/ui/i18n.js");
const translations = new Function("return {" + i18n.slice(i18n.indexOf("const translations = {") + 22, i18n.indexOf("\n};")) + "}")();
for (const key of [...TRAITS.map(([group]) => group), ...Object.values(SHOWN), ...STARTERS.map(([name]) => name), "Traits of the voice", "Describe the voice"])
  assert.ok(key in translations, key);
