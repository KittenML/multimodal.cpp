// Dictation: suggestions only remove supported English hesitation sounds.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

const source = readFileSync(new URL("../../tools/multimodal/ui/dictate.js", import.meta.url), "utf8");
const tidied = new Function(source.slice(source.indexOf("export function tidied"), source.indexOf("// The model of the Transcribe screen")).replace("export ", "") + " return tidied;")();

for (const [said, typed] of [
  ["Uh, we meet at three.", "We meet at three."],
  ["erm, everything is fine.", "Everything is fine."],
  ["I uh think it's erm fine.", "I think it's fine."],
  ["Uhm, uh, so we start", "So we start"],
  ["We need milk, uh, eggs, and bread.", "We need milk, eggs, and bread."],
  ["They studied at UM, then moved to Boston.", "They studied at UM, then moved to Boston."],
  ["I study at UH. We trained an HMM on it.", "I study at UH. We trained an HMM on it."],
  ["The width is 5 um, not 10 um, overall.", "The width is 5 um, not 10 um, overall."],
  ["It is made of, of course, steel.", "It is made of, of course, steel."],
  ["La-La-Land and win-win-win.", "La-La-Land and win-win-win."],
  ["I know that that is so so good, no no no.", "I know that that is so so good, no no no."],
  ["We said uh-huh.", "We said uh-huh."],
]) assert.equal(tidied(said, "en"), typed, said);

for (const [text, language] of [
  ["Er kehrte um, weil es regnete.", "de"],
  ["Um, dois, três. Quero um, por favor.", "pt"],
  ["呃逆", "zh"],
  ["امم المتحدة", "ar"],
  ["uh could be anything", undefined],
]) assert.equal(tidied(text, language), text);
