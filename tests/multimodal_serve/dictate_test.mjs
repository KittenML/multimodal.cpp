// Dictation (tools/multimodal/ui/dictate.js): what "Remove ums and repeats" takes out, and what it leaves.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

const source = readFileSync(new URL("../../tools/multimodal/ui/dictate.js", import.meta.url), "utf8");
const tidied = new Function(source.slice(source.indexOf("export function tidied"), source.indexOf("// The model of the Transcribe screen")).replace("export ", "") + " return tidied;")();

for (const [said, typed] of [
  ["Um, so we meet at three.", "So we meet at three."],
  ["So, uh, we meet, um, at three.", "So we meet at three."],
  ["Um, so the the meeting is, uh, moved.", "So the meeting is moved."],
  ["I uh think it's, erm, fine.", "I think it's fine."],
  ["We leave on Monday, uh.", "We leave on Monday."],
  ["Yes. Um. Go on.", "Yes. Go on."],
  ["uh so we start", "So we start"],
  ["I I I think the the plan works.", "I think the plan works."],
  ["Th- the meeting, and and I-I-I agree.", "The meeting, and I agree."],
  ["Hmm.", ""],
  ["呃，我们三点见。", "我们三点见。"],
  ["我们，呃，三点见。", "我们，三点见。"],
  ["امم، نلتقي غدا.", "نلتقي غدا."],
  // Left as they are: words that only look like a hesitation or a stutter.
  ["Er kam um acht Uhr und kehrte um.", "Er kam um acht Uhr und kehrte um."],
  ["Tenho um carro.", "Tenho um carro."],
  ["The summer umbrella is 5 mm thick, uh-huh.", "The summer umbrella is 5 mm thick, uh-huh."],
  ["I know that that is so so good, no no no.", "I know that that is so so good, no no no."],
  ["Please re-read the pre- and post-war notes.", "Please re-read the pre- and post-war notes."],
  ["我们看看妈妈。", "我们看看妈妈。"],
]) assert.equal(tidied(said), typed, said);
