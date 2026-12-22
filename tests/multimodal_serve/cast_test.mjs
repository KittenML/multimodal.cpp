// Which lines of a text are read by which voice, and the pauses between them (tools/multimodal/ui/cast.js).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/cast.js", import.meta.url), "utf8");
const {cast, joined} = await import("data:text/javascript," + encodeURIComponent(source));
const voices = new Map([["bella", "af_bella"], ["af_bella", "af_bella"], ["uncle fu", "uncle_fu"]]);
const read = text => cast(text, voices).map(({voice, text}) => [voice, text]);

assert.deepEqual(read("Bella: Hello.\nUncle Fu: Hi: you."), [["af_bella", "Hello."], ["uncle_fu", "Hi: you."]]);
// Names in any case, a voice's full name, and the wide colon. Other lines stay with the voice before them.
assert.deepEqual(read("It was late.\n\n BELLA : Hello.\nAre you there?\naf_bella\uff1aNo."), [["", "It was late."], ["af_bella", "Hello.\nAre you there?"], ["af_bella", "No."]]);
// A text with a colon, one named line, or names that are no voices is not a play.
for (const text of ["", "Note: this is one text.", "Bella: a name in a list", "Anna: Hello.\nTom: Hi.", "See http://example.com\nNow: 5:30"]) assert.deepEqual(read(text), []);
// A name with nothing to say is left out.
for (const nothing of ["", " ---", " \u{1F44D}"]) assert.deepEqual(read(`Bella:${nothing}\nUncle Fu: Hi.`), [["uncle_fu", "Hi."]]);
// An accent can be typed as a letter of its own.
assert.deepEqual(cast("Jose\u0301: 1\nJos\u00e9: 2", new Map([["jos\u00e9", "x"]])).map(({voice}) => voice), ["x", "x"]);
const began = performance.now();
read(" ".repeat(1e5) + "x\n" + "Bella: a\n".repeat(2000));
assert.ok(performance.now() - began < 1000, "a long text is slow");

// At 100 samples a second, 40 of silence and 5 of the next line's own go between two lines, however a line arrives.
const sound = (quiet, speech, after) => Int16Array.from([...Array(quiet).fill(1), ...Array(speech).fill(1000), ...Array(after).fill(2)]);
const join = lines => { const out = [], play = joined(100, pcm => out.push(...pcm)); for (const line of lines) { play.line(); line.forEach(play.hear); } play.end(); return out.map(Math.abs).map(s => s === 1000 ? "x" : ".").join(""); };
const dots = n => ".".repeat(n), said = n => "x".repeat(n);
assert.equal(join([[sound(80, 3, 60)], [sound(90, 4, 7)]]), dots(5) + said(3) + dots(45) + said(4) + dots(7)); // long silences are cut
assert.equal(join([[sound(0, 3, 0)], [sound(0, 4, 0)]]), said(3) + dots(40) + said(4)); // and missing ones added
assert.equal(join([[sound(2, 3, 9), sound(9, 0, 0), sound(9, 1, 30), sound(30, 0, 0)], [sound(50, 0, 0), sound(50, 2, 0)]]), dots(2) + said(3) + dots(27) + said(1) + dots(45) + said(2)); // pauses inside a line stay
assert.equal(join([[sound(3, 1, 0)], [sound(20, 0, 0)], [sound(0, 1, 0)]]), dots(3) + said(1) + dots(40) + said(1)); // a line without sound leaves no pause of its own
