// The sizes of the Images and Video screens (tools/multimodal/ui/pictures.js). What the file imports stands in as globals.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const source = readFileSync(new URL("../../tools/multimodal/ui/pictures.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const manifest = id => JSON.parse(readFileSync(new URL(`../../models/catalog/${id}.json`, import.meta.url), "utf8"));
const distilled = manifest("ltx-2.5-distilled");
const S = {values: {}};
Object.assign(globalThis, {S, drawBox() {}, value: (m, name) => S.values[m.id]?.[name] ?? m.params[name].default});
const {pickSize} = await import("data:text/javascript," + encodeURIComponent(source));

// Every size the page offers is one the model takes: this one wants multiples of 64.
for (const area of [768 * 448, 1536 * 896]) for (const shape of [1, 4 / 3, 3 / 4, 16 / 9, 9 / 16]) {
  S.values = {[distilled.id]: {width: area / 448, height: 448}};
  pickSize(distilled, {shape});
  const {width, height} = S.values[distilled.id];
  assert.ok(width % 64 === 0 && height % 64 === 0, `${width} x ${height} for ${shape}`);
}
