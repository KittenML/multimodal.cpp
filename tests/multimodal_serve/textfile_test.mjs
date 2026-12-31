// Open text file (tools/multimodal/ui/textfile.js): the encodings and the paragraphs.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

const read = path => readFileSync(new URL("../../" + path, import.meta.url), "utf8");
globalThis.document = {getElementById: () => ({addEventListener() {}})};
const source = read("tools/multimodal/ui/textfile.js").replace(/^import .*$/gm, "");
const {decodeText, paragraphs, isTextFile} = await import("data:text/javascript," + encodeURIComponent(source));

// UTF-8 with or without its mark, and UTF-16 with its mark in either order.
const bytes = (...all) => new Uint8Array(all);
assert.equal(decodeText(new TextEncoder().encode("Olá 你好")), "Olá 你好");
assert.equal(decodeText(bytes(0xef, 0xbb, 0xbf, 0x48, 0x69)), "Hi");
assert.equal(decodeText(bytes(0xff, 0xfe, 0x48, 0, 0x69, 0)), "Hi");
assert.equal(decodeText(bytes(0xfe, 0xff, 0, 0x48, 0, 0x69)), "Hi");
// Latin-1, half a UTF-16 unit and a file that is not text are refused.
for (const bad of [bytes(0x63, 0x61, 0x66, 0xe9), bytes(0xff, 0xfe, 0x48), bytes(0x89, 0x50, 0x4e, 0x47), bytes(0x48, 0, 0x69, 0)])
  assert.equal(decodeText(bad), null, String(bad));

assert.ok(isTextFile({name: "a.TXT", type: ""}) && isTextFile({name: "notes.md", type: ""}) && isTextFile({name: "a", type: "text/plain"}));
assert.ok(!isTextFile({name: "a.wav", type: "audio/wav"}) && !isTextFile({name: "a.srt", type: "application/x-subrip"}));

// Wrapped lines are one paragraph. Without an empty line, each line is one.
assert.deepEqual(paragraphs("One line\r\nof a paragraph.\r\n\r\n\r\nThe next.\r\n", false), ["One line of a paragraph.", "The next."]);
assert.deepEqual(paragraphs("First.\nSecond.\n", false), ["First.", "Second."]);
assert.deepEqual(paragraphs("今天天气很好，\n我们去公园。\n\nOK", false), ["今天天气很好，我们去公园。", "OK"]);
assert.deepEqual(paragraphs("Anna: Hello\nthere.\nBen: Hi.\n\nAnna: Bye.", false), ["Anna: Hello there.", "Ben: Hi.", "Anna: Bye."]);
assert.deepEqual(paragraphs(" \n\n ", false), []);
// A text file keeps its signs.
assert.deepEqual(paragraphs("# 1 and *stars* [pause:2s]", false), ["# 1 and *stars* [pause:2s]"]);

// Markdown's marks are not read aloud; the tags that models take stay.
const markdown = `---
title: x
---
# The **title** #

A [link](http://a.example/x_(1)) and ![a picture](p.png) with \`code\`,
*emphasis*, snake_case_name and 2 * 3 * 4. [pause:1s] <laugh> (((word)))

- one
  goes on
- [x] two
1. three

> quoted
> more

\`\`\`sh
rm nothing
\`\`\`
<!-- a
comment -->

| Name | Age |
|------|----:|
| Anna | 30 |

Under
===
***
[ref]: http://a.example
`;
assert.deepEqual(paragraphs(markdown, true), ["The title", "A link and with code, emphasis, snake_case_name and 2 * 3 * 4. [pause:1s] <laugh> (((word)))",
  "one goes on", "two", "1. three", "quoted more", "Name, Age", "Anna, 30", "Under"]);
assert.deepEqual(paragraphs("Text\n```\nnever closed\n", true), ["Text"]);

// The texts of this file are translated.
const i18n = read("tools/multimodal/ui/i18n.js");
const translations = new Function("return {" + i18n.slice(i18n.indexOf("const translations = {") + 22, i18n.indexOf("\n};")) + "}")();
for (const [, key] of read("tools/multimodal/ui/textfile.js").matchAll(/\bt\("([^"]+)"/g)) assert.ok(key in translations, key);
assert.ok("Open text file" in translations && "Undo open" in translations);
