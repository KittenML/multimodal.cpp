// A .txt or .md file, opened or dropped on Speech: its words go into the script, one paragraph per line, to be edited
// there and made into editable lines.
import {t} from "./i18n.js";
import {S, drawDock, insert, note} from "./app.js";

export const LIMIT = 100000; // characters: about two hours of speech
const UNDOABLE = 5000; // the browser's own editing, which Undo can take back, needs seconds for more than this
export const isTextFile = file => /\.(txt|text|md|markdown)$/i.test(file.name) || /^text\/(plain|markdown)$/.test(file.type);

// UTF-8, or UTF-16 with its byte order mark. Another encoding would be read aloud as nonsense, so it is refused, and so
// is a file that is not text.
export function decodeText(bytes) {
  const [a, b] = bytes;
  const encoding = a === 0xff && b === 0xfe ? "utf-16le" : a === 0xfe && b === 0xff ? "utf-16be" : "utf-8";
  try {
    const text = new TextDecoder(encoding, {fatal: true}).decode(bytes);
    return /[\x00-\x08\x0e-\x1f]/.test(text) ? null : text;
  } catch { return null; }
}

// What a Markdown file does not mean to be read aloud.
const clean = text => text.replace(/^---\n[\s\S]*?\n---(?=\n|$)/, "") // front matter
  .replace(/^ {0,3}(```|~~~)[\s\S]*?(^ {0,3}\1.*$|(?![\s\S]))/gm, "\n") // code blocks
  .replace(/<!--[\s\S]*?-->/g, "")
  .replace(/!\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)/g, "") // pictures
  .replace(/\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)/g, "$1") // a link keeps its words
  .replace(/^ {0,3}\[[^\]\n]+\]: +\S+.*$/gm, "") // where a reference link goes
  .replace(/^[ \t]*(?:=+|(?:[-*_][ \t]*){3,}|[|:\- \t]*-[|:\- \t]*\|[|:\- \t]*)$/gm, ""); // rules and the lines of a table
const unmark = line => line.replace(/^\s*(?:>\s?)+/, "").replace(/^ {0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$/, "$1")
  .replace(/^\s*[-*+]\s+(?:\[[ xX]\]\s+)?/, "").replace(/^\s*\|(.*?)\|?\s*$/, (_, cells) => cells.split("|").map(x => x.trim()).filter(Boolean).join(", "))
  .replace(/(\*\*|__|~~)(?=\S)(.*?\S)\1/g, "$2").replace(/(?<![\p{L}\p{N}*_])([*_])(?=[^\s*_])(.*?[^\s*_])\1(?![\p{L}\p{N}*_])/gu, "$2")
  .replace(/`([^`]*)`/g, "$1");

// The lines of a wrapped paragraph are joined: Chinese and Japanese take no space there.
const wide = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\u3000-\u303f\uff00-\uffef]/u;
const join = (a, b) => a + (wide.test(a.at(-1)) && wide.test(b[0]) ? "" : " ") + b;
// "Anna: Hi." starts a line of its own, as in the script.
const speaker = /^\s*\p{L}[\p{L}\p{M}\p{N}.'’_-]*(?: [\p{L}\p{M}\p{N}.'’_-]+){0,2} ?[:：](?!\/\/)/u;

// One line per paragraph. A text file with no empty line has one paragraph on each line.
export function paragraphs(text, markdown) {
  let all = text.replace(/\r\n?|\u2028|\u2029/g, "\n");
  if (markdown) all = clean(all);
  const wrapped = markdown || /\n[^\S\n]*\n/.test(all.trim()), lines = [];
  let open = false; // whether the last line may go on
  for (const raw of all.split("\n")) {
    const alone = markdown && /^ {0,3}(#{1,6}\s|\|)/.test(raw); // a heading or a row of a table
    const starts = !wrapped || alone || markdown && /^\s*([-*+]|\d{1,3}[.)])\s/.test(raw) || speaker.test(raw);
    const line = (markdown ? unmark(raw) : raw).replace(/\s+/g, " ").trim();
    if (!line) { open = false; continue; }
    if (open && !starts) lines[lines.length - 1] = join(lines.at(-1), line);
    else lines.push(line);
    open = !alone;
  }
  return lines;
}

// The typed text that a file replaced can be had back until the file's words are edited, or the screen changes. Making
// editable lines empties the box, which is no edit.
let replaced = null;
export function drawUndoOpen(script) {
  if (replaced && (S.kind !== "speech" || script && script !== replaced.script)) replaced = null;
  document.getElementById("script-undo-open").hidden = !replaced;
}

export async function openText(file) {
  const refuse = message => { S.speech.problem = {message, hint: ""}; drawDock(); };
  const large = () => refuse(t("This file is too large. Open one of up to {0} characters.", LIMIT.toLocaleString("en")));
  if (file.size > 1 << 20) return large(); // not read into memory
  const text = decodeText(new Uint8Array(await file.arrayBuffer()));
  if (S.kind !== "speech") return; // the screen changed meanwhile
  if (text === null) return refuse(t("This file is not UTF-8 or UTF-16 text. Save it as UTF-8 and open it again."));
  const lines = paragraphs(text, /\.(md|markdown)$/i.test(file.name) || file.type === "text/markdown");
  if (!lines.length) return refuse(t("This file has no text."));
  const script = lines.join("\n"), box = document.getElementById("text");
  if (script.length > LIMIT) return large();
  S.speech.problem = null;
  const draft = replaced?.draft ?? (box.value.trim() ? box.value : null); // the typed one, not an earlier file's
  const long = Math.max(script.length, box.value.length) > UNDOABLE;
  if (!long) insert(script, 0, box.value.length, 0); // Undo brings the old script back
  else if (box.value.trim()) return refuse(t("Clear the script first. A script this long cannot be brought back by Undo."));
  else {
    box.value = script;
    box.setSelectionRange(0, 0);
    box.focus();
    box.dispatchEvent(new Event("input", {bubbles: true}));
  }
  box.scrollTop = 0;
  replaced = draft === null ? null : {draft, script};
  drawUndoOpen(box.value);
  drawDock();
  note(lines.length === 1 ? t("1 paragraph is in the script.") : t("{0} paragraphs are in the script.", lines.length));
}

document.getElementById("script-undo-open").addEventListener("click", () => {
  const box = document.getElementById("text");
  box.value = replaced.draft;
  replaced = null;
  box.focus();
  box.dispatchEvent(new Event("input", {bubbles: true}));
});

const picker = document.getElementById("script-file");
document.getElementById("script-open").addEventListener("click", () => picker.click());
picker.addEventListener("change", () => {
  const [file] = picker.files;
  picker.value = ""; // the same file can be opened again
  if (file) openText(file);
});
