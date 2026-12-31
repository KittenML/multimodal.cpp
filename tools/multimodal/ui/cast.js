import {t} from "./i18n.js";
// A text for several voices, written like a play: a line that starts with the name of a voice is read by that voice, up to
// the next such line. It takes two of them, so that a text with a colon in it stays one. `voices` has `plain` names.
// The server makes the pauses inside a part; those at its ends are the seconds of `pause` before the next one.
export const plain = name => name.normalize().trim().toLowerCase();
const mark = /(\[pause: ?\d+(?:\.\d+)? ?(?:ms|s)? ?\])/i;
const seconds = marks => [...marks.matchAll(/\[pause: ?([\d.]+) ?(m?)/gi)].reduce((all, [, n, milli]) => all + n / (milli ? 1000 : 1), 0);
// The pauses before the words, the words, and the pauses after them. A model cannot say "---".
function around(text) {
  const bits = text.split(mark), words = (bit, at) => at % 2 === 0 && /[\p{L}\p{N}]/u.test(bit), first = bits.findIndex(words), last = bits.findLastIndex(words) + 1;
  return first < 0 ? [text, "", ""] : [bits.slice(0, first).join(""), bits.slice(first, last).join("").trim(), bits.slice(last).join("")];
}

function voicePrefix(text, voices) {
  const colon = text.slice(0, 61).search(/[:：]/);
  return {colon, voice: voices.get(plain(text.slice(0, Math.max(colon, 0))))};
}

// Whether a voice comes with the model: some precisions list more of them than the setting does.
export const builtIn = (m, voice) => [m.params.voice?.values, ...Object.values(m.precisions ?? {}).map(p => p.voices)].some(all => all?.includes(voice));

// Where an emotion goes: in front of the words it is for. That is the start of the cursor's line, after the name of a voice,
// or the last pause or [voice:NAME] before the cursor, because an emotion counts up to the next one. It replaces those there.
export function placeEmotion(text, cursor, emotion, emotions, voices) {
  const start = text.slice(0, cursor).lastIndexOf("\n") + 1, line = text.slice(start).split("\n", 1)[0];
  const [before, words] = around(line), {colon, voice} = voicePrefix(words, voices);
  let from = voice ? line.indexOf(words, before.length) + colon + 1 : 0;
  for (const {0: mark, index} of line.matchAll(/\[(?:pause: ?[\d.]|voice:)[^[\]\n]*\]/gi)) {
    const end = index + mark.length;
    if (index >= from && (start + end <= cursor || !line.slice(from, index).trim())) from = end;
  }
  const any = emotions.map(tag => tag.replace(/[[\]]/g, "\\$&")).join("|");
  const [there] = line.slice(from).match(new RegExp(`^(?:\\s*(?:${any}))*\\s*`, "i"));
  return {from: start + from, to: start + from + there.length, words: `${from ? " " : ""}${emotion} `};
}

// The names at the start of a line that no voice has. Only in a dialogue: every line starts with a name, one of them is a
// voice, or such a name comes back.
export function strangers(text, voices) {
  const names = [];
  let known = false, other = 0;
  for (const line of text.split("\n")) {
    const [, words] = around(line), [head, name] = words.match(/^(\p{L}[\p{L}\p{M}\p{N}.'’_-]*(?: [\p{L}\p{M}\p{N}.'’_-]+){0,2}) ?[:：](?!\/\/)/u) ?? [];
    if (voicePrefix(words, voices).voice) known = true;
    else if (head) names.push(name);
    else if (words.trim()) other++;
  }
  return known || names.length > 1 && !other || new Set(names).size < names.length ? [...new Set(names)] : [];
}

export function cast(text, voices) {
  const parts = [];
  let named = 0;
  for (const line of text.split("\n")) {
    const [before, words, after] = around(line), {colon, voice} = voicePrefix(words, voices);
    if (voice) { named++; parts.push({voice, text: before + words.slice(colon + 1) + after}); }
    else if (parts.length) parts.at(-1).text += "\n" + line;
    else parts.push({voice: "", text: line});
  }
  if (named < 2) return [];
  const lines = [];
  let pause = 0;
  for (const {voice, text} of parts) {
    const [before, words, after] = around(text);
    pause += seconds(before);
    if (!words) continue;
    lines.push({voice, text: words, pause: Math.min(pause, 60)});
    pause = seconds(after);
  }
  if (pause && lines.length) lines.at(-1).text += ` [pause:${+pause.toFixed(3)}s]`;
  return lines;
}

// Editable recordings use authored lines. A named voice also reads the following unnamed lines.
export function editableLines(text, voices) {
  const source = text.split(/\r?\n/).map(line => {
    const [before, words, after] = around(line), {colon, voice} = voicePrefix(words, voices);
    return {line, voice, rest: voice ? before + words.slice(colon + 1) + after : line};
  });
  const named = source.filter(part => part.voice).length >= 2, lines = [];
  let speaker = "", pause = 0;
  for (const part of source) {
    const [before, words, after] = around(named ? part.rest : part.line);
    if (named && part.voice) speaker = part.voice;
    pause += seconds(before);
    if (!words) continue;
    lines.push({id: lines.length + 1, text: words, voice: speaker, pause: Math.min(pause, 60)});
    pause = seconds(after);
  }
  return {lines, tail: Math.min(pause, 60)};
}

const wavHeaderBytes = 44;
export function wavHeader(bytes, rate) {
  const view = new DataView(new ArrayBuffer(wavHeaderBytes)), text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + bytes, true); text(8, "WAVEfmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); text(36, "data"); view.setUint32(40, bytes, true);
  return view.buffer;
}

export function clipPCM(pcm, rate) {
  const loud = sample => Math.abs(sample) > 100, first = pcm.findIndex(loud), last = pcm.findLastIndex(loud);
  // Keep the natural start of the first sound. The explicit gaps in the take provide the rest of the silence.
  return new Blob([first < 0 ? pcm : pcm.subarray(Math.max(0, first - Math.round(rate * .05)), last + 1)]);
}

function linePCM(sound, line) {
  const start = wavHeaderBytes + line.start * 2, end = start + line.frames * 2;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < wavHeaderBytes || end <= start || end > (sound?.size ?? 0))
    throw Error(t("This line's audio is missing from the recording."));
  return sound.slice(start, end);
}

export function lineWav(sound, line, rate) {
  const clip = linePCM(sound, line);
  return new Blob([wavHeader(clip.size, rate), clip], {type: "audio/wav"});
}

export function assembleLines(rate, lines, tail, source, replacements) {
  const parts = [], placed = [];
  let frames = 0;
  for (const line of lines) {
    const clip = replacements?.get(line.id) ?? linePCM(source, line);
    if (clip.size === 0 || clip.size % 2) throw Error(t("The model returned no complete sound for this line."));
    const pause = Math.round(rate * line.pause) + (placed.length ? Math.round(rate * .4) : 0);
    if (pause) parts.push(new Int16Array(pause));
    frames += pause;
    placed.push({...line, start: frames, frames: clip.size / 2});
    frames += clip.size / 2;
    parts.push(clip);
  }
  if (placed.length && tail) {
    const pause = Math.round(rate * tail);
    parts.push(new Int16Array(pause));
    frames += pause;
  }
  if (frames * 2 + 36 > 0xffffffff) throw Error(t("This recording is too large for one WAV file."));
  return {sound: new Blob([wavHeader(frames * 2, rate), ...parts], {type: "audio/wav"}), lines: placed, frames};
}

export async function editLine(rate, lines, tail, source, id, action, make, text) {
  const rows = [...lines], at = rows.findIndex(line => line.id === id);
  if (at < 0) return null;
  if (action === "redo") {
    if (text !== undefined) rows[at] = {...rows[at], text};
    return assembleLines(rate, rows, tail, source, new Map([[id, await make(rows[at])]]));
  }
  if (action === "remove") rows.splice(at, 1);
  else {
    const to = at + (action === "up" ? -1 : action === "down" ? 1 : 0);
    if (to === at || to < 0 || to >= rows.length) return null;
    [rows[at], rows[to]] = [rows[to], rows[at]];
  }
  return assembleLines(rate, rows, tail, source);
}

// Models leave from 0 to 0.9 seconds of silence around a line. This puts 0.45 seconds between any two lines, and the pause
// that the text asks for: silence is held until the line goes on, and cut or filled up when the next one starts. `add` gets
// the sound piece by piece.
export function joined(rate, add) {
  const loud = sample => Math.abs(sample) > 100, between = Math.round(rate * .4), before = Math.round(rate * .05);
  let held = [], lines = 0, extra = 0, speaking = false;
  return {
    line(pause = 0) { lines++; extra += Math.round(rate * pause); speaking = false; },
    hear(pcm) {
      const first = pcm.findIndex(loud), end = pcm.findLastIndex(loud) + 1;
      if (first < 0) { if (speaking) held.push(pcm); return; }
      if (speaking) held.forEach(add);
      else {
        const gap = new Int16Array((lines > 1 ? between : 0) + extra);
        let at = 0;
        for (const part of held) { const fits = part.subarray(0, gap.length - at); gap.set(fits, at); at += fits.length; }
        if (gap.length) add(gap);
        extra = 0;
      }
      add(pcm.subarray(speaking ? 0 : Math.max(0, first - before), end));
      held = [pcm.subarray(end)];
      speaking = true;
    },
    end() { held.forEach(add); },
  };
}
