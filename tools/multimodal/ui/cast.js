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

export function cast(text, voices) {
  const parts = [];
  let named = 0;
  for (const line of text.split("\n")) {
    const [before, words, after] = around(line), colon = words.slice(0, 61).search(/[:：]/), voice = voices.get(plain(words.slice(0, Math.max(colon, 0))));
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
