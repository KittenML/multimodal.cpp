// A text for several voices, written like a play: a line that starts with the name of a voice is read by that voice, up to
// the next such line. It takes two of them, so that a text with a colon in it stays one. `voices` has `plain` names.
export const plain = name => name.normalize().trim().toLowerCase();
export function cast(text, voices) {
  const parts = [];
  let named = 0;
  for (const line of text.split("\n")) {
    const said = line.trim(), colon = said.slice(0, 61).search(/[:：]/), voice = voices.get(plain(said.slice(0, Math.max(colon, 0))));
    if (voice) { named++; parts.push({voice, text: said.slice(colon + 1)}); }
    else if (parts.length) parts.at(-1).text += "\n" + line;
    else parts.push({voice: "", text: line});
  }
  return named > 1 ? parts.map(part => ({...part, text: part.text.trim()})).filter(part => /[\p{L}\p{N}]/u.test(part.text)) : []; // a model cannot say "---"
}

// Models leave from 0 to 0.9 seconds of silence around a line. This puts 0.45 seconds between any two lines: silence is held
// until the line goes on, and cut or filled up when the next one starts. `add` gets the sound piece by piece.
export function joined(rate, add) {
  const loud = sample => Math.abs(sample) > 100, pause = Math.round(rate * .4), before = Math.round(rate * .05);
  let held = [], lines = 0, speaking = false;
  return {
    line() { lines++; speaking = false; },
    hear(pcm) {
      const first = pcm.findIndex(loud), end = pcm.findLastIndex(loud) + 1;
      if (first < 0) { if (speaking) held.push(pcm); return; }
      if (speaking) held.forEach(add);
      else if (lines > 1) {
        const gap = new Int16Array(pause);
        let at = 0;
        for (const part of held) { const fits = part.subarray(0, pause - at); gap.set(fits, at); at += fits.length; }
        add(gap);
      }
      add(pcm.subarray(speaking ? 0 : Math.max(0, first - before), end));
      held = [pcm.subarray(end)];
      speaking = true;
    },
    end() { held.forEach(add); },
  };
}
