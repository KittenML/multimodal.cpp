// The Transcribe screen: a file or the microphone becomes text, and the text plays in step with its sound.
import {$, $$, S, TONES, amend, api, clock, current, decode, download, drawBox, drawDock, drop, esc, eventsOf, fields, hush, icon, inCloud, isCold, keep, keyOf, letters, manifest, measure, meterOf, note, params, path, placed, play, problem, quote, ready, records, said, select, soundOf, speakerProblem, squeeze, tagOf, tick, translates, wavHeader} from "./app.js";
import {cloudFetch} from "./cloud.js";
import {t} from "./i18n.js";
import {listed, star} from "./library.js";
import {textInPieces, transcriptOptions} from "./stream.js";
import {getMicrophone, microphoneChoice, microphoneReason} from "./microphone.js";

const RATE = 16000; // what the models listen to
const LIMIT = 250e6, WHOLE = 750; // bytes one request may hold, and the seconds of sound that this page opens itself
const wav = (parts, bytes) => new Blob([wavHeader(bytes, RATE), ...parts], {type: "audio/wav"});

// One transcript, and the work on it
let away = false; // the user opened another transcript while a batch ran, so the next file leaves the screen alone
function begin(name, doing, there) {
  const at = S.transcription, m = S.manifests[at.model], id = Math.max(Date.now(), (S.takes.at(-1)?.id ?? 0) + 1), key = keyOf(m.id);
  const take = {kind: "transcription", tone: letters(name) % TONES, id, text: "", lines: [], key, model: m.id, ...placed(m, params(m), there), voice: name, translate: !there && !!S.values[m.id]?.translate && translates(m), format: name.split(".").pop(), seconds: 0, bars: [], done: false};
  at.problem = null;
  S.files = [];
  at.job = {take, doing, began: performance.now(), stop: new AbortController()};
  S.takes.push(take);
  if (!away) select(take);
  drawBox();
  tick();
  return take;
}
async function end(take, sound, error) {
  const at = S.transcription;
  if (error?.name === "AbortError") error = {message: t("It was stopped before the text was ready."), hint: ""};
  take.failed = error && {message: error.message ?? String(error), hint: error.hint ?? ""};
  take.took = performance.now() - at.job.began;
  take.done = true;
  if (take.mic && take.text) take.voice = take.text.length > 48 ? take.text.slice(0, 48).replace(/\s+\S*$/, "") + "…" : take.text; // a recording is known by its first words
  await keep(take, sound);
  at.job = null; // only now: until it is saved, Stop still ends the files that wait
  if (at.on === take.id) select(take);
  drawBox();
}

const form = (m, take) => Object.entries(fields(m, take.set)).map(([name, v]) => [name, typeof v === "object" ? JSON.stringify(v) : v]);
const asTheyCome = (m, take) => !take.set.diarizer && textInPieces(m, tagOf(m.id), S.transcription.stream);
async function post(take, sound, name) {
  const body = new FormData(), {job} = S.transcription, m = await manifest(take.model);
  const stream = asTheyCome(m, take), how = take.set.diarizer ? {response_format: "verbose_json"} : transcriptOptions(stream, take.set.timestamps);
  for (const [name, v] of [["model", take.cloud ? take.model : take.key], ...take.device ? [["device", take.device]] : [], ...Object.entries(how), ...form(m, take)]) body.append(name, v);
  body.append("file", sound, name);
  isCold(job);
  const response = take.cloud ? await cloudFetch("/v1/audio/transcriptions", {body, signal: job.stop.signal, take})
    : await api(`/v1/audio/${take.translate ? "translations" : "transcriptions"}`, {body, signal: job.stop.signal});
  let last;
  if (stream) for await (const event of eventsOf(response)) last = hear(take, event);
  else last = hear(take, {type: "transcript.text.done", ...await response.json()});
  if (!last) throw {message: t("The model stopped before the end."), hint: t("Try again, or choose another model.")};
}
// Returns true for the last event of a transcript.
function hear(take, event) {
  if (event.error) throw event.error;
  if (event.type === "transcript.text.delta") take.text += event.delta;
  else if (event.type === "transcript.text.snapshot") take.text = event.text;
  else if (event.type === "transcript.text.done") { take.text = event.text.trim(); take.lines = lines(event, take.set.diarizer); return true; }
  const draft = $("#draft");
  if (draft && S.on === take.id && draft.textContent !== take.text) {
    const box = $("#paper"), low = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    draft.textContent = take.text;
    paperFind?.refresh();
    if (low) box.scrollTop = box.scrollHeight;
  }
}
// Lines with their times. A line is cut into its words only where every word is found in it, so that no text is lost.
function lines({text, segments = [], words = []}, diarizer) {
  let next = 0;
  const all = segments.map((segment, i) => {
    const line = {start: segment.start, end: segment.end, text: segment.text.trim()}, until = segments[i + 1]?.start ?? Infinity, cuts = [];
    if (diarizer && segment.speaker) line.speaker = segment.speaker;
    for (let from = 0, whole = true; next < words.length && words[next].start < until; next++) {
      const word = words[next].word.trim(), at = line.text.indexOf(word, from);
      whole &&= at >= 0;
      if (whole) { cuts.push([words[next].start, words[next].end, at]); from = at + word.length; }
      else cuts.length = 0;
    }
    if (cuts.length) line.words = cuts.map(([start, end, at], n) => [start, end, line.text.slice(n && at, cuts[n + 1]?.[2])]);
    return line;
  }).filter(line => line.text);
  return all.length ? all : text.trim() ? [{text: text.trim()}] : [];
}

const lengthOf = file => new Promise(done => {
  const probe = new Audio(), url = URL.createObjectURL(file), end = seconds => { URL.revokeObjectURL(url); done(seconds); };
  probe.onloadedmetadata = probe.ondurationchange = () => {
    if (probe.duration !== Infinity) return end(probe.duration);
    probe.currentTime = 1e9; // a recording of a browser has no length in it: a jump to its end finds it
    setTimeout(end, 3000, 0);
  };
  probe.onerror = () => end(0);
  probe.src = url;
});
// Recordings dropped or chosen together are written down one after another.
let more = []; // the ones that wait for their turn
// The files go where the user sent them: a batch that had to wait carries that with it in `cloud`.
export async function useFiles(files) {
  const at = S.transcription, failed = [];
  if (at.job || more.length) return note(t("Stop the other recording first, or wait for it."));
  const there = files.cloud ?? inCloud(at.model);
  more = [...files];
  while (more.length) {
    const file = more.shift();
    if (await useFile(file, false, there) === null) return;
    if (at.problem) failed.push(`${file.name}: ${at.problem.message}`); // the next file clears it
  }
  if (files.length > 1 && failed.length) {
    at.problem = {message: t("{0} of {1} files were not transcribed.", failed.length, files.length), hint: failed.join(" ")};
    drawBox();
  }
}
async function useFile(file, mic, there) {
  const at = S.transcription;
  if (at.job) return note(t("Stop the other recording first, or wait for it."));
  if (!ready(at.model, there)) { S.files = Object.assign([file, ...more.splice(0)], {cloud: there}); at.problem = null; away = false; return drawBox(); } // they start by themselves after the download
  const labels = !there && speakerProblem(S.manifests[at.model]);
  if (labels) { more = []; S.files = []; at.problem = labels; drawBox(); return null; }
  const take = Object.assign(begin(file.name, "Transcribing", there), {mic}), {signal} = at.job.stop;
  try {
    take.seconds = await lengthOf(file);
    // Small sound is all a model needs. A long file is sent as it is, because opening it here would need too much memory.
    const small = take.seconds && take.seconds < WHOLE && await decode(file, RATE).catch(() => null);
    signal.throwIfAborted();
    if (small) {
      const meter = meterOf(RATE);
      measure(meter, Float32Array.from(small.pcm, s => s / 32768));
      take.seconds = small.seconds;
      take.bars = squeeze(meter.heights);
      await post(take, wav([small.pcm], small.pcm.length * 2), "sound.wav");
    } else {
      if (file.size > LIMIT) throw {message: t("This file is too large."), hint: t("Use a file under 250 MB, for example an MP3.")};
      take.bars = [0];
      await post(take, file, "sound." + take.format);
    }
    await end(take, file);
    if (signal.aborted) more = []; // Stop was pressed while this one was being saved
    away = more.length > 0 && at.on !== take.id;
    return take;
  } catch (error) { // the file is still where it was, so nothing is kept
    at.job = null;
    if (signal.aborted) more = []; // Stop ends them all
    away = more.length > 0 && at.on !== take.id;
    drop(take);
    if (error.name !== "AbortError" && !signal.aborted) at.problem = error.message ? error : {message: String(error), hint: ""};
    drawBox();
  }
}
export async function again(take) {
  const there = inCloud(S.transcription.model), sound = await soundOf(take).catch(() => null);
  if (!sound) return note(t("This sound is no longer in the browser."));
  const made = await useFile(new File([sound], take.mic ? "Recording.wav" : take.voice), take.mic, there);
  if (made?.lines.length && !take.lines.length) forget(take);
}
const forget = take => { drop(take); records("readwrite", (takes, sounds) => { takes.delete(take.id); sounds.delete(take.id); }).catch(() => {}); drawBox(); };

// Words while the microphone is on. Where that does not work, the connection closes and the recording is sent after Stop.
function listen(take, m) {
  let socket;
  try { socket = new WebSocket(location.origin.replace("http", "ws") + "/v1/audio/transcriptions/stream"); }
  catch { return null; } // The browser blocked live transcription. Send the recording on Stop.
  const early = [];
  const {"timestamp_granularities[]": times, ...rest} = fields(m, take.set);
  const last = new Promise(done => {
    socket.onmessage = ({data}) => { const event = JSON.parse(data); try { if (hear(take, event)) done(true); } catch { socket.close(); } };
    socket.onclose = () => done(false);
  });
  socket.onopen = () => { for (const piece of [JSON.stringify({type: "session.config", session: {model: take.key, ...take.device && {device: take.device}, ...rest, ...times && {timestamp_granularities: [times]}}}), ...early]) socket.send(piece); };
  const send = piece => { if (socket.readyState === 1) socket.send(piece); else if (!socket.readyState) early.push(piece); };
  return {send, async finish(signal) {
    signal.addEventListener("abort", () => socket.close());
    send(JSON.stringify({type: "input_audio.done"}));
    const whole = await last;
    signal.throwIfAborted();
    return whole;
  }};
}
// `heard` gets every tenth of a second, `lost` is called when the microphone is unplugged. Returns what closes it,
// or nothing while it is already open.
let open = false;
export const micOpen = () => open;
export async function openMic(rate, heard, lost, wanted) {
  if (open) return;
  open = true;
  let mic, ctx;
  const close = () => { open = false; mic?.getTracks().forEach(track => track.stop()); ctx?.close(); };
  try {
    // Have the processor ready before capture starts, so a slow module load cannot cut off the first words.
    ctx = new AudioContext({sampleRate: rate});
    await ctx.audioWorklet.addModule("/ui/mic.js");
    let node = new AudioWorkletNode(ctx, "mic");
    if (!wanted()) return close();
    mic = await getMicrophone(note);
    if (!wanted()) return close();
    const track = mic.getTracks()[0];
    let source;
    try { source = ctx.createMediaStreamSource(mic); }
    catch (error) {
      // Firefox can require the device rate for a microphone. Reuse the granted stream.
      if (error.name !== "NotSupportedError") throw error;
      ctx.close();
      ctx = undefined;
      ctx = new AudioContext();
      source = ctx.createMediaStreamSource(mic);
      await ctx.audioWorklet.addModule("/ui/mic.js");
      if (!wanted()) return close();
      node = new AudioWorkletNode(ctx, "mic");
      // Limit frequencies above the target Nyquist frequency before reducing the rate.
      if (ctx.sampleRate > rate) for (const q of [0.517638, 0.707107, 1.931852]) {
        const filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.value = rate * 0.4;
        filter.Q.value = 20 * Math.log10(q);
        source.connect(filter);
        source = filter;
      }
    }
    if (track.readyState === "ended") throw Error("The microphone disconnected. Connect it and try again.");
    track.onended = lost;
    node.port.onmessage = ({data}) => {
      if (data.length === rate / 10) return heard(data);
      // Each worklet message contains exactly 100 ms, including at 44.1 kHz.
      const out = new Float32Array(rate / 10);
      for (let i = 0; i < out.length; i++) {
        const x = i * data.length / out.length, j = Math.floor(x);
        out[i] = data[j] + (x - j) * ((data[j + 1] ?? data[j]) - data[j]);
      }
      heard(out);
    };
    source.connect(node);
  } catch (error) {
    close();
    throw {message: t("The microphone cannot be used."), hint: microphoneReason(error)};
  }
  return close;
}
export async function record() {
  const at = S.transcription, model = at.model, there = inCloud(model), early = [];
  if (at.job) return;
  const labels = !there && speakerProblem(S.manifests[at.model]);
  if (labels) { at.problem = labels; return drawDock(); }
  let close, stop, heard = data => early.push(data);
  const stopped = new Promise(done => { stop = done; });
  hush();
  const wanted = () => !at.job && S.page === "transcribe" && S.kind === "transcription" && at.model === model;
  try { close = await openMic(RATE, data => heard(data), stop, wanted); } catch (error) { at.problem = error; return drawDock(); }
  if (!close) return;
  if (!wanted()) return close(); // the user went on while it opened
  const m = S.manifests[at.model], currentLabels = !there && speakerProblem(m);
  if (currentLabels) { close(); at.problem = currentLabels; return drawDock(); }
  const take = begin("Recording", "Listening", there), {job} = at, parts = [], meter = meterOf(RATE), live = take.cloud || take.translate || !asTheyCome(m, take) ? null : listen(take, m);
  job.stop = {abort: stop};
  heard = data => {
    parts.push(Int16Array.from(data, s => Math.max(-1, Math.min(1, s)) * 32767));
    measure(meter, data);
    live?.send(data);
    $("#meter path")?.setAttribute("d", path(meter.heights.slice(-100)));
  };
  early.forEach(heard);
  await stopped;
  heard = () => {};
  close();
  Object.assign(job, {stop: new AbortController(), doing: "Finishing", began: performance.now()});
  take.seconds = meter.count / RATE;
  take.bars = squeeze(meter.heights);
  Object.assign(take, {format: "wav", mic: true});
  drawBox();
  const sound = wav(parts, meter.count * 2);
  try {
    if (!(await live?.finish(job.stop.signal))) { take.text = ""; await post(take, sound, "sound.wav"); }
    await end(take, sound);
  } catch (error) { await end(take, sound, error); } // a recording is never thrown away
}

// What is on the screen
export const drawDrop = () => {
  const {job} = S.transcription, busy = job?.doing === "Listening", [first] = S.files;
  const says = S.files.length > 1
    ? S.files.cloud ? t("{0} files start when Cloud is ready.", S.files.length) : t("{0} files start when the model is here.", S.files.length)
    : first ? S.files.cloud ? t("{0} starts when Cloud is ready.", first.name) : t("{0} starts when the model is here.", first.name)
    : more.length > 1 ? t("{0} more wait their turn.", more.length) : more.length ? t("1 more waits its turn.")
    : t("Drop sound or video files here, or choose them.");
  const el = $("#drop-file"), html = busy ? `<svg id="meter" viewBox="0 0 400 40" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke"/></svg>`
    : `${icon("transcription")}<span>${esc(says)}</span><input type="file" id="file" accept="audio/*,video/*" multiple ${job ? "disabled" : ""}>`;
  // An unchanged box is left alone, so a file chooser that is open stays tied to its input.
  if (el.drawn !== html) el.innerHTML = el.drawn = html;
  const choice = $("#transcribe-microphone");
  choice.hidden = busy;
  if (!choice.firstElementChild) choice.innerHTML = microphoneChoice();
};
// Keep the recording's stored name and the user's own filenames and first words unchanged.
function title(take) {
  const listening = S.transcription.job?.take === take && S.transcription.job.doing === "Listening";
  if (listening) return t("Recording");
  return take.mic && take.voice === "Recording" && (!take.done || !take.text) ? t("Audio recording") : take.voice;
}
export const history = () => {
  const all = listed("transcription");
  return all.length ? `<div class="head"><h2>${all.length === 1 ? t("1 transcript") : t("{0} transcripts", all.length)}</h2></div><div class="cards wide">${all.map(take => `<button type="button" id="t-${take.id}" data-tool="select" data-tone="${take.tone}" ${take.id === S.on ? 'aria-current="true"' : ""}><span><b>${star(take)}${esc(title(take))}</b><small>${take.seconds ? clock(take.seconds) + ", " : ""}${new Date(take.id).toLocaleString([], {dateStyle: "medium", timeStyle: "short"})}</small></span></button>`).join("")}</div>` : "";
};
// Match the displayed text, including phrases split into timestamped words or across lines.
export function transcriptMatches(lines, query) {
  const text = query.trim();
  if (!text) return [];
  const pattern = new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu");
  // Lines are joined with a space, except where Chinese or Japanese runs from one into the next.
  const unspaced = /[\p{sc=Han}\p{scx=Hira}\p{scx=Kana}\u3000-\u303f\uff00-\uff65]/u;
  const starts = [];
  let joined = "", line = 0;
  for (const each of lines) {
    if (each && joined && !(unspaced.test(joined.at(-1)) && unspaced.test(each[0]))) joined += " ";
    starts.push(joined.length);
    joined += each;
  }
  const lineOf = index => { while (starts[line + 1] <= index) line++; return line; }; // asked in rising order
  return Array.from(joined.matchAll(pattern), match => {
    const end = match.index + match[0].length, first = lineOf(match.index), last = lineOf(end - 1);
    return {line: first, start: match.index - starts[first], end: end - starts[last], ...last > first && {endLine: last}};
  });
}

let paperFind;
function findInPaper(paper, query, active) {
  const bar = $("#transcript-find", paper), input = $("input", bar), status = $("output", bar);
  const previous = $("#find-previous", bar), next = $("#find-next", bar);
  let lines, matches = [], marks = [];
  const show = scroll => {
    for (const mark of marks) {
      const parent = mark.parentNode;
      if (!parent) continue;
      mark.replaceWith(mark.textContent);
      parent.normalize();
    }
    marks = [];
    previous.disabled = next.disabled = matches.length < 2;
    const count = matches.length ? t("{0} of {1}", active + 1, matches.length) : input.value.trim() ? t("No matches") : "";
    if (status.textContent !== count) status.textContent = count;
    const match = matches[active];
    if (!match) return;
    const pieces = [], last = match.endLine ?? match.line;
    for (let i = match.line; i <= last; i++) {
      const walker = document.createTreeWalker(lines[i], NodeFilter.SHOW_TEXT);
      const from = i === match.line ? match.start : 0, to = i === last ? match.end : Infinity;
      let offset = 0;
      for (let node = walker.nextNode(); node && offset < to; node = walker.nextNode()) {
        const start = Math.max(0, from - offset), end = Math.min(node.length, to - offset);
        if (start < end) pieces.push({node, start, end});
        offset += node.length;
      }
    }
    marks = pieces.map(({node, start, end}) => {
      const range = document.createRange(), mark = document.createElement("mark");
      range.setStart(node, start);
      range.setEnd(node, end);
      range.surroundContents(mark);
      return mark;
    });
    if (scroll) marks[0]?.scrollIntoView({block: "center"});
  };
  const refresh = (scroll = false, reset = false) => {
    lines = [...paper.querySelectorAll("[data-line], #draft")];
    const text = lines.map(line => line.textContent);
    bar.hidden = !text.some(line => line.trim());
    matches = transcriptMatches(text, input.value);
    active = reset ? 0 : Math.max(0, Math.min(active, matches.length - 1));
    show(scroll);
  };
  const step = by => {
    if (!matches.length) return;
    active = (active + by + matches.length) % matches.length;
    show(true);
  };
  input.value = query;
  input.addEventListener("input", () => refresh(true, true));
  input.addEventListener("keydown", event => {
    if (event.key !== "Enter" || event.isComposing) return;
    event.preventDefault();
    step(event.shiftKey ? -1 : 1);
  });
  previous.addEventListener("click", () => step(-1));
  next.addEventListener("click", () => step(1));
  refresh();
  return {bar, input, refresh, get active() { return active; }};
}

function paperLine(line, i, timed, edit) {
  const time = timed ? `<button type="button" data-at="${line.start}" aria-label="${esc(t("Play from {0}", clock(line.start)))}">${clock(line.start)}</button>` : "";
  const text = line.words && !edit ? line.words.map(([start, , word]) => `<span data-at="${start}">${esc(word.trimEnd())}</span>${/\s$/.test(word) ? " " : ""}`).join("") : esc(line.text);
  const spoken = `<p data-line="${i}" ${edit ? `contenteditable="plaintext-only" role="textbox" aria-label="${esc(t("Line {0}", i + 1))}"` : timed ? `data-at="${line.start}"` : ""}>${text}</p>`;
  const content = line.speaker ? `<div><b class="speaker-label">${esc(line.speaker)}</b>${spoken}</div>` : spoken;
  return `<li>${time}${content}</li>`;
}
export function drawPaper() {
  const take = current(), el = $("#paper"), timed = take?.lines[0]?.start !== undefined, edit = S.editing === take?.id;
  const previous = el.transcript === take?.id ? paperFind : undefined;
  const focused = document.activeElement, focusId = previous?.bar.contains(focused) ? focused.id : undefined;
  const selection = previous && focused === previous.input ? [focused.selectionStart, focused.selectionEnd, focused.selectionDirection] : null;
  el.transcript = take?.id;
  marked = [];
  paperFind = undefined;
  if (!take) return el.replaceChildren();
  el.dataset.tone = take.tone;
  const searchable = !edit && !take.failed && (!take.done || take.lines.some(line => line.text.trim()));
  const find = searchable ? `<div id="transcript-find" role="search" aria-label="${esc(t("Transcript"))}" hidden><input type="search" id="find-transcript" aria-label="${esc(t("Find in transcript"))}" placeholder="${esc(t("Find in transcript"))}"><output aria-live="polite"></output><button type="button" class="chip" id="find-previous" aria-label="${esc(t("Previous match"))}">${t("Previous")}</button><button type="button" class="chip" id="find-next" aria-label="${esc(t("Next match"))}">${t("Next")}</button></div>` : "";
  el.innerHTML = `<h2>${esc(title(take))}</h2>${find}` + (!take.done ? `<p id="draft">${esc(take.text)}</p><p id="status" role="status"></p>`
    : take.failed ? `${problem(take.failed)}<button type="button" class="chip" data-tool="again">${icon("again")}${t("Transcribe again")}</button>`
    : !take.lines.length ? `<p>${t("No speech was found in this recording.")}</p>`
    : `<ol class="${timed ? "timed" : ""}">${take.lines.map((line, i) => paperLine(line, i, timed, edit)).join("")}</ol>`);
  if (searchable) {
    paperFind = findInPaper(el, previous?.input.value ?? "", previous?.active ?? 0);
    if (focusId && !paperFind.bar.hidden) {
      const control = document.getElementById(focusId);
      (control.disabled ? paperFind.input : control).focus({preventScroll: true});
      if (selection) paperFind.input.setSelectionRange(...selection);
    }
  }
}
// Marks the line and the word that are being spoken.
let marked = [];
export function followText(take, at) {
  if (S.on !== take.id || S.editing === take.id || !take.done) return;
  const i = at ? take.lines.findLastIndex(line => line.start <= at + .05) : -1, n = take.lines[i]?.words?.findLastIndex(([start]) => start <= at + .05) ?? -1;
  if (marked[0] === i && marked[1] === n) return;
  const p = $$("#paper [data-line]")[i];
  for (const el of $$("#paper .now")) el.classList.remove("now");
  p?.classList.add("now");
  p?.querySelectorAll("span[data-at]")[n]?.classList.add("now");
  if (marked[0] !== i) p?.scrollIntoView({block: "nearest", behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth"});
  marked = [i, n];
}
let saving = 0;
export function correct(el) {
  const take = current(), line = take.lines[el.dataset.line];
  line.text = el.textContent.replace(/\s+/g, " ").trim(); // an empty line would end a subtitle
  delete line.words; // their times belong to the old text
  take.text = take.lines.map(l => l.text).filter(Boolean).join(/\s/.test(take.text) ? " " : ""); // Chinese and Japanese have no spaces
  clearTimeout(saving);
  saving = setTimeout(() => amend(take, {lines: take.lines, text: take.text}), 400);
}

// Copies for other programs
const stamp = (seconds, point) => new Date(Math.round(seconds * 1000)).toISOString().slice(11, 23).replace(".", point);
export const transcriptLine = line => line.speaker ? `${line.speaker}: ${line.text}` : line.text;
export const FILES = {
  txt: take => take.lines.map(transcriptLine).join("\n") + "\n",
  srt: take => take.lines.map((line, i) => `${i + 1}\n${stamp(line.start, ",")} --> ${stamp(line.end, ",")}\n${transcriptLine(line)}\n`).join("\n"),
  vtt: take => "WEBVTT\n\n" + take.lines.map(line => `${stamp(line.start, ".")} --> ${stamp(line.end, ".")}\n${transcriptLine(line).replace(/&/g, "&amp;").replace(/</g, "&lt;")}\n`).join("\n"),
  json: take => JSON.stringify({text: take.text, segments: take.lines.map(({words, ...line}) => ({...line, ...words && {words: words.map(([start, end, word]) => ({start, end, word: word.trim()}))}}))}, null, 1) + "\n",
};
export function saveMenu() {
  const take = current(), timed = take.lines[0]?.start !== undefined;
  return [...take.lines.length ? [["txt", t("Text")], ...timed ? [["srt", t("Subtitles")], ["vtt", t("Subtitles for the web")], ["json", t("Everything, with times")]] : []] : [], ["sound", t("The sound")]].map(([kind, name]) => `<button type="button" data-save="${kind}"><b>${name}</b><small>${esc((kind === "sound" ? take.format : kind).toUpperCase())}</small></button>`).join("");
}
export async function save(take, kind) {
  const sound = kind === "sound" ? await soundOf(take).catch(() => null) : new Blob([FILES[kind](take)], {type: "text/plain"});
  if (!sound) return note(t("This sound is no longer in the browser."));
  download(sound, take.voice.replace(/\.[^.]*$/, ""), kind === "sound" ? take.format : kind);
}
export function transcriptCommand(take, m, view) {
  const timed = take.lines[0]?.start !== undefined, file = take.mic ? "recording.wav" : take.voice;
  const set = timed && take.set.timestamps === "word" ? {...take.set, timestamps: "segment"} : take.set; // word times would put one word in each subtitle
  if (view === "Command") return ["multimodal run", take.key, ...said(file, [...take.device ? [`--device ${take.device}`] : [], ...take.translate ? ["--task translate"] : [], ...Object.entries(set).map(([name, v]) => m.params[name]?.flag ? `${m.params[name].flag} ${quote(v)}` : `--set ${name}=${quote(v)}`), "-o", "transcript." + (timed ? "srt" : "txt")])].join(" ");
  // curl reads "," and ";" in a file name as its own syntax, unless the name is quoted. --form-string takes a value as it is.
  const upload = quote(/[,;"]/.test(file) ? `file=@"${file.replace(/["\\]/g, "\\$&")}"` : `file=@${file}`);
  const curl = navigator.userAgent.includes("Windows") ? "curl.exe" : "curl"; // in Windows PowerShell "curl" is something else
  return [`${curl} ${location.origin}/v1/audio/${take.translate ? "translations" : "transcriptions"}`, `-F model=${quote(take.key)}`, ...take.device ? [`-F device=${take.device}`] : [], `-F ${upload}`, ...form(m, take).map(([name, v]) => `--form-string ${quote(`${name}=${v}`)}`), `-F response_format=${timed ? "verbose_json" : "json"}`].join(" ");
}
