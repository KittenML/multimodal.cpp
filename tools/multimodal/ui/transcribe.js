// The Transcribe screen: a file or the microphone becomes text, and the text plays in step with its sound.
import {$, $$, S, TONES, amend, api, clock, curl, current, decode, diarizerKey, download, drawBox, drawDock, drop, esc, eventsOf, fields, hush, icon, inCloud, inputsOf, isCold, keep, keyOf, labelsLive, labelsWhen, letters, manifest, measure, meterOf, missing, note, onCard, onlyTimes, params, path, placed, play, precisionOf, problem, quote, ready, records, replyOf, said, select, sentDevice, soundOf, settingsProblem, squeeze, tagOf, tick, translates, wavHeader} from "./app.js";
import {cloudFetch} from "./cloud.js";
import {t} from "./i18n.js";
import {listed, star} from "./library.js";
import {hearsLive, saysMore, textInPieces, transcriptOptions} from "./stream.js";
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
// A microphone also hears silence and noise, and some models write words for them. So the server looks for speech
// first, as `multimodal listen` does; words still come while somebody speaks. What the person set wins. Words to align
// need the whole recording, and the server takes them without this only.
export const leavesOutSilence = m => Boolean(m.params?.vad_threshold) && !S.values[m.id]?.align_text;
function fromMicrophone(take, m) {
  if (leavesOutSilence(m) && !take.cloud) {
    const {vad = true, vad_threshold: limit = ""} = S.values[m.id] ?? {};
    take.set = {...take.set, vad, ...vad && limit !== "" && {vad_threshold: Number(limit)}};
  }
  return Object.assign(take, {mic: true});
}
async function end(take, sound, error, inputs) {
  const at = S.transcription;
  if (error?.name === "AbortError") error = {message: t("It was stopped before the text was ready."), hint: ""};
  else if (error?.param === "file") error = {...error, hint: ""}; // a recording has no request field to check
  take.failed = error && {message: error.message ?? String(error), hint: error.hint ?? ""};
  take.took = performance.now() - at.job.began;
  take.done = true;
  if (take.mic && take.text && !(take.whole && take.lines[0]?.start !== undefined)) take.voice = take.text.length > 48 ? take.text.slice(0, 48).replace(/\s+\S*$/, "") + "…" : take.text; // a recording is known by its first words, but not by its speakers' names
  await keep(take, sound, at.job.reply, inputs);
  at.job = null; // only now: until it is saved, Stop still ends the files that wait
  if (at.on === take.id) select(take);
  drawBox();
}

const speakersFrom = (m, take) => take.cloud ? take.set.diarizer : diarizerKey(m, take.set.diarizer, sentDevice(take).device ?? "");
const form = (m, take) => Object.entries(fields(m, take.set)).map(([name, v]) =>
  [name, typeof v === "object" ? JSON.stringify(v) : name === "diarizer" ? speakersFrom(m, take) : v]);
const asTheyCome = m => textInPieces(m, tagOf(m.id), S.transcription.stream);
const live = (m, take) => !take.cloud && !take.translate && hearsLive(m) && asTheyCome(m);
// The speaker models answer with numbers too. Save has the whole reply, and the screen says what the numbers are.
const numbersIn = ({segments, effective, duration = effective?.audio_duration_s, frame_probabilities: chances, frame_embeddings: sound}) => ({
  // Speaker turns may carry an embedding too; only an answer that names nobody is the numbers alone.
  ...segments?.[0]?.embedding && !segments[0].speaker && {embedding: segments[0].embedding.length},
  ...chances?.length && {chances: [chances[0].length, Math.round(duration * 1000 / chances.length)]},
  ...sound && {sound: [sound.dim, sound.frame_ms]},
});
const aboutNumbers = ({embedding, chances, sound}) => [
  embedding && t("The voice as {0} numbers. The more alike two voices are, the closer their numbers.", embedding),
  chances && t("How likely each of {0} speakers is to be talking, every {1} ms.", ...chances),
  sound && t("The sound as {0} numbers, every {1} ms.", ...sound),
  t("Save has the numbers, as JSON."),
].filter(Boolean).join(" ");
function keepReply(take, reply, whole) {
  const numbers = numbersIn(reply);
  S.transcription.job.reply = whole;
  take.whole = true;
  if (Object.keys(numbers).length) take.numbers = numbers;
  if (numbers.embedding) { take.lines = []; take.text = ""; }
}
async function post(take, sounds, name) { // one recording, or several to compare
  const body = new FormData(), {job} = S.transcription, m = await manifest(take.model);
  const whole = !take.cloud && saysMore(m), stream = !whole && !take.set.diarizer && asTheyCome(m), how = take.set.diarizer || whole && !take.compared ? {response_format: "verbose_json"} : take.compared ? {response_format: "json"} : transcriptOptions(stream, take.set.timestamps);
  for (const [name, v] of [["model", take.cloud ? take.model : take.key], ...take.device ? [["device", take.device]] : [], ...take.threads ? [["threads", take.threads]] : [], ...Object.entries(how), ...form(m, take)]) body.append(name, v);
  for (const sound of [sounds].flat()) body.append("file", sound, name ?? sound.name);
  isCold(job);
  const response = take.cloud ? await cloudFetch("/v1/audio/transcriptions", {body, signal: job.stop.signal, take})
    : await api(`/v1/audio/${take.translate ? "translations" : "transcriptions"}`, {body, signal: job.stop.signal});
  let last;
  if (stream) for await (const event of eventsOf(response)) last = hear(take, event);
  else {
    const kept = whole && await response.blob(), reply = kept ? JSON.parse(await kept.text()) : await response.json();
    last = hear(take, {type: "transcript.text.done", ...reply});
    if (kept) keepReply(take, reply, kept);
    if (kept && !m.outputs.formats.includes("srt")) take.lines = lines(take); // sounds have no subtitles
  }
  if (!last) throw {message: t("The model stopped before the end."), hint: t("Try again, or choose another model.")};
}
// Nemotron 3 Diarization has eight names. It gives a ninth voice one of them, and does not know that it did.
const noMoreNames = (take, voices) => voices.size === 8 && (take.set.diarizer || take.model === "nemotron-3-diarization")
  ? t("8 speakers, the most that can be told apart. Any other voice gets one of these names.") : "";
// Returns true for the last event of a transcript.
function hear(take, event) {
  if (event.type === "speakers.unavailable") {
    S.transcription.job.nameless = /memory/.test(event.error.message) ? t("Not enough memory to show speakers live, so they appear when the recording is finished.")
      : t("Speakers cannot be shown live now, so they appear when the recording is finished.");
    if (S.kind === "transcription") drawDock();
    return;
  }
  if (event.error) throw event.error;
  if (event.type === "session.waiting" || event.type === "session.updated") {
    const {job} = S.transcription, queued = event.type === "session.waiting";
    if (queued !== !!job.queued) { job.queued = queued; if (S.kind === "transcription") drawDock(); }
    return;
  }
  if (event.speaker) {
    const {job} = S.transcription, before = job.voices?.size;
    (job.voices ??= new Set()).add(event.speaker);
    if (job.voices.size !== before && noMoreNames(take, job.voices) && S.kind === "transcription") drawDock();
  }
  if (S.transcription.job?.named && ["delta", "snapshot", "segment"].some(kind => event.type === `transcript.text.${kind}`)) take.text = namedSoFar(event, take.set.timestamps === "word");
  else if (event.type === "transcript.text.delta") take.text += event.delta;
  else if (event.type === "transcript.text.snapshot") take.text = event.text;
  else if (event.speaker) take.text = turnsSoFar(event);
  else if (event.transcripts) { take.lines = scores(event.transcripts, take.compared); take.text = take.lines.map(transcriptLine).join("\n"); return true; }
  else if (event.type === "transcript.text.done") {
    const language = event.language || event.effective?.detected_language;
    const byWord = onlyTimes(S.manifests[take.model]);
    Object.assign(take, {text: event.text.trim(), lines: lines(event, take.set.diarizer, byWord), ...byWord && {byWord}, ...language && {language}});
    return true;
  }
  const draft = $("#draft");
  if (draft && S.on === take.id && (draft.textContent !== take.text || event.snapshot)) {
    const box = $("#paper"), low = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    // A live snapshot can refine the delivery without changing the words.
    if (event.snapshot?.word_level_annotations) draft.innerHTML = expression(take.text, event.snapshot.word_level_annotations);
    else draft.textContent = take.text;
    paperFind?.refresh();
    if (low) box.scrollTop = box.scrollHeight;
  }
}
// Each finished sentence with its speaker, then the words that have none yet. The two may differ in their spaces.
function namedSoFar({type, delta, text, speaker, words}, wordTimes) {
  const {job} = S.transcription, letters = text => text.replace(/\s+/g, "").length;
  if (type === "transcript.text.segment") {
    const wordList = wordTimes && Array.isArray(words) && words.length ? words : [];
    const timed = wordList.length > 0 && wordList.every(word => typeof word?.word === "string" &&
      Number.isFinite(word.start) && Number.isFinite(word.end) && word.end >= word.start);
    const line = timed && lines({text, segments: [{text}], words: wordList})[0];
    // A matching subset is not enough: uncovered letters, marks or digits must stay unnamed.
    let at = 0, covered = timed;
    for (const word of timed ? wordList : []) {
      const part = word.word.trim(), found = part ? text.indexOf(part, at) : -1;
      if (found < 0 || /[\p{L}\p{M}\p{N}]/u.test(text.slice(at, found))) { covered = false; break; }
      at = found + part.length;
    }
    covered &&= !/[\p{L}\p{M}\p{N}]/u.test(text.slice(at));
    const aligned = covered && line?.words?.length === wordList.length;
    if (aligned && wordList.some(word => word.speaker)) {
      const groups = [];
      for (const [i, [, , part]] of line.words.entries()) {
        const who = wordList[i].speaker;
        if (groups.length && groups.at(-1).speaker === who) groups.at(-1).text += part;
        else groups.push({speaker: who, text: part});
      }
      for (const group of groups) job.named.push(transcriptLine({...group, text: group.text.trim()}));
    } else job.named.push(transcriptLine({speaker: wordList.length && !aligned ? undefined : speaker, text: text.trim()}));
    job.printed = (job.printed ?? 0) + letters(text);
  } else job.heard = delta === undefined ? text : (job.heard ?? "") + delta;
  const {named, heard = ""} = job;
  let at = 0;
  for (let left = job.printed ?? 0; left > 0 && at < heard.length; at++) left -= letters(heard[at]);
  return [...named, heard.slice(at).trim()].filter(Boolean).join("\n");
}
// Who spoke when, while the microphone is on. ".partial" is where the turn of somebody who still talks stands.
function turnsSoFar({type, start, end, speaker}) {
  const {job} = S.transcription, turns = (job.turns ?? []).filter(turn => !turn.open || turn.speaker !== speaker);
  job.turns = [...turns, {start, end, speaker, open: type.endsWith(".partial")}].sort((a, b) => a.start - b.start);
  return job.turns.map(turn => `${clock(turn.start)} – ${clock(turn.end)}  ${turn.speaker}`).join("\n");
}
// How alike the first recording and each of the others are
const scores = (transcripts, files) => transcripts.slice(1).map(({similarity}, i) => ({speaker: `${files[0].name} · ${files[i + 1].name}`, text: similarity.toFixed(3)}));
// Lines with their times. A line is cut into its words only where every word is found in it, so that no text is lost.
function lines({text, segments = [], words = []}, diarizer, byWord) {
  // A given text is timed word by word: each word is a line, with its own time and its own subtitle, as the API writes it.
  if (byWord && words.length) return words.map(({word, start, end}, i) => {
    const after = words[i + 1]?.start; // a word that ends where it starts would never show
    return {start, end: end > start ? end : after > start ? Math.min(start + .2, after) : start + .2, text: word.trim()};
  });
  let next = 0;
  const all = segments.map((segment, i) => {
    const line = {start: segment.start, end: segment.end, text: segment.text.trim()}, until = segments[i + 1]?.start ?? Infinity, cuts = [];
    if (diarizer && segment.speaker) line.speaker = segment.speaker;
    if (segment.text.startsWith("\n\n")) line.para = true;
    else if (segment.text.startsWith("\n")) line.lineBreak = true;
    // Enhanced KittenASR returns these per segment. Keep the display independent of the raw marker syntax.
    if (Array.isArray(segment.word_level_annotations)) {
      line.word_level_annotations = segment.word_level_annotations;
      if (typeof segment.enrich_text === "string" && segment.enrich_text) line.enrich_text = segment.enrich_text;
      if (typeof segment.accent === "string" && segment.accent) line.accent = segment.accent;
    }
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
// A file that waits for the model is opened here first, so that a broken one is said before the download. It still waits:
// a server reads some files that a browser does not.
async function checkWaiting(files) {
  const lengths = await Promise.all(files.map(lengthOf)), bad = files[lengths.indexOf(0)];
  if (!bad || S.files !== files) return;
  S.transcription.problem = {message: t("This browser cannot open {0}.", bad.name), hint: t("It may be broken. Check that it plays before you download the model.")};
  drawBox();
}
// Speakers are compared in one request, which holds every recording. One alone waits for the next.
const compares = (id, there = inCloud(id)) => !there && !!S.manifests[id] && !!params(S.manifests[id]).similarity;
let held = {files: []}; // what waits for another recording, or what could not be compared
const waiting = () => held.model === S.transcription.model && compares(held.model) ? held.files : [];
async function compare(files) {
  const at = S.transcription;
  held = files.length < 2 ? {model: at.model, files} : {files: []};
  at.problem = null;
  if (files.length < 2) { drawBox(); return note(t("Choose a recording to compare with {0}", files[0].name)); }
  if (!ready(at.model)) { S.files = Object.assign([...files], {cloud: false}); checkWaiting(S.files); return drawBox(); }
  const compared = files.map(({name}) => ({name, length: 0}));
  const take = Object.assign(begin(files.map(file => file.name).join(", "), "Transcribing"), {format: "wav", compared}), {signal} = at.job.stop;
  try {
    if (files.some(file => !file.size)) throw {message: t("This file is empty."), hint: t("Choose an audio or video file.")};
    if (files.reduce((sum, file) => sum + file.size, 0) > LIMIT) throw {message: t("This file is too large."), hint: t("Use a file under 250 MB, for example an MP3.")};
    // The files go as they are. What is kept, to play and to compare again, is one sound with all of them.
    const meter = meterOf(RATE), parts = [];
    for (const [i, file] of files.entries()) {
      const seconds = await lengthOf(file), {pcm} = seconds && seconds < WHOLE && await decode(file, RATE).catch(() => null) || {pcm: new Int16Array(0)};
      signal.throwIfAborted();
      measure(meter, Float32Array.from(pcm, s => s / 32768));
      parts.push(pcm);
      compared[i].length = pcm.length;
    }
    take.seconds = meter.count / RATE;
    take.bars = meter.heights.length ? squeeze(meter.heights) : [0];
    await post(take, files);
    // Keep original files separately from the playable preview, including those the browser cannot decode.
    await end(take, wav(parts, meter.count * 2), undefined, files);
  } catch (error) {
    at.job = null;
    drop(take);
    if (error.name !== "AbortError" && !signal.aborted) {
      at.problem = error.param === "file" ? {message: error.message, hint: ""} : error.message ? error : {message: String(error), hint: ""};
      held = {model: take.model, files};
      select(undefined, "transcription");
    }
    drawBox();
  }
}
// One of the recordings that wait is taken away. The last one leaves the box as it was.
export function unhold(i) {
  held = {...held, files: held.files.filter((_, at) => at !== i)};
  S.transcription.problem = null;
  drawBox();
}
// The recordings of a comparison, or nothing when one could not be opened here.
function split({compared}, sound) {
  let at = 44;
  return compared.every(({length}) => length) && compared.map(({name, length}) => {
    const pcm = sound.slice(at, at += length * 2);
    return new File([wav([pcm], length * 2)], name);
  });
}
// What is plainly something else is refused at once, and not after a model was downloaded for it. Some systems call a .ts video text.
const other = ({type, name}) => /^(text|image|font)\/|^application\/(pdf|zip|json|msword|vnd\.)/.test(type) && !/\.m?ts$/i.test(name);
// Recordings dropped or chosen together are written down one after another.
let more = []; // the ones that wait for their turn
// The files go where the user sent them: a batch that had to wait carries that with it in `cloud`.
export async function useFiles(files) {
  const at = S.transcription, failed = [];
  if (S.deviceChange?.id === at.model) return note(t("Wait for the hardware change before adding a recording."));
  if (at.opening) return note(t("Cancel microphone startup first."));
  if (at.job || more.length) return note(t("Stop the other recording first, or wait for it."));
  const there = files.cloud ?? inCloud(at.model);
  const wrong = files.map(file => !file.size ? t("This file is empty.") : other(file) ? t("This is not an audio or video file.") : ""), first = wrong.find(Boolean);
  if (first && (files.length === 1 || compares(at.model, there))) {
    at.problem = {message: files.length === 1 ? first : `${files[wrong.indexOf(first)].name}: ${first}`, hint: t("Choose an audio or video file.")};
    return drawBox();
  }
  // Of what could not be compared, two or more new ones take the place. One alone joins the others.
  if (compares(at.model, there)) return compare([...files.length > 1 && waiting().length > 1 ? [] : waiting(), ...files]);
  more = files.filter((file, i) => !wrong[i] || !failed.push(`${file.name}: ${wrong[i]}`));
  while (more.length) {
    const file = more.shift();
    if (await useFile(file, false, there) === null) return;
    if (at.problem) failed.push(`${file.name}: ${at.problem.message}`); // the next file clears it
  }
  if (files.length > 1 && failed.length) {
    at.problem = {message: t("{0} of {1} files were not transcribed.", failed.length, files.length), hint: failed.join("\n")};
    drawBox();
  }
}
async function useFile(file, mic, there) {
  const at = S.transcription;
  if (at.job) return note(t("Stop the other recording first, or wait for it."));
  if (!ready(at.model, there)) { S.files = Object.assign([file, ...more.splice(0)], {cloud: there}); at.problem = null; away = false; checkWaiting(S.files); return drawBox(); } // they start by themselves after the download
  const labels = !there && settingsProblem(S.manifests[at.model]);
  if (labels) { more = []; S.files = []; at.problem = labels; select(undefined, "transcription"); drawBox(); return null; }
  const take = begin(file.name, "Transcribing", there), {signal} = at.job.stop;
  if (mic) fromMicrophone(take, S.manifests[at.model]);
  try {
    if (!file.size) throw {message: t("This file is empty."), hint: t("Choose an audio or video file.")};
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
    const shown = at.on === take.id;
    drop(take);
    if (error.code === "invalid_audio") error = {...error, hint: t("Choose an audio or video file.")}; // the server's hint names a request field
    if (error.name !== "AbortError" && !signal.aborted) {
      at.problem = error.message ? error : {message: String(error), hint: ""};
      if (shown) select(undefined, "transcription"); // an older transcript must not pass for this file's
    }
    drawBox();
  }
}
export async function again(take) {
  const at = S.transcription, model = at.model, there = inCloud(model);
  if (at.opening) return note(t("Cancel microphone startup first."));
  const request = at.retry = {};
  const sound = await soundOf(take).catch(() => null);
  if (at.retry !== request) return; // changed or cleared the selection while reading the recording
  if (at.on !== take.id || at.model !== model || inCloud(model) !== there) { at.retry = null; return; }
  if (!sound) { at.retry = null; return missing(take, t("This sound is no longer in the browser.")); }
  const inputs = take.compared && await inputsOf(take).catch(() => null);
  const files = take.compared ? inputs?.map((blob, i) => new File([blob], take.compared[i].name, {type: blob.type})) ?? split(take, sound) : [new File([sound], take.mic ? "Recording.wav" : take.voice)];
  if (at.retry !== request) return;
  if (at.on !== take.id || at.model !== model || inCloud(model) !== there) { at.retry = null; return; }
  at.retry = null;
  if (!files) return note(t("This sound is no longer in the browser."));
  if (compares(model, there)) return compare(take.compared ? files : [...waiting(), ...files]);
  if (take.compared) return useFiles(files);
  const made = await useFile(files[0], take.mic, there);
  if (made?.lines.length && !take.lines.length) forget(take);
  else if (!made && at.problem) select(take); // the error is about this one, so it stays
}
const forget = take => { drop(take); records("readwrite", (takes, sounds) => { takes.delete(take.id); sounds.delete(take.id); sounds.delete(-take.id); }).catch(() => {}); drawBox(); };

// Words while the microphone is on. Where that does not work, the connection closes and the recording is sent after Stop.
function listen(take, m) {
  const fallback = () => {
    const job = S.transcription.job;
    if (job?.take !== take || job.doing !== "Listening") return;
    job.afterStop = true;
    if (S.kind === "transcription") drawDock();
  };
  let socket;
  try { socket = new WebSocket(location.origin.replace("http", "ws") + "/v1/audio/transcriptions/stream" + (take.threads ? `?threads=${take.threads}` : "")); }
  catch { fallback(); return null; }
  const early = [];
  const whole = saysMore(m), {"timestamp_granularities[]": times = whole ? "segment" : undefined, diarizer, ...rest} = fields(m, take.set);
  const named = diarizer && labelsLive(m);
  if (named) S.transcription.job.named = [];
  const last = new Promise(done => {
    socket.onmessage = ({data}) => {
      const {type, ...reply} = JSON.parse(data);
      try {
        if (whole) reply.segments?.sort((a, b) => a.start - b.start); // they came in the order in which they ended
        if (!hear(take, {type, ...reply})) return;
        if (whole) keepReply(take, reply, new Blob([JSON.stringify(reply)]));
        done(true);
      } catch { socket.close(); }
    };
    socket.onclose = () => { fallback(); done(false); };
  });
  socket.onopen = () => { for (const piece of [JSON.stringify({type: "session.config", session: {model: take.key, ...take.device && {device: take.device}, ...rest, ...named && {diarizer: speakersFrom(m, take)}, ...times && {timestamp_granularities: [times]}}}), ...early]) socket.send(piece); };
  const send = piece => { if (socket.readyState === 1) socket.send(piece); else if (!socket.readyState) early.push(piece); };
  return {send, close: () => socket.close(), async finish(signal) {
    signal.addEventListener("abort", () => socket.close());
    send(JSON.stringify({type: "input_audio.done"}));
    const whole = await last;
    signal.throwIfAborted();
    return whole;
  }};
}
// `heard` gets every tenth of a second, `lost` is called when the microphone is unplugged. Returns what closes it,
// or nothing while it is already open.
let open;
export const micOpen = () => !!open;
// A recording keeps the precision it started with, so the precision may not change while one runs or opens.
// A file that is being transcribed is not a recording: a change then is for the next one.
export const recordingNow = () => { const at = S.transcription; return !!(at.opening || micOpen() || at.job?.doing === "Listening"); };
// The precision was changed: files that waited for its download start with it, as they do when a download ends.
export function precisionChosen() {
  const at = S.transcription;
  if (at.job || more.length || !S.files.length || S.files.cloud || !ready(at.model, false)) return;
  useFiles(S.files);
}
export async function openMic(rate, heard, lost, wanted, signal) {
  if (open) return;
  let mic, ctx;
  const close = () => {
    if (open === close) open = null; // a late permission grant can arrive after another start
    signal?.removeEventListener("abort", close);
    mic?.getTracks().forEach(track => track.stop());
    mic = undefined;
    ctx?.close();
    ctx = undefined;
  };
  open = close;
  signal?.addEventListener("abort", close, {once: true});
  try {
    // Have the processor ready before capture starts, so a slow module load cannot cut off the first words.
    ctx = new AudioContext({sampleRate: rate});
    await ctx.audioWorklet.addModule("/ui/mic.js");
    if (!wanted()) return close();
    let node = new AudioWorkletNode(ctx, "mic");
    mic = await getMicrophone(note, signal);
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
    if (track.readyState === "ended") throw Error(t("The microphone disconnected. Connect it and try again."));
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
    if (signal?.aborted) return;
    throw {message: t("The microphone cannot be used."), hint: microphoneReason(error)};
  }
  return close;
}
export function cancelOpening() {
  S.transcription.opening?.abort();
  S.transcription.opening = null;
}
export async function record() {
  const at = S.transcription, model = at.model, there = inCloud(model), early = [];
  if (at.job || at.opening || micOpen()) return;
  const labels = !there && settingsProblem(S.manifests[at.model]);
  if (labels) { at.problem = labels; return drawDock(); }
  let close, stop, heard = data => early.push(data);
  const stopped = new Promise(done => { stop = done; });
  hush();
  const controller = new AbortController(), {signal} = controller, hash = location.hash;
  // A permission promise can settle before the hashchange event updates S.page.
  const wanted = () => !signal.aborted && !at.job && location.hash === hash && S.page === "transcribe" &&
    S.kind === "transcription" && at.model === model && inCloud(model) === there;
  at.opening = {wanted, abort: () => controller.abort()};
  at.problem = at.retry = null;
  drawBox();
  if (signal.aborted) return;
  // Neither a worklet load nor the browser's permission prompt has to settle.
  const cancelled = new Promise(resolve => signal.addEventListener("abort", () => resolve(), {once: true}));
  try { close = await Promise.race([openMic(RATE, data => heard(data), stop, wanted, signal), cancelled]); }
  catch (error) { if (wanted()) at.problem = error; }
  if (signal.aborted) return;
  at.opening = null;
  if (!close || !wanted()) { close?.(); return drawBox(); }
  const m = S.manifests[at.model], currentLabels = !there && settingsProblem(m);
  if (currentLabels) { close(); at.problem = currentLabels; return drawBox(); }
  const take = fromMicrophone(begin("Recording", "Listening", there), m), {job} = at, parts = [], meter = meterOf(RATE), session = live(m, take) ? listen(take, m) : null;
  job.stop = {abort: stop};
  heard = data => {
    parts.push(Int16Array.from(data, s => Math.max(-1, Math.min(1, s)) * 32767));
    measure(meter, data);
    session?.send(data);
    const elapsed = clock(meter.count / RATE);
    if ($("#transcribe-time").textContent !== elapsed) $("#transcribe-time").textContent = elapsed;
    $("#meter path")?.setAttribute("d", path(meter.heights.slice(-100)));
  };
  early.forEach(heard);
  await stopped;
  heard = () => {};
  close();
  Object.assign(job, {stop: new AbortController(), doing: "Finishing", began: performance.now()});
  take.seconds = meter.count / RATE;
  take.bars = squeeze(meter.heights);
  take.format = "wav";
  drawBox();
  const sound = wav(parts, meter.count * 2);
  // Paragraph breaks are decided over the whole recording: the live words have none, and turns that `vad` cuts are
  // each formatted alone. A `vad` that the person set stays.
  const paragraphs = !take.cloud && take.set.paragraphs;
  if (paragraphs && S.values[m.id]?.vad === undefined) {
    const {vad, vad_threshold, ...set} = take.set;
    take.set = set;
  }
  if (!take.cloud && take.set.similarity) { // one of the recordings to compare
    at.job = null;
    drop(take);
    return useFiles([new File([sound], `recording-${waiting().length + 1}.wav`)]);
  }
  try {
    if (job.nameless) {
      // What kept the speakers away may still do so, and then the words stay as they came.
      const words = await session.finish(job.stop.signal);
      try { await post(take, sound, "sound.wav"); }
      catch (error) {
        if (!words || job.stop.signal.aborted) throw error;
        note(t("Speaker labels are unavailable on this device."));
      }
    }
    // Speakers are told apart best in the whole recording, so what was shown so far is a draft. The processor needs
    // too long to hear it all again for the turns alone.
    else if (paragraphs || take.set.diarizer || saysMore(m) && onCard(m.id)) { session?.close(); job.queued = false; await post(take, sound, "sound.wav"); }
    else if (!(await session?.finish(job.stop.signal))) { take.text = ""; await post(take, sound, "sound.wav"); }
    await end(take, sound);
  } catch (error) { await end(take, sound, error); } // a recording is never thrown away
}

// What is on the screen
export function drawRecorder(m, loading) {
  const reason = !inCloud(m.id) && settingsProblem(m);
  const {job, opening} = S.transcription, busy = job?.doing === "Listening", {available, needs_conversion} = precisionOf(m.id);
  // The button is cached by its markup, so a device change must be part of that render.
  const switching = S.deviceChange?.id === m.id, enabled = !job && !loading && !reason && !switching && ready(m.id);
  // The catalog says who writes while a person speaks, "now", or after each pause, "partial". The second needs the server
  // to look for pauses.
  const pauses = m.features.live_microphone === "partial";
  const shows = live(m, {cloud: inCloud(m.id), translate: S.values[m.id]?.translate}) && !(pauses && S.values[m.id]?.vad === false);
  const button = $("#mic-action");
  const label = opening ? t("Cancel microphone startup") : busy ? t("Stop") : shows ? t("Start live transcription") : t("Record");
  const action = opening ? "cancel-record" : busy ? "stop" : "record";
  const html = `<button type="button" ${opening || busy || enabled ? 'id="go"' : "disabled"} data-act="${action}" aria-label="${esc(label)}" title="${esc(label)}" aria-describedby="mic-help">${opening ? t("Cancel") : icon(action)}</button>`;
  if (button.drawn !== html || !button.firstChild) button.innerHTML = button.drawn = html;
  const about = job?.queued ? t("The model is busy. Your words appear as soon as it is free.")
    : busy && (job.nameless || job.voices && noMoreNames(job.take, job.voices));
  $("#mic-title").textContent = opening ? t("Starting microphone…") : busy ? t("Listening") : shows ? t("Live microphone") : t("Record audio");
  $("#mic-help").textContent = opening ? t("Allow access if asked. Wait for Listening before you speak.") :
    busy ? job.afterStop ? t("Live text is unavailable. Keep speaking, then click Stop to transcribe.") : (about ? about + " " : "") + (shows && pauses && !job.queued ? t("Words appear after each pause, or every 10 to 20 seconds without one. Click Stop to finish.") : t("Click Stop to finish.")) : job ? job.doing === "Finishing" ? about || t("Finishing transcript…") : t("Transcribing audio…") : reason ? reason.message
    : switching ? t("Updating the device…") : !enabled ? available && !needs_conversion ? t("You can record when the model is downloaded.") : t("Choose a ready model to record.") :
    shows ? saysMore(m) ? t("Click the mic to see who is speaking.") : (pauses ? t("Click the mic to see words after each pause, or every 10 to 20 seconds without one.") : t("Click the mic to see words as you speak.")) + (params(m).diarizer ? " " + labelsWhen(m) : "") : t("Click the mic to record. Transcription starts when you stop.");
  if (!busy) { $("#transcribe-time").textContent = "0:00"; $("#meter path").removeAttribute("d"); }
}
export const drawDrop = () => {
  const {job, opening} = S.transcription, busy = !!opening || job?.doing === "Listening", [first] = S.files;
  const clear = $("#clear-transcript"); // a previous transcript may stay open through a batch
  if (clear) clear.disabled = !!job || !!opening;
  const says = S.files.length > 1
    ? S.files.cloud ? t("{0} files start when Cloud is ready.", S.files.length) : t("{0} files start when the model is here.", S.files.length)
    : first ? S.files.cloud ? t("{0} starts when Cloud is ready.", first.name) : t("{0} starts when the model is here.", first.name)
    : more.length > 1 ? t("{0} more wait their turn.", more.length) : more.length ? t("1 more waits its turn.")
    : waiting().length === 1 ? t("Choose a recording to compare with {0}", waiting()[0].name) : compares(S.transcription.model) ? t("Drop two or more recordings to compare")
    : t("Drop audio or video here");
  const el = $("#drop-file");
  el.hidden = busy;
  const html = `<span>${esc(says)}</span>${job ? "" : `<b>${t("Choose files")}</b>`}<input type="file" id="file" accept="audio/*,video/*" multiple ${job ? "disabled" : ""}>`;
  // An unchanged box is left alone, so a file chooser that is open stays tied to its input.
  if (el.drawn !== html) el.innerHTML = el.drawn = html;
  const wait = busy || job || S.files.length ? [] : waiting(), chips = $("#held");
  chips.hidden = !wait.length;
  const list = wait.map(({name}, i) => `<button type="button" class="chip" data-unhold="${i}" aria-label="${esc(t("Remove {0}", name))}" title="${t("Remove")}"><span>${esc(name)}</span>${icon("close")}</button>`).join("")
    + (wait.length > 1 ? `<button type="button" class="chip" data-act="compare">${t("Retry")}</button>` : "");
  if (chips.drawn !== list) chips.innerHTML = chips.drawn = list;
  const choice = $("#transcribe-microphone");
  choice.hidden = busy;
  if (!choice.firstElementChild) choice.innerHTML = microphoneChoice();
};
// Keep the recording's stored name and the user's own filenames and first words unchanged.
function title(take) {
  const listening = S.transcription.job?.take === take && S.transcription.job.doing === "Listening";
  if (listening) return t("Recording");
  return take.mic && take.voice === "Recording" && (!take.done || !take.text || take.whole) ? t("Audio recording") : take.voice;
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
  const copyDraft = $("#copy-draft", paper);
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
    if (copyDraft) copyDraft.disabled = bar.hidden;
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

// The visible badges use generated content. The text nodes stay exactly the words the user can search and copy.
const badge = (type, label, tip) => `<span class="asr-mark ${type}" role="img" aria-label="${esc(label)}" data-tip="${esc(tip)}"></span>`;
const toneColor = emotion => /^(Happ|Amusement|Excitement|Tenderness)/.test(emotion) ? "warm" :
  /^(Sad|Ang|Frustration|Fear|Disgust|Contempt|Annoyed)/.test(emotion) ? "tense" :
  /^(Surpris|Embarrassment|Anxiety)/.test(emotion) ? "alert" : "plain";
function expression(text, annotations) {
  if (!Array.isArray(annotations)) return esc(text);
  let html = "", events = "", offset = 0, previous = "", open = ""; // `open`: the tone of the underline that is not closed yet
  const shut = () => { if (open) html += "</span>"; open = ""; };
  for (const entry of annotations) {
    const event = entry?.["nv-event"];
    if (typeof event === "string" && event) {
      const pause = event.startsWith("pause_");
      const name = (pause ? event.slice(6) + " pause" : event).replaceAll("_", " ");
      events += badge(pause ? "asr-pause" : "asr-event", t(name[0].toUpperCase() + name.slice(1)), pause ? t("Pause markers show breaks in speech.") : t("Labels mark sounds heard in the recording."));
      continue;
    }
    const word = entry?.word;
    if (typeof word !== "string" || !word) continue;
    const at = text.indexOf(word, offset);
    if (at < 0) return esc(text); // a partial snapshot whose markers do not fit its text
    const gap = esc(text.slice(offset, at)) + events;
    events = "";
    const labels = [entry.emotion, entry.delivery].filter(name => typeof name === "string" && name && name !== "Neutral");
    const tone = labels.map(name => t(name)).join(" · ");
    const color = tone && toneColor(entry.emotion);
    if (tone !== open || gap.includes("asr-mark")) shut(); // a pause or a new tone ends the underline
    html += gap;
    if (tone && previous !== tone) html += badge("asr-tone asr-" + color, tone, t("Labels describe the tone of the words that follow."));
    previous = tone;
    const level = [1, 2, 3].includes(entry.emphasis) ? entry.emphasis : 0;
    const spoken = level ? `<strong>${esc(word)}</strong><sup class="asr-mark" role="img" aria-label="${esc(t("Emphasis level {0} of 3", level))}" data-tip="${esc(t("Numbers show emphasis from 1 (light) to 3 (strong)."))}" data-level="${level}"></sup>` : esc(word);
    if (tone && !open) html += `<span class="asr-styled asr-${color}">`;
    open = tone;
    html += spoken;
    offset = at + word.length;
  }
  shut();
  return html + esc(text.slice(offset)) + events;
}

// What a badge means: on hover and on a tap. The markers are no Tab stops, a long transcript has hundreds: "What do the markers mean?" has the same text.
function explain(badge) {
  const box = $("#asr-tip");
  $("[aria-describedby=asr-tip]")?.removeAttribute("aria-describedby");
  if (!badge) return box.hidePopover();
  box.textContent = badge.dataset.tip;
  badge.setAttribute("aria-describedby", "asr-tip");
  box.showPopover();
  const at = badge.getBoundingClientRect(), under = at.bottom + 6;
  box.style.left = `${Math.max(8, Math.min(at.left, document.documentElement.clientWidth - box.offsetWidth - 8))}px`;
  box.style.top = `${under + box.offsetHeight < innerHeight ? under : at.top - box.offsetHeight - 6}px`;
}
const badgeAt = event => event.target.closest?.("[data-tip]");
for (const type of ["pointerover", "focusin"]) document.addEventListener(type, event => { const badge = badgeAt(event); if (badge) explain(badge); });
document.addEventListener("focusout", event => { if (badgeAt(event)) explain(); });
document.addEventListener("pointerout", event => { if (event.pointerType === "mouse" && badgeAt(event) && badgeAt(event) !== document.activeElement) explain(); });
document.addEventListener("pointerdown", event => { if (!badgeAt(event) && $("[aria-describedby=asr-tip]")) explain(); });
document.addEventListener("keydown", event => { if (event.key === "Escape" && $("[aria-describedby=asr-tip]")) explain(); });
document.addEventListener("scroll", () => { const badge = $("[aria-describedby=asr-tip]"); if (badge) explain(badge); }, true);

let expressive = true;
function markerTools() {
  const explain = t("What do the markers mean?");
  return `<div class="asr-tools"><div class="paper-view" role="group" aria-label="${esc(t("Transcript markers"))}">
    <button type="button" aria-pressed="${expressive}" data-expressive="true">${t("Emotion-aware")}</button>
    <button type="button" aria-pressed="${!expressive}" data-expressive="false">${t("Clean text")}</button></div>
    <details><summary aria-label="${esc(explain)}" title="${esc(explain)}">${icon("info")}<span>${explain}</span></summary><p>${t("Labels describe the tone of the words that follow. Labels mark sounds heard in the recording. Pause markers show breaks in speech. Numbers show emphasis from 1 (light) to 3 (strong).")}</p></details></div>`;
}

const hasMarkers = take => take.lines.some(line => !line.words && line.word_level_annotations?.length);
// Copy takes what is on the screen: the markers in the emotion-aware view, the words alone otherwise.
export const copyText = take => (expressive && S.editing !== take.id && hasMarkers(take) ? FILES.markers : FILES.txt)(take).slice(0, -1);

function paperLine(line, i, timed, edit) {
  const time = timed ? `<button type="button" data-at="${line.start}" aria-label="${esc(t("Play from {0}", clock(line.start)))}">${clock(line.start)}</button>` : "";
  const text = edit ? esc(line.text) : line.words ? line.words.map(([start, , word]) => `<span data-at="${start}">${esc(word.trimEnd())}</span>${/\s$/.test(word) ? " " : ""}`).join("") : expression(line.text, line.word_level_annotations);
  const spoken = `<p data-line="${i}" dir="auto" ${edit ? `contenteditable="plaintext-only" role="textbox" aria-label="${esc(t("Line {0}", i + 1))}"` : timed ? `data-at="${line.start}"` : ""}>${text}</p>`;
  const content = line.speaker ? `<div><b class="speaker-label" data-tone="${letters(String(line.speaker)) % TONES}" dir="auto">${esc(line.speaker)}</b>${spoken}</div>` : spoken;
  const breakClass = line.para ? ' class="para"' : line.lineBreak ? ' class="line-break"' : "";
  return `<li${breakClass}>${time}${content}</li>`;
}
// Both views share the same lines, so a search match and the playing word survive a change of view.
let reading = false;
function paperHeading(take, timed, edit) {
  const info = [], speakers = new Set(), accents = new Set();
  for (const line of take.lines) {
    if (line.speaker && !take.compared) speakers.add(line.speaker);
    if (line.accent) accents.add(line.accent);
  }
  const accent = accents.size ? `<span class="asr-accent" tabindex="0" data-tip="${esc(t("The accent heard in the recording."))}">${esc(t("Accent · {0}", [...accents].join(", ").replaceAll("-", " ").replace(/\b[a-z]/g, c => c.toUpperCase())))}</span>` : "";
  if (take.seconds) info.push(clock(take.seconds));
  if (timed) info.push(take.lines.length === 1 ? t("1 segment") : t("{0} segments", take.lines.length));
  if (speakers.size) info.push(noMoreNames(take, speakers) || (speakers.size === 1 ? t("1 speaker") : t("{0} speakers", speakers.size)));
  const tools = !take.done ? `<button type="button" id="copy-draft" class="chip" disabled>${icon("copy")}${t("Copy draft")}</button>`
    : timed && !edit && !take.failed && !take.byWord ? `<div class="paper-view" role="group" aria-label="${esc(t("Transcript view"))}">
        <button type="button" aria-pressed="${!reading}" data-reading="false">${t("Timeline")}</button>
        <button type="button" aria-pressed="${reading}" data-reading="true">${t("Text")}</button></div>` : "";
  const clear = take.done && !edit ? `<button type="button" class="chip" id="clear-transcript" data-tool="clear-transcript" aria-label="${esc(t("Clear transcript from view"))}" title="${esc(t("Clear this view and keep the transcript in history"))}" ${S.transcription.job || S.transcription.opening ? "disabled" : ""}>${t("Clear")}</button>` : "";
  return `<div class="paper-heading"><div><h2>${!take.done ? t("Draft transcript") : edit ? t("Editing transcript") : take.compared ? t("Speaker comparison") : take.numbers?.embedding ? t("Speaker embedding") : t("Transcript")}</h2>
    <small>${info.join(" · ")}</small>${accent}<p dir="auto">${esc(title(take))}</p></div>${tools}${clear}</div>`;
}
export function drawPaper() {
  const take = current(), el = $("#paper"), timed = take?.lines[0]?.start !== undefined, edit = S.editing === take?.id;
  const previous = el.transcript === take?.id ? paperFind : undefined;
  const focused = document.activeElement, focusId = previous?.bar.contains(focused) ? focused.id : undefined;
  const selection = previous && focused === previous.input ? [focused.selectionStart, focused.selectionEnd, focused.selectionDirection] : null;
  if (el.transcript !== take?.id) {
    reading = false;
    el.scrollTop = 0;
  } else if (take?.done && $("#draft", el) && el.scrollHeight - el.scrollTop - el.clientHeight < 80) el.scrollTop = 0; // a draft is followed at its end, and what comes of it is read from the start
  el.transcript = take?.id;
  marked = [];
  paperFind = undefined;
  $("#asr-tip")?.hidePopover?.(); // its badge is drawn anew
  if (!take) {
    el.innerHTML = `<div class="paper-heading"><h2>${t("Transcript")}</h2></div>
      <div class="paper-empty">${icon("speech")}<b>${t("Your transcript will appear here")}</b><p>${t("Record or choose a file to get started.")}</p></div>`;
    return;
  }
  el.dataset.tone = take.tone;
  const searchable = !edit && !take.failed && !take.compared && (!take.done || take.lines.some(line => line.text.trim()));
  const find = searchable ? `<div id="transcript-find" role="search" aria-label="${esc(t("Transcript"))}" hidden><input type="search" id="find-transcript" aria-label="${esc(t("Find in transcript"))}" placeholder="${esc(t("Find in transcript"))}"><output aria-live="polite"></output><button type="button" class="chip" id="find-previous" aria-label="${esc(t("Previous match"))}">${t("Previous")}</button><button type="button" class="chip" id="find-next" aria-label="${esc(t("Next match"))}">${t("Next")}</button></div>` : "";
  const markers = take.done && !take.failed && !edit && hasMarkers(take);
  el.innerHTML = paperHeading(take, timed, edit) + (markers ? markerTools() : "") + find + (!take.done ? `<p id="draft" dir="auto">${esc(take.text)}</p><p id="status" role="status"></p>`
    : take.failed ? `${problem(take.failed)}<button type="button" class="chip" data-tool="again">${icon("again")}${t("Transcribe again")}</button>`
    : take.numbers?.embedding ? `<p dir="auto">${esc(aboutNumbers(take.numbers))}</p>`
    : !take.lines.length ? `<p>${t("No speech was found in this recording.")}</p>`
    : (take.compared ? `<p dir="auto">${esc(t("Each recording is compared with the first, {0}. The closer a score is to 1, the more alike the voices.", take.compared[0].name))}</p>${take.compared.some(({length}) => !length) ? `<p>${t("The audio preview does not include every recording.")}</p>` : ""}` : take.numbers ? `<p dir="auto">${esc(aboutNumbers(take.numbers))}</p>` : "") + `<ol class="${timed ? "timed" : ""}${take.lines.some(line => line.para) ? " paragraphs" : ""}${reading && !edit ? " reading" : ""}${markers && expressive ? " expressive" : ""}">${take.lines.map((line, i) => paperLine(line, i, timed, edit)).join("")}</ol>`);
  $("#copy-draft", el)?.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("#draft", el).textContent); note(t("Draft copied.")); }
    catch { note(t("The browser did not allow copying.")); }
  });
  const views = el.querySelectorAll("[data-reading]");
  for (const button of views) button.addEventListener("click", () => {
    reading = button.dataset.reading === "true";
    $("ol", el).classList.toggle("reading", reading);
    for (const view of views) view.setAttribute("aria-pressed", String(view === button));
  });
  const styles = el.querySelectorAll("[data-expressive]");
  for (const button of styles) button.addEventListener("click", () => {
    expressive = button.dataset.expressive === "true";
    $("ol", el).classList.toggle("expressive", expressive);
    for (const style of styles) style.setAttribute("aria-pressed", String(style === button));
  });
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
const saving = new WeakMap();
export function correct(el) {
  const take = current(), line = take.lines[el.dataset.line];
  line.text = el.textContent.replace(/\s+/g, " ").trim(); // an empty line would end a subtitle
  delete line.words; // their times belong to the old text
  delete line.word_level_annotations;
  delete line.enrich_text; // the accent is the speaker's, so it stays
  take.text = take.lines.map(l => l.text).filter(Boolean).join(/\s/.test(take.text) ? " " : ""); // Chinese and Japanese have no spaces
  clearTimeout(saving.get(take));
  saving.set(take, setTimeout(() => {
    saving.delete(take);
    if (S.takes.includes(take)) amend(take, {lines: take.lines, text: take.text});
  }, 400));
}

// Copies for other programs
const stamp = (seconds, point) => new Date(Math.round(seconds * 1000)).toISOString().slice(11, 23).replace(".", point);
export const transcriptLine = line => line.speaker ? `${line.speaker}: ${line.text}` : line.text;
const hasTimes = take => take.lines[0]?.start !== undefined;
// What Save offers of a transcript: the formats that the model's catalog entry lists, where it has their times and
// speakers. Speaker labels add RTTM, as for `multimodal run`.
function formatsOf(take) {
  const formats = S.manifests[take.model]?.outputs.formats ?? ["txt", "json", "srt", "vtt"]; // the model can be gone
  const has = {txt: take.lines.length, srt: hasTimes(take), vtt: hasTimes(take), rttm: hasTimes(take), json: take.whole || take.lines.length};
  return Object.keys(has).filter(kind => has[kind] && (formats.includes(kind) || kind === "json" && formats.includes("verbose_json") ||
    kind === "rttm" && take.lines.some(line => line.speaker)));
}
const oneWord = text => text.replace(/[\s\x00-\x1f]/g, "_");
export const FILES = {
  // Who spoke when, as `multimodal run ... -o x.rttm` writes it. A speaker model's lines are the names themselves.
  rttm: take => take.lines.filter(line => line.speaker || !take.set?.diarizer).map(line =>
    `SPEAKER ${oneWord(take.mic ? "recording" : take.voice.replace(/\.[^.]*$/, "")) || "audio"} 1 ${line.start.toFixed(3)} ${(line.end - line.start).toFixed(3)} <NA> <NA> ${oneWord(line.speaker || line.text)} <NA> <NA>\n`).join(""),
  txt: take => (take.byWord ? take.text : take.lines.map((line, i) => (i && line.para ? "\n" : "") + transcriptLine(line)).join("\n")) + "\n",
  markers: take => take.lines.map(line => transcriptLine({...line, text: line.enrich_text || line.text})).join("\n") + "\n",
  srt: take => take.lines.map((line, i) => `${i + 1}\n${stamp(line.start, ",")} --> ${stamp(line.end, ",")}\n${transcriptLine(line)}\n`).join("\n"),
  vtt: take => "WEBVTT\n\n" + take.lines.map(line => `${stamp(line.start, ".")} --> ${stamp(line.end, ".")}\n${transcriptLine(line).replace(/&/g, "&amp;").replace(/</g, "&lt;")}\n`).join("\n"),
  json: take => JSON.stringify({text: take.text, ...take.language && {language: take.language}, ...hasTimes(take) && {
    segments: take.lines.map(({words, para, lineBreak, ...line}) => ({...line, ...words && {words: words.map(([start, end, word]) => ({start, end, word: word.trim()}))}}))}}, null, 1) + "\n",
};
export function saveMenu() {
  const take = current(), markers = take.lines.some(line => line.enrich_text);
  const name = {txt: markers ? t("Clean text") : t("Text"), srt: t("Subtitles"), vtt: t("Subtitles for the web"), rttm: t("Who spoke when"),
    json: take.whole ? t("Everything the model returned") : !hasTimes(take) ? t("Everything") : markers ? t("Everything, with times and markers") : t("Everything, with times")};
  const files = formatsOf(take).map(kind => [kind, name[kind]]);
  if (markers) files.splice(1, 0, ["markers", t("Text with emotion markers"), "txt"]);
  files.push(["sound", t("The sound"), take.format]);
  return files.map(([kind, name, format = kind]) => `<button type="button" data-save="${kind}"><b>${name}</b><small>${esc(format.toUpperCase())}</small></button>`).join("");
}
export async function save(take, kind) {
  const sound = kind === "sound" ? await soundOf(take).catch(() => null) : kind === "json" && take.whole ? await replyOf(take).catch(() => null) : new Blob([FILES[kind](take)], {type: "text/plain"});
  if (!sound) return missing(take, kind === "sound" ? t("This sound is no longer in the browser.") : t("This result is no longer stored in the browser."));
  const name = take.voice.replace(/\.[^.]*$/, "");
  if (kind === "markers") return download(sound, name + "-markers", "txt");
  download(sound, name, kind === "sound" ? take.format : kind);
}
export function transcriptCommand(take, m, view) {
  // Without a line, as in a recording where nobody speaks, the times are the ones that were asked for.
  const timed = take.lines.length ? take.lines[0].start !== undefined
    : m.outputs?.default === "srt" || Boolean(take.set.diarization) || (take.set.timestamps ?? "none") !== "none";
  const file = take.mic ? "recording.wav" : take.voice;
  const set = {...take.set, ...timed && take.set.timestamps === "word" && !take.set.align_text && {timestamps: "segment"}, ...take.set.diarizer && {diarizer: speakersFrom(m, take)}}; // word times would put one word in each subtitle, but a given text is aligned word by word
  const files = take.compared?.map(({name}) => name) ?? [file];
  if (view === "Command") return ["multimodal run", take.key, ...(take.compared ? (_, options) => [...files.map(name => `--in audio=${quote(name)}`), ...options] : said)(file, [...sentDevice(take).device ? [`--device ${take.device}`] : [], ...take.threads ? [`--threads ${take.threads}`] : [], ...take.translate ? ["--task translate"] : [], ...Object.entries(set).map(([name, v]) => m.params[name]?.flag ? `${m.params[name].flag} ${quote(v)}` : `--set ${name}=${quote(v)}`), "-o", take.compared ? "scores.json" : take.numbers ? "speakers.verbose_json" : "transcript." + (take.set.align_text ? "verbose_json" : timed ? "srt" : "txt")])].join(" ");
  // curl reads "," and ";" in a file name as its own syntax, unless the name is quoted. --form-string takes a value as it is.
  const upload = file => `-F ${quote(/[,;"]/.test(file) ? `file=@"${file.replace(/["\\]/g, "\\$&")}"` : `file=@${file}`)}`;
  return [`${curl()} ${location.origin}/v1/audio/${take.translate ? "translations" : "transcriptions"}`, `-F model=${quote(take.key)}`, ...sentDevice(take).device ? [`-F device=${take.device}`] : [], ...take.threads ? [`-F threads=${take.threads}`] : [], ...files.map(upload), ...form(m, take).map(([name, v]) => `--form-string ${quote(`${name}=${v}`)}`), `-F response_format=${timed || !take.compared && saysMore(m) ? "verbose_json" : "json"}`].join(" ");
}
