// The Music screen: a description and lyrics in, a song out. Songs share the speech screen's history and player.
import {t} from "./i18n.js";
import {$, S, TONES, addTake, api, clock, curlJson, drawDock, drawPlayer, drawSettings, drawTake, drop, esc, eventsOf, fields, isCold, jsonText, keep, keyOf, letters, measure, meterOf, note, params, placed, play, quote, said, select, sentDevice, squeeze, value, windows} from "./app.js";

// Ten minutes of sound are over 100 MB. Uint8Array.from would first make an array of every byte, which ends the tab.
function bytesOf(base64) {
  const text = atob(base64), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}
const chance = () => Math.floor(Math.random() * 2 ** 31);
// The denoising steps of a custom noise schedule, as the engine counts them: without the zeros at its end, at most 20.
export function denoisingSteps({timesteps, steps}) {
  const own = [...timesteps ?? []];
  while (own.length && !Number(own.at(-1))) own.pop();
  return Math.min(own.length, 20) || steps;
}
// The engine counts the audio codes it writes first, five for each second of the song, and then the denoising steps.
export function musicPhase({step, steps}, denoising) {
  if (steps !== denoising) return t("Writing the song, {0}%", Math.floor(step / steps * 100));
  return step < steps ? t("Making the sound, step {0} of {1}", step + 1, steps) : t("Finishing");
}

// `again`: a song from the history, made once more with its words and its seed.
export async function compose(again) {
  const at = S.music, m = S.manifests[at.model], box = $("#text");
  if (!m || at.job) return;
  const text = (again?.text ?? box.value).trim(), lyrics = again?.lyrics ?? $("#lyrics").value;
  if (!text) return box.focus();
  at.problem = null;
  const set = params(m), all = params(m, true);
  // An emptied seed is drawn here, so that the song can be made again.
  const typed = value(m, "seed"), seed = again?.set.seed ?? (typed === "" || Number(typed) < 0 ? chance() : undefined);
  if (seed !== undefined) set.seed = all.seed = seed;
  if (lyrics) set.lyrics = all.lyrics = lyrics;
  const take = {
    kind: "music", id: Math.max(Date.now(), (S.takes.at(-1)?.id ?? 0) + 1), tone: letters(m.id) % TONES, text, lyrics,
    key: keyOf(m.id), model: m.id, ...placed(m, set, false), values: {...S.values[m.id]}, voice: "", format: "wav", rate: 48000,
    seconds: 0, bars: [], done: false,
  };
  const job = at.job = {stop: new AbortController(), began: performance.now(), take, doing: t("Making music")};
  S.takes.push(take);
  addTake(take);
  drawDock();
  isCold(job);
  try {
    const response = await api("/v1/generate", {body: {model: take.key, ...sentDevice(take), prompt: text, params: {...all, stream: true}}, signal: job.stop.signal});
    let last;
    for await (const event of eventsOf(response)) {
      if (event.error) throw event.error;
      if (!event.steps) { last = event; continue; }
      job.cold = false;
      job.doing = musicPhase(event, denoisingSteps(all));
    }
    job.stop.signal.throwIfAborted();
    if (!last?.b64_json) throw {message: t("The model returned no sound."), hint: t("Try again.")};
    const sound = new Blob([bytesOf(last.b64_json)], {type: "audio/wav"});
    // What the model wrote for this song, or was given.
    const {caption, bpm, keyscale, timesignature, duration, vocal_language, seed: used, audio_codes} = last.effective ?? {};
    take.made = {caption, bpm, keyscale, timesignature, duration, vocal_language, seed: used, audio_codes};
    try {
      const heard = await new OfflineAudioContext(1, 1, take.rate).decodeAudioData(await sound.arrayBuffer());
      const meter = meterOf(heard.sampleRate, 50);
      measure(meter, heard.getChannelData(0));
      take.seconds = heard.duration;
      take.bars = squeeze(meter.heights);
    } catch { take.seconds = duration ?? 0; take.bars = [0]; } // a browser that cannot open it can still save it
    take.took = performance.now() - job.began;
    take.done = true;
    await keep(take, sound);
    if (S.page === "music") { select(take); play(take); }
  } catch (error) {
    drop(take);
    if (!job.stop.signal.aborted && error.name !== "AbortError") at.problem = error.message ? error : {message: String(error), hint: ""};
  } finally {
    at.job = null;
    drawDock();
    if (take.done) { drawTake(take); if (S.on === take.id) drawPlayer(); }
  }
}

// The request of a song, for a terminal or a program.
export function musicCommand(take, m, view) {
  const {device, offload, threads} = sentDevice(take);
  // A command line on Windows cannot hold the lines of lyrics, and the song depends on them: the request is shown.
  if (view === "Command" && !(windows() && /\n/.test(take.set.lyrics ?? ""))) {
    const options = Object.entries(take.set).map(([name, v]) => {
      const text = quote(Array.isArray(v) ? jsonText(v) : String(v));
      return m.params[name]?.flag ? `${m.params[name].flag} ${text}` : `--set ${name}=${text}`;
    });
    return ["multimodal run", take.key, ...said(take.text, [...options, ...device ? [`--device ${device}`] : [], ...offload ? [`--offload ${offload}`] : [], ...threads ? [`--threads ${threads}`] : [], "-o", "song.wav"])].join(" ");
  }
  const body = {model: take.key, ...sentDevice(take), prompt: take.text, ...fields(m, take.set)};
  // The reply holds the sound as text. Windows has no jq: the whole reply is saved there.
  return curlJson("/v1/audio/music", body) + (windows() ? " -o song.json" : " | jq -er .audio_b64 | base64 -d > song.wav");
}

// What is known of the open song, beside its player.
export function drawSong(take) {
  const el = $("#song"), song = take?.done ? take.made : null;
  el.hidden = S.kind !== "music" || !song;
  if (el.hidden) return el.replaceChildren();
  const facts = [[t("Length"), song.duration && clock(song.duration)], [t("Tempo (BPM)"), song.bpm], [t("Key"), song.keyscale],
    [t("Time signature"), song.timesignature], [t("Lyrics language"), song.vocal_language !== "unknown" && song.vocal_language], [t("Seed"), song.seed]];
  const words = (name, text) => text ? `<h3>${name}</h3><p dir="auto">${esc(text)}</p>` : "";
  el.innerHTML = `<h2>${t("About this song")}</h2><dl>${facts.filter(([, fact]) => fact || fact === 0).map(([name, fact]) => `<div><dt>${name}</dt><dd dir="auto">${esc(fact)}</dd></div>`).join("")}</dl>`
    + words(t("Description the model used"), song.caption !== take.text && song.caption) + words(t("Lyrics"), take.lyrics)
    + (song.audio_codes?.length ? `<div class="chips"><button type="button" class="chip" data-act="use-codes">${t("Use its audio codes")}</button><button type="button" class="chip" data-act="copy-codes">${t("Copy audio codes")}</button></div>` : "");
}
// As the publisher writes them, which is what the setting takes.
const codesText = codes => codes.map(code => `<|audio_code_${code}|>`).join("");
export function useCodes(take) {
  (S.values[take.model] ??= {}).audio_codes = codesText(take.made.audio_codes);
  drawSettings();
  $("#music-options").open = true;
  $("#f-audio_codes")?.focus();
  note(t("These audio codes are used until you clear the field."));
}
export const copyCodes = take => navigator.clipboard.writeText(codesText(take.made.audio_codes)).then(() => note(t("Copied.")), () => note(t("The browser did not allow copying.")));
