// Runs in the window beside the server's page and notes what the person does there, for the app's usage statistics,
// and the page's last error, for "Report a problem". Other programs' requests to the same server never pass through
// here. The app takes the list every two seconds. Of what a request holds, only sizes and the feature used are noted.
(() => {
  if (location.hostname !== "127.0.0.1") return; // the app's own pages
  const made = [], asked = new Set(), manifests = {};
  window.multimodalMade = () => made.splice(0);
  const note = (path, model, status, ms, size) => made.push({path, model, status, ms, ...size});
  // Of an error only the HTTP status and its code: a message can name what the request named, such as a voice.
  const failed = (code, status) => made.push({error: {code, status}});
  const named = body => {
    try { return body instanceof FormData ? body.get("model") : JSON.parse(body).model; } catch { return null; }
  };
  const idOf = model => String(model ?? "").split(":")[0];
  const tenths = number => number > 0 ? Math.round(number * 10) / 10 : undefined;

  // Seconds of sound, from the file's header as the browser reads it.
  const header = blob => new Promise(done => {
    const audio = new Audio(), url = URL.createObjectURL(blob);
    const end = () => { URL.revokeObjectURL(url); done(Number.isFinite(audio.duration) ? tenths(audio.duration) : undefined); };
    audio.onloadedmetadata = audio.onerror = end;
    setTimeout(end, 3000);
    audio.src = url;
  });
  // WebKitGTK gives no length for an mp3, so the sound is then decoded, which takes much memory.
  // shortcut: a file over 5 MB with no length in its header goes uncounted.
  const length = async blob => {
    const seconds = await header(blob);
    if (seconds || blob.size > 5e6) return seconds;
    try {
      return tenths((await new OfflineAudioContext(1, 1, 24000).decodeAudioData(await blob.arrayBuffer())).duration);
    } catch {}
  };

  // Sound to transcribe is a recording or a file: whichever the person did last, use the microphone or choose a file.
  // The prototype is patched: WebKit can drop what is set on navigator.mediaDevices itself.
  let recorded = false;
  const media = window.MediaDevices?.prototype;
  if (media?.getUserMedia) {
    const open = media.getUserMedia;
    media.getUserMedia = function (wanted) { recorded = true; return open.call(this, wanted); };
  }
  for (const type of ["change", "drop"]) addEventListener(type, ({target, dataTransfer}) => {
    if ((target.files ?? dataTransfer?.files)?.length) recorded = false;
  }, true);

  const send = window.fetch.bind(window);
  // For a model's preset voices and sample rate.
  const manifest = id => manifests[id] ??= send("/v1/models/" + encodeURIComponent(id)).then(reply => reply.json()).catch(() => ({}));

  // Numbers and the feature of what the page sends. The text, the files and the voice's name stay here.
  async function sizes(path, body, id) {
    if (body instanceof FormData) {
      const file = body.get("file") ?? body.get("audio_sample"), size = {};
      if (/\/(transcriptions|translations)$/.test(path)) {
        // "voice.wav" is the page reading a voice sample by itself, not a transcription the person asked for.
        if (file?.name !== "voice.wav") size.feature = recorded ? "recording" : "file";
        recorded = false;
      }
      if (file) size.audio_in_s = await length(file);
      return size;
    }
    const {prompt, input, params: set, inputs = {}, ...rest} = JSON.parse(body), params = set ?? rest;
    // A body names its files in `inputs`, by role, or beside its settings, by the API's names.
    const reference = inputs.ref_audio ?? params.reference_audio_b64;
    const text = prompt ?? input, pictures = [inputs.image ?? params.image ?? [], inputs.end_image ?? params.end_image ?? []].flat().length;
    const size = {
      characters: typeof text === "string" ? [...text].length : undefined, images: pictures || undefined,
      width: params.width, height: params.height, video_frames: params.frames ?? params.num_frames,
      steps: params.steps ?? params.num_inference_steps,
    };
    if (reference) size.feature = "cloned_voice";
    else if (params.voice && !(await manifest(id)).params?.voice?.values?.includes(params.voice)) size.feature = "saved_voice";
    const sound = reference ?? inputs.audio;
    if (sound) size.audio_in_s = await length(new Blob([Uint8Array.from(atob(sound), c => c.charCodeAt(0))], {type: "audio/wav"}));
    return size;
  }

  window.fetch = async (input, options) => {
    const {pathname} = new URL(input instanceof Request ? input.url : input, location.href);
    const runs = /^\/v1\/(generate|audio\/|images\/|videos|clips|models\/pull$)/.test(pathname);
    if (options?.method !== "POST" || !runs) return send(input, options);
    const model = named(options.body), began = performance.now(), pull = pathname === "/v1/models/pull";
    if (pull) asked.add(model);
    const sent = send(input, options); // first: reading a large body must not hold the request back
    const size = pull ? null : sizes(pathname, options.body, idOf(model)).catch(() => ({}));
    const response = await sent;
    if (pull) {
      if (response.status !== 202) asked.delete(model); // nothing to download
      if (!response.ok) response.clone().json().then(reply => failed(reply.error?.code, response.status), () => {});
    } else {
      // A second reading of the answer ends when the whole answer is in. It keeps sound, else only the end.
      const type = response.headers.get("content-type") ?? "", copy = response.clone();
      let sound, tail = "";
      const read = type.startsWith("audio/") ? copy.blob().then(blob => { sound = blob; })
        : copy.body?.pipeThrough(new TextDecoderStream()).pipeTo(new WritableStream({write: text => { tail = (tail + text).slice(-4000); }}));
      const end = async () => {
        const ms = Math.round(performance.now() - began);
        // A refused request answers with the error, a stream that breaks ends with it.
        const errors = response.ok ? tail.split("\n").filter(line => line.startsWith("data:") && line.includes('"error"')).map(line => line.slice(5)) : [tail];
        for (const line of errors) try {
          const {error} = JSON.parse(line);
          if (error) failed(error.code, response.status);
        } catch {}
        const out = sound && (type.startsWith("audio/pcm") // bare 16-bit samples
          ? tenths(sound.size / 2 / (await manifest(idOf(model))).outputs?.sample_rate) : await length(sound));
        note(pathname, model, response.status, ms, {...await size, audio_out_s: out});
      };
      Promise.resolve(read).then(end, end);
    }
    return response;
  };

  window.EventSource = class extends EventSource {
    constructor(url, options) {
      super(url, options);
      this.addEventListener("message", ({data}) => {
        const {type, model, state, error} = JSON.parse(data);
        if (type !== "pull" || !["done", "failed", "cancelled"].includes(state)) return;
        // Asked for by name, with the precision or without it.
        const exact = asked.delete(model), plain = asked.delete(model.split(":")[0]);
        if (!exact && !plain) return;
        if (state === "done") made.push({download: model});
        else if (error) failed("download_failed"); // the server gives a download's error no code
      });
    }
  };

  window.WebSocket = class extends WebSocket {
    constructor(url, protocols) {
      super(url, protocols);
      const began = performance.now(), {pathname} = new URL(this.url);
      this.samples = 0;
      this.addEventListener("message", ({data}) => { if (String(data).includes('"transcript.text.done"')) recorded = false; });
      this.addEventListener("open", () => this.addEventListener("close", () => note(pathname, this.model, 101,
        Math.round(performance.now() - began), {feature: "live", audio_in_s: tenths(this.samples / 16000)})));
    }
    send(data) {
      if (typeof data === "string") {
        try { this.model ??= JSON.parse(data).session.model; } catch {} // the first message names it
      } else {
        this.samples += data.byteLength / 4; // the page's pieces are 32-bit samples at 16 kHz
      }
      super.send(data);
    }
  };
})();
