// Run by the e2e build in the app's window (e2e.py): answers the notice, then uses the server's page as a user does.
// What it finds goes into the window's title, which that build prints.
(() => {
  if (window.e2e) return;
  window.e2e = true;
  const say = text => { document.title = "E2E " + text; };
  const sleep = ms => new Promise(done => setTimeout(done, ms));

  if (location.pathname.endsWith("report.html")) { // Report a problem
    const look = setInterval(async () => {
      const text = document.getElementById("text"), preview = document.getElementById("preview");
      if (!preview.textContent) return;
      clearInterval(look);
      text.value = "E2E: it stopped";
      text.dispatchEvent(new Event("input"));
      say("preview " + encodeURIComponent(preview.textContent));
      await sleep(5000); // e2e.py takes a picture and checks that nothing was sent yet
      document.getElementById("send").click();
      const sent = document.getElementById("sent");
      while (!/^(Sent|It could not)/.test(sent.textContent)) await sleep(200);
      say("report " + sent.textContent);
    }, 200);
    return;
  }

  if (location.pathname.endsWith("update.html")) { // the offer of a newer engine
    const offer = setInterval(async () => {
      if (!document.getElementById("versions")?.textContent) return;
      clearInterval(offer);
      say("offers " + document.getElementById("update").textContent.replace(/\s+/g, " ").trim());
      await sleep(3000); // e2e.py takes a picture
      document.getElementById("now").click();
    }, 200);
    return;
  }
  if (location.pathname.endsWith("dictation.html")) { // where e2e.py turns dictation off
    const look = setInterval(() => {
      const {x, y, width, height} = document.getElementById("on").getBoundingClientRect();
      if (!document.getElementById("how").textContent) return;
      clearInterval(look);
      say(`switch ${Math.round(x + width / 2)} ${Math.round(y + height / 2)}`);
    }, 200);
    return;
  }
  if (/(bar|licences)\.html$/.test(location.pathname)) return;

  if (location.hostname !== "127.0.0.1") { // the app's own loading page
    let shown = "";
    setInterval(() => {
      const retry = document.getElementById("retry").hidden ? "" : ", Try again";
      const text = document.getElementById("status").textContent + retry;
      if (text !== shown) say("shows " + (shown = text));
    }, 1000);
    const look = setInterval(async () => {
      const notice = document.getElementById("notice");
      if (!notice || notice.hidden) return;
      clearInterval(look);
      say("notice");
      await sleep(8000); // e2e.py takes a picture and checks that nothing was sent yet
      document.getElementById("ok").click();
    }, 200);
    return;
  }

  (async () => {
    await sleep(3000);
    const found = {secure: isSecureContext, media: !!navigator.mediaDevices?.getUserMedia, worklet: !!window.AudioWorkletNode};
    try {
      const late = sleep(15000).then(() => { throw Error("no answer in 15 s"); });
      const stream = await Promise.race([navigator.mediaDevices.getUserMedia({audio: true}), late]);
      found.tracks = stream.getAudioTracks().length;
      // As the page records: does sound reach it?
      const context = new AudioContext({sampleRate: 16000});
      await context.audioWorklet.addModule("/ui/mic.js");
      const node = new AudioWorkletNode(context, "mic");
      found.samples = 0;
      node.port.onmessage = ({data}) => { found.samples += data.length; };
      context.createMediaStreamSource(stream).connect(node);
      await sleep(3000);
      stream.getTracks().forEach(track => track.stop());
    } catch (error) { found.microphone = String(error); }
    say("probe " + JSON.stringify(found));
    // This page is the server's: the app's own commands are not for it. Neither call would send anything.
    const commands = {};
    for (const command of ["report_draft", "report_send", "dictation", "dictation_set", "dictation_model", "dictation_download", "dictation_permit", "update"]) {
      commands[command] = await window.__TAURI__.core.invoke(command).then(() => "allowed", String);
    }
    say("commands " + JSON.stringify(commands));
    // Links to anywhere else go to the browser, which the test build only names, and this page stays.
    for (const href of ["https://example.com/new", "https://example.com/same", "mailto:e2e@example.com?subject=It's \"here\"", "http://127.0.0.1:8765/"]) {
      const link = document.body.appendChild(document.createElement("a"));
      Object.assign(link, {href, target: href.endsWith("new") ? "_blank" : "", rel: "noopener noreferrer"});
      link.click();
      link.remove();
      await sleep(1000);
    }

    const model = "kitten-tts-nano-0.8";
    const post = (path, body) => fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    await post("/v1/models/pull", {model});
    while (!(await (await fetch("/v1/models")).json()).data.find(one => one.id === model)?.pulled) await sleep(1000);
    // With the precision, as the page sends it.
    const speech = await post("/v1/audio/speech", {model: model + ":f32", input: "Hello, xyzzyplugh.", voice: "Bella"});
    const sound = await speech.blob();
    say(`speech ${speech.status} ${sound.size} bytes`);
    await post("/v1/audio/speech", {model: "/home/xyzzyplugh/secret.gguf", input: "xyzzyplugh"});
    // The page's other way of asking: live transcription.
    const socket = new WebSocket("ws://" + location.host + "/v1/audio/transcriptions/stream");
    socket.onopen = () => {
      socket.send(JSON.stringify({type: "session.config", session: {model: "xyzzyplugh"}}));
      socket.send(new Float32Array(16000)); // one second, as the page sends it
    };
    setTimeout(() => socket.close(), 5000);
    await new Promise(done => socket.addEventListener("close", done));

    // Sizes and features. A sound of one second, 16 kHz mono:
    const wave = new Uint8Array(32044), head = new DataView(wave.buffer);
    wave.set(new TextEncoder().encode("RIFF....WAVEfmt "));
    wave.set(new TextEncoder().encode("data"), 36);
    for (const [at, value] of [[4, 32036], [16, 16], [20, 0x10001], [24, 16000], [28, 32000], [32, 0x100002], [40, 32000]]) head.setUint32(at, value, true);
    const coded = btoa(Array.from(wave, byte => String.fromCharCode(byte)).join(""));
    const generate = async body => (await post("/v1/generate", body)).blob();
    await generate({model: model + ":f32", prompt: "xyzzyplugh", params: {voice: "Bella", response_format: "pcm"}});
    await generate({model: model + ":f32", prompt: "xyzzyplugh", inputs: {ref_audio: coded}});
    await generate({model: model + ":f32", prompt: "xyzzyplugh", params: {voice: "xyzzyplugh"}});
    await generate({model: "flux-2-klein-4b", prompt: "xyzzyplugh", params: {width: 512, height: 256, steps: 4}, inputs: {image: [coded]}});
    await generate({model: "wan2.2-ti2v-5b", prompt: "xyzzyplugh", params: {width: 512, height: 256, frames: 9, steps: 4}});
    // Transcriptions: of the recording (the microphone was used above), then of a chosen file.
    const transcribe = async () => {
      const form = new FormData();
      form.append("model", "xyzzyplugh");
      form.append("file", new Blob([wave], {type: "audio/wav"}), "xyzzyplugh.wav");
      await (await fetch("/v1/audio/transcriptions", {method: "POST", body: form})).text();
    };
    say("recorder " + String(navigator.mediaDevices?.getUserMedia).slice(0, 60)); // for the log: the app's or the browser's
    await transcribe();
    const picker = document.body.appendChild(document.createElement("input")), chosen = new DataTransfer();
    picker.type = "file";
    chosen.items.add(new File([wave], "xyzzyplugh.wav"));
    picker.files = chosen.files;
    picker.dispatchEvent(new Event("change", {bubbles: true}));
    picker.remove();
    await transcribe();
    // Last, an error whose message names a voice, from saving one a second time: the report must not.
    for (let time = 0; time < 2; time++) {
      const form = new FormData();
      form.append("name", "xyzzyplugh");
      form.append("audio_sample", new Blob([wave]), "xyzzyplugh.wav");
      await (await fetch("/v1/audio/voices", {method: "POST", body: form})).text();
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(sound);
    link.download = "multimodal-e2e.wav";
    link.click();
    const note = () => document.getElementById("note")?.textContent || "";
    for (let tries = 0; tries < 30 && note() !== "Saved to Downloads"; tries++) await sleep(100);
    say("note " + note());
    await sleep(3000);
    say("done");
    // Linux opens the report from the menu itself (e2e.py). Late enough that in the runs which end or lose their
    // server right after "done", this page is gone first.
    if (!navigator.userAgent.includes("Linux")) {
      await sleep(5000);
      say("open report");
    }
  })().catch(error => say("error " + error));
})();
