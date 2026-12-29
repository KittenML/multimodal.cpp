// Run by the e2e build in the app's window (e2e.py): answers the notice, then uses the server's page as a user does.
// What it finds goes into the window's title, which that build prints.
(() => {
  if (window.e2e) return;
  window.e2e = true;
  const say = text => { document.title = "E2E " + text; };
  const sleep = ms => new Promise(done => setTimeout(done, ms));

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
    socket.onopen = () => socket.send(JSON.stringify({type: "session.config", session: {model: "xyzzyplugh"}}));
    setTimeout(() => socket.close(), 5000);
    await new Promise(done => socket.addEventListener("close", done));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(sound);
    link.download = "multimodal-e2e.wav";
    link.click();
    await sleep(3000);
    say("done");
  })().catch(error => say("error " + error));
})();
