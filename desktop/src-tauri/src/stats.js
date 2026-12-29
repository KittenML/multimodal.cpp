// Runs in the window beside the server's page and notes what the person does there, for the app's usage statistics.
// Other programs' requests to the same server never pass through here. The app takes the list every two seconds.
(() => {
  if (location.hostname !== "127.0.0.1") return; // the app's own loading page
  const made = [], asked = new Set();
  window.multimodalMade = () => made.splice(0);
  const note = (path, model, status, began) => made.push({path, model, status, ms: Math.round(performance.now() - began)});
  const named = body => {
    try { return body instanceof FormData ? body.get("model") : JSON.parse(body).model; } catch { return null; }
  };

  const send = window.fetch.bind(window);
  window.fetch = async (input, options) => {
    const {pathname} = new URL(input instanceof Request ? input.url : input, location.href);
    const runs = /^\/v1\/(generate|audio\/|images\/|videos|clips|models\/pull$)/.test(pathname);
    if (options?.method !== "POST" || !runs) return send(input, options);
    const model = named(options.body), began = performance.now(), pull = pathname === "/v1/models/pull";
    if (pull) asked.add(model);
    const response = await send(input, options);
    if (pull) {
      if (response.status !== 202) asked.delete(model); // nothing to download
    } else {
      // A second reading of the answer, thrown away as it comes, ends when the whole answer is in.
      const end = () => note(pathname, model, response.status, began);
      const copy = response.clone().body;
      if (copy) copy.pipeTo(new WritableStream()).then(end, end); else end();
    }
    return response;
  };

  window.EventSource = class extends EventSource {
    constructor(url, options) {
      super(url, options);
      this.addEventListener("message", ({data}) => {
        const {type, model, state} = JSON.parse(data);
        if (type !== "pull" || !["done", "failed", "cancelled"].includes(state)) return;
        // Asked for by name, with the precision or without it.
        const exact = asked.delete(model), plain = asked.delete(model.split(":")[0]);
        if ((exact || plain) && state === "done") made.push({download: model});
      });
    }
  };

  window.WebSocket = class extends WebSocket {
    constructor(url, protocols) {
      super(url, protocols);
      const began = performance.now(), {pathname} = new URL(this.url);
      this.addEventListener("open", () => this.addEventListener("close", () => note(pathname, this.model, 101, began)));
    }
    send(data) {
      try { this.model ??= JSON.parse(data).session.model; } catch {} // the first message names it
      super.send(data);
    }
  };
})();
