// The same browser microphone is used for transcripts and voice references.
const key = "microphone";
let selected = "";
try { selected = localStorage.getItem(key) || ""; } catch { /* private window */ }
const get = () => selected;
const put = id => { selected = id; try { localStorage.setItem(key, id); } catch { /* keep it for this tab */ } };
let devices = null, message = "", choosing = false;
const escape = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

export function microphoneChoice() {
  const selected = get(), missing = selected && devices && !devices.some(d => d.deviceId === selected);
  const options = devices && `<label>Microphone <select data-microphone-select><option value="">System default</option>${missing ? `<option value="${escape(selected)}" selected>Previously selected microphone unavailable</option>` : ""}${devices.map((d, i) => `<option value="${escape(d.deviceId)}"${selected === d.deviceId ? " selected" : ""}>${escape(d.label || `Microphone ${i + 1}`)}</option>`).join("")}</select></label>`;
  return `<div class="mic-choice">${options || ""}<button type="button" class="chip" data-microphone-choose ${choosing ? "disabled" : ""}>${devices ? "Refresh microphones" : "Choose microphone"}</button><span role="status">${escape(message || (missing ? "Choose another microphone, or use the system default." : ""))}</span></div>`;
}
function redraw(focus = false) {
  for (const el of document.querySelectorAll(".mic-choice")) el.outerHTML = microphoneChoice();
  if (focus) [...document.querySelectorAll("[data-microphone-select], [data-microphone-choose]")].find(el => el.getClientRects().length)?.focus({preventScroll: true});
}
function reason(error) {
  if (error?.name === "NotAllowedError" || error?.name === "PermissionDeniedError") return "Allow microphone access for this page, then try again.";
  if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") return "No microphone was found. Connect one and try again.";
  return error?.message || "Check microphone access and try again.";
}
document.addEventListener("click", async event => {
  if (!event.target.closest("[data-microphone-choose]") || choosing) return;
  choosing = true; message = ""; redraw();
  let stream;
  try {
    const media = navigator.mediaDevices;
    if (!media?.getUserMedia || !media.enumerateDevices) throw Error("This browser cannot list microphones. You can still try the system default.");
    stream = await media.getUserMedia({audio: true}); // permission is requested only after the button press
    devices = (await media.enumerateDevices()).filter(d => d.kind === "audioinput" && d.deviceId && d.deviceId !== "default" && d.deviceId !== "communications");
    if (!devices.length) message = "No microphones were listed. You can still try the system default.";
  } catch (error) { message = reason(error); }
  finally { stream?.getTracks().forEach(track => track.stop()); choosing = false; redraw(true); }
});
document.addEventListener("change", event => {
  if (!event.target.matches("[data-microphone-select]")) return;
  put(event.target.value); message = ""; redraw(true);
});

export async function getMicrophone(notify) {
  const media = navigator.mediaDevices;
  if (!media?.getUserMedia) throw Error("Microphone access is unavailable. Open this page on localhost or HTTPS in a supported browser.");
  const id = get();
  try {
    const stream = await media.getUserMedia({audio: id ? {deviceId: {exact: id}} : true});
    const actual = stream.getAudioTracks?.()[0]?.getSettings?.()?.deviceId;
    if (id && (actual !== id || media.getSupportedConstraints?.().deviceId === false)) notify("The browser may be using a different microphone. Check your device controls.");
    return stream;
  }
  catch (error) {
    if (!id || !["NotFoundError", "OverconstrainedError", "DevicesNotFoundError", "ConstraintNotSatisfiedError"].includes(error.name)) throw error;
    const stream = await media.getUserMedia({audio: true});
    notify("The selected microphone is unavailable. Using the system default.");
    return stream;
  }
}
export {reason as microphoneReason};
