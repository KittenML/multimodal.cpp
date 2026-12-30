const {invoke} = window.__TAURI__.core;
const $ = id => document.getElementById(id);
let now, choosing = false;

const NAMES = {Control: "Ctrl", Super: /Mac/.test(navigator.platform) ? "Command" : "Windows", Alt: /Mac/.test(navigator.platform) ? "Option" : "Alt"};
const said = key => key.split("+").map(part => NAMES[part] ?? part.replace(/^(Key|Digit)/, "").replace(/^Arrow/, "")).join(" + ");

async function draw() {
  now = await invoke("dictation");
  if (choosing) return;
  $("how").textContent = now.wayland
    ? `Under Wayland an app cannot take a key or type into another app. In your desktop's keyboard settings, give a key the command “${now.wayland} --dictate”. Press it once and speak, press it again to stop. The text is copied: paste it with Ctrl+V.`
    : `Hold ${said(now.key)} and speak when the sign says “Listening”. Let go, and the words are typed into the app you are in. Escape cancels.`;
  $("on").checked = now.on;
  $("problem").hidden = !now.problem;
  $("problem").textContent = now.problem ?? "";
  $("keys").hidden = !!now.wayland;
  $("key").textContent = said(now.key);
  drawModels();
  $("typing").hidden = !now.mac;
  $("permit").hidden = now.may_type;
  $("may").textContent = now.may_type ? "Allowed" : "Not allowed yet. macOS lets Multimodal type into other apps only when you turn it on in System Settings.";
}

const size = bytes => bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
const language = new Intl.DisplayNames("en", {type: "language"});

/// Each model with its size, and with its languages if it writes only some.
function drawModels() {
  const select = $("model"), text = JSON.stringify([now.models, now.model]), chosen = now.models[now.model];
  $("download").hidden = !chosen || chosen.here;
  $("download").textContent = `Download ${chosen?.bytes ? size(chosen.bytes) : ""}`;
  if (select.dataset.shows === text) return; // it may be open
  select.dataset.shows = text;
  const option = model => {
    const {length} = model.languages, languages = length > 3 ? `${length} languages` : length ? `${model.languages.map(code => language.of(code)).join(" and ")} only` : "";
    return new Option([model.name, languages, model.bytes && size(model.bytes)].filter(Boolean).join(" · "), model.id, false, model === chosen);
  };
  const group = (label, here) => {
    const group = Object.assign(document.createElement("optgroup"), {label});
    group.append(...now.models.filter(model => model.here === here).sort((a, b) => a.bytes - b.bytes).map(option));
    return group.childElementCount ? [group] : [];
  };
  select.replaceChildren(...group("On this computer", true), ...group("To download", false));
  select.disabled = !now.models.length;
}

const set = async key => { choosing = false; await invoke("dictation_set", {on: $("on").checked, key}); $("change").textContent = "Change"; draw(); };
$("on").onchange = () => set(now.key);
$("model").onchange = async () => { await invoke("dictation_model", {id: $("model").value}); draw(); };
$("permit").onclick = () => invoke("dictation_permit");
$("download").onclick = () => invoke("dictation_download");
$("change").onclick = async () => {
  if (choosing) return set(now.key);
  choosing = true;
  await invoke("dictation_set", {on: now.on, key: ""}); // so that the old key reaches this window
  $("key").textContent = "Press the new keys";
  $("change").textContent = "Cancel";
};
addEventListener("keydown", event => {
  if (!choosing || /^(Control|Shift|Alt|Meta|OS)/.test(event.code)) return;
  event.preventDefault();
  if (event.code === "Escape") return set(now.key);
  const held = [["ctrlKey", "Control"], ["altKey", "Alt"], ["shiftKey", "Shift"], ["metaKey", "Super"]].filter(([flag]) => event[flag]).map(([, name]) => name);
  if (!held.some(name => name !== "Shift") && !/^F\d+$/.test(event.code)) {
    $("key").textContent = "Hold Ctrl or Alt as well, or use F1 to F12";
    return;
  }
  set([...held, event.code].join("+"));
});
addEventListener("focus", draw); // a model may have been downloaded meanwhile
addEventListener("blur", () => choosing && set(now.key));
draw();
