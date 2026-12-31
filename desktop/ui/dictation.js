const {invoke} = window.__TAURI__.core;
const $ = id => document.getElementById(id);
let now, choosing = false, changing = 0, last = Promise.resolve();

const NAMES = {Control: "Ctrl", Super: /Mac/.test(navigator.platform) ? "Command" : "Windows", Alt: /Mac/.test(navigator.platform) ? "Option" : "Alt"};
const said = key => key.split("+").map(part => NAMES[part] ?? part.replace(/^(Key|Digit)/, "").replace(/^Arrow/, "")).join(" + ");

async function draw() {
  now = await invoke("dictation");
  if (choosing || changing) return;
  $("how").textContent = now.wayland
    ? `Under Wayland an app cannot take a key or type into another app. In your desktop's keyboard settings, give a key the command “${now.wayland} --dictate”. Press it once and speak, press it again to stop. The text is copied: paste it with Ctrl+V. Closing the sign cancels.`
    : `Hold ${said(now.key)} and speak when the sign says “Listening”. Let go, and the words are typed into the ${now.mac ? "app" : "window"} you began in. If another one is in front by then, they are copied instead. Escape cancels.`;
  $("on").checked = now.on;
  $("problem").hidden = !now.problem;
  $("problem").textContent = now.problem ?? "";
  $("keys").hidden = !!now.wayland;
  $("key").textContent = said(now.key);
  drawModels();
  $("typing").hidden = !now.mac;
  $("permit").hidden = now.may_type;
  $("may").textContent = now.may_type ? "Allowed" : "Not allowed yet. Turn Multimodal on in System Settings, so that it can type into other apps.";
}

const size = bytes => bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
const language = new Intl.DisplayNames("en", {type: "language"});

/// Each model with its size, and with its languages if it writes only some. The precision is one that is on this
/// computer, else its default one.
function drawModels() {
  const models = now.models.flatMap(({id, name, languages, precisions, pulled_precisions: there, default_precision}) => {
    const all = precisions.filter(one => there.length ? there.includes(one.id) : one.available && !one.needs_conversion);
    const best = all.find(one => one.id === default_precision) ?? all[0];
    return best ? [{id, name, languages: languages ?? [], here: there.length > 0, key: `${id}:${best.id}`, bytes: best.download_bytes}] : [];
  });
  const select = $("model"), chosen = models.find(model => model.id === now.model), text = JSON.stringify([models, now.model]);
  $("download").hidden = !chosen || chosen.here;
  $("download").value = chosen?.key;
  $("download").textContent = `Download ${chosen?.bytes ? size(chosen.bytes) : ""}`;
  if (select.dataset.shows === text) return; // it may be open
  select.dataset.shows = text;
  const option = model => {
    const {length} = model.languages, languages = length > 3 ? `${length} languages` : length ? `${model.languages.map(code => language.of(code)).join(" and ")} only` : "";
    return new Option([model.name, languages, model.bytes && size(model.bytes)].filter(Boolean).join(" · "), model.id, false, model === chosen);
  };
  const group = (label, here) => {
    const group = Object.assign(document.createElement("optgroup"), {label});
    group.append(...models.filter(model => model.here === here).sort((a, b) => a.bytes - b.bytes).map(option));
    return group.childElementCount ? [group] : [];
  };
  select.replaceChildren(...group("On this computer", true), ...group("To download", false));
  select.disabled = !models.length;
}

/// It ends when the old key has been let go. Until then no key is meant for this window, and the next change waits.
const change = (on, key) => {
  const go = () => invoke("dictation_set", {on, key});
  changing++;
  return last = last.then(go, go).finally(() => changing--);
};
for (const type of ["keydown", "keyup"]) addEventListener(type, event => changing && event.preventDefault());
const set = async key => { choosing = false; await change($("on").checked, key); $("change").textContent = "Change"; draw(); };
$("on").onchange = () => set(now.key);
$("model").onchange = async () => { await invoke("dictation_model", {id: $("model").value}); draw(); };
$("permit").onclick = () => invoke("dictation_permit");
$("download").onclick = () => invoke("dictation_download", {model: $("download").value});
$("change").onclick = async () => {
  if (choosing) return set(now.key);
  choosing = true;
  await change(now.on, ""); // so that the old key reaches this window
  $("key").textContent = "Press the new keys";
  $("change").textContent = "Cancel";
};
addEventListener("keydown", event => {
  if (!choosing || changing || /^(Control|Shift|Alt|Meta|OS)/.test(event.code)) return;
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
