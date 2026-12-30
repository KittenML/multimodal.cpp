const {invoke} = window.__TAURI__.core;
const $ = id => document.getElementById(id);

async function draw() {
  const {status, progress, error, notice, update} = await invoke("view");
  if ($("status").textContent !== status) $("status").textContent = status; // read out only when it changes
  const busy = !error && status !== "Ready";
  $("bar").hidden = !busy;
  if (progress === null) $("bar").removeAttribute("value"); else $("bar").value = progress;
  $("error").hidden = $("retry").hidden = !error;
  $("error").textContent = error ?? "";
  $("notice").hidden = !notice;
  $("update").hidden = !update;
  if (update) $("versions").textContent = `Version ${update[1]} is out. You have ${update[0]}.`;
  setTimeout(draw, 300);
}

$("ok").onclick = () => invoke("consent", {allow: true});
$("off").onclick = () => invoke("consent", {allow: false});
$("now").onclick = () => invoke("update", {now: true});
$("later").onclick = () => invoke("update", {now: false});
$("retry").onclick = () => invoke("retry");
draw();
