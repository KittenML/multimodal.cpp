const {invoke} = window.__TAURI__.core;
const $ = id => document.getElementById(id);
let report;

// Every field of what Send sends, one to a line.
const lines = object => Object.entries(object).flatMap(([name, value]) => typeof value === "object" ? lines(value) : `${name}: ${value}`);
function draw() {
  if (!report) return;
  report.properties.description = $("text").value;
  $("preview").textContent = lines(report).join("\n");
  $("send").disabled = !$("text").value.trim();
}

$("text").oninput = draw;
$("send").onclick = async () => {
  $("send").disabled = $("text").readOnly = true;
  $("sent").textContent = "Sending…";
  try {
    await invoke("report_send", {report});
    $("sent").textContent = "Sent. Thank you.";
  } catch {
    $("sent").textContent = "It could not be sent. Check your connection and try again.";
    $("send").disabled = $("text").readOnly = false;
  }
};
invoke("report_draft").then(draft => { report = draft; draw(); }, error => { $("sent").textContent = error; });
