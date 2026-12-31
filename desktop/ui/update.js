const {invoke} = window.__TAURI__.core;
const $ = id => document.getElementById(id);

invoke("view").then(({update}) => { $("versions").textContent = `Version ${update[1]} is out. You have ${update[0]}.`; });
$("now").onclick = () => invoke("update", {now: true});
$("later").onclick = () => invoke("update", {now: false});
