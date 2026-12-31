// Called by the app: the state colours the dot.
function show(state, text) {
  document.getElementById("dot").className = state;
  document.getElementById("text").textContent = text;
}
