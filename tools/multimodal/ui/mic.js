// Runs beside the page and hands it the microphone, a tenth of a second at a time.
registerProcessor("mic", class extends AudioWorkletProcessor {
  piece = new Float32Array(sampleRate / 10);
  at = 0;
  process([[samples = []]]) {
    for (const s of samples) {
      this.piece[this.at++] = s;
      if (this.at === this.piece.length) { this.port.postMessage(this.piece); this.at = 0; }
    }
    return true;
  }
});
