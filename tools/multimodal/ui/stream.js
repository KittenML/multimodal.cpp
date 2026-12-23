// The switches "Play while it is made" and "Show words as they come": who has one, and what it changes in a request.
export const made = (m, tag) => m.precisions[tag]?.stream ?? m.outputs.stream; // the result can come in pieces
export const canStream = (m, tag) => made(m, tag) || ["now", "partial"].includes(m.features.live_microphone);
// A model without a switch works as it did before there was one.
export const watching = (m, tag, on) => on || !canStream(m, tag);
// Cohere places words after the whole recording, so with word times it has no switch: its text cannot come in pieces.
// Speech in another file type than WAV is never played while it is made.
export const switchShown = (m, tag, format, times) => canStream(m, tag) && !(times === "word" && m.features.alignment) && (m.kind !== "speech" || format === "wav");
export const speechOptions = (m, tag, on, format) => on && format === "wav" && made(m, tag) ? {stream: true, response_format: "pcm"} : {response_format: format};
// A transcript comes in pieces only where the switch is shown and on.
export const textInPieces = (m, tag, on, times) => on && switchShown(m, tag, undefined, times);
// Without streaming, times come only in verbose_json, and a model without times refuses it.
export const transcriptOptions = (on, times) => on ? {stream: "true"} : {response_format: times && times !== "none" ? "verbose_json" : "json"};
