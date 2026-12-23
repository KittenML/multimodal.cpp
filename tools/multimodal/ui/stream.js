// The switches "Play while it is made" and "Show words as they come": who has one, and what it changes in a request.
export const made = (m, tag) => m.precisions[tag]?.stream ?? m.outputs.stream; // the result can come in pieces
export const canStream = (m, tag) => made(m, tag) || ["now", "partial"].includes(m.features.live_microphone);
// A model without a switch works as it did before there was one.
export const watching = (m, tag, on) => on || !canStream(m, tag);
// Speech in another file type than WAV is never played while it is made.
export const switchShown = (m, tag, format) => canStream(m, tag) && (m.kind !== "speech" || format === "wav");
export const speechOptions = (m, tag, on, format) => on && format === "wav" && made(m, tag) ? {stream: true, response_format: "pcm"} : {response_format: format};
// A transcript comes in pieces only from a model with the switch. Cohere places words after the whole recording, so not with their times.
export const textInPieces = (m, tag, on, times) => on && canStream(m, tag) && !(times === "word" && m.features.alignment);
// Without streaming, times come only in verbose_json, and a model without times refuses it.
export const transcriptOptions = (on, times) => on ? {stream: "true"} : {response_format: times && times !== "none" ? "verbose_json" : "json"};
