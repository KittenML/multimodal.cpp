// The switches "Play while it is made" and "Show words as they come": who has one, and what it changes in a request.
export const made = (m, tag) => m.precisions[tag]?.stream ?? m.outputs.stream; // the result can come in pieces
export const hearsLive = m => ["now", "partial"].includes(m.features.live_microphone); // `multimodal listen` takes the same ones
export const canStream = (m, tag) => made(m, tag) || hearsLive(m);
// A model without a switch works as it did before there was one.
export const watching = (m, tag, on) => on || !canStream(m, tag);
// A transcript comes in pieces only from a model with the switch: AST AudioSet, which has none, refuses pieces.
export const textInPieces = (m, tag, on) => on && canStream(m, tag);
// A model that redoes a runaway answer (retry_badcase, on unless `retry` is false) can only do so before any of it was
// sent. So for it the switch starts off and the answer is asked for whole. Ticked, the answer is played while it is made
// and is not redone; that choice is kept for the model alone, not for every model of its kind.
export const redoes = (m, retry) => !!m.params.retry_badcase && (retry ?? m.params.retry_badcase.default) !== false;
export const switchOn = (m, retry, ownChoice, kindChoice) => redoes(m, retry) ? ownChoice === "on" : kindChoice;
// Speech in another file type than WAV is never played while it is made.
export const switchShown = (m, tag, format) => canStream(m, tag) && (m.kind !== "speech" || format === "wav");
export const speechOptions = (m, tag, on, format) => on && format === "wav" && made(m, tag) ? {stream: true, response_format: "pcm"} : {response_format: format};
// A model that lists verbose_json without a choice of times says more in it than words: sounds with their scores, who
// speaks when, a voice as numbers.
export const saysMore = m => !!m.outputs.formats?.includes("verbose_json") && !m.params.timestamps;
// Without streaming, times come only in verbose_json, and a model without times refuses it.
export const transcriptOptions = (on, times) => on ? {stream: "true"} : {response_format: times && times !== "none" ? "verbose_json" : "json"};
