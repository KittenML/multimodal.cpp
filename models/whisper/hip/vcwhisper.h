/* Multimodal.cpp Whisper plugin C ABI (lane prototype; to be folded into the core multimodal.h ABI via RFC).
 * One engine = one process-wide model copy + one conductor thread that continuously batches every
 * in-flight request's beam rows into one decoder step per iteration. */
#ifndef VCWHISPER_H
#define VCWHISPER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct vcw_engine vcw_engine;

/* model_path: whisper.cpp ggml fp16 file (byte-identical weights to the whisper.cpp arm).
 * tokens_path: JSON produced by tools/whisper_tokens.py from the reference tokenizer.
 * max_active: maximum requests decoding at once (others queue). Returns NULL and fills err on failure. */
vcw_engine* vcw_create(const char* model_path, const char* tokens_path, int max_active, char* err, int errlen);

/* Blocking transcription of 16 kHz mono PCM16. Thread-safe; call from many threads at once.
 * Writes UTF-8 text (NUL terminated). timings_ms (optional, 6 doubles): queue, mel, encode, decode, total, n_tokens.
 * Returns 0 on success, negative on error (text holds the message). */
int vcw_transcribe_pcm16(vcw_engine* e, const int16_t* pcm, int n_samples, char* text, int cap, double* timings_ms);

/* JSON counters (completed, steps, rows, encoder/decoder busy ms). */
int vcw_stats(vcw_engine* e, char* out, int cap);

void vcw_destroy(vcw_engine* e);

#ifdef __cplusplus
}
#endif
#endif
