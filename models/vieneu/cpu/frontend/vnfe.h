/* VieNeu-TTS v3 Turbo text frontend (Multimodal.cpp, models/vieneu/cpu/frontend; Rust staticlib, C ABI).
 *
 * Reproduces the vendor serving frontend (VieNeu-TTS @22dd2ef) without Python:
 *   normalize_to_chunks_v3_with_gaps(text, max_chars, min_chunk_chars)   (vieneu_utils/phonemize_text.py)
 *   -> per chunk phonemize_text_with_emotions(chunk)                     (SEA-G2P 0.9.1 Rust core, punc_norm)
 *   -> tokenizer.encode(phonemes, add_special_tokens=False).ids          (HF tokenizers 0.22.2, tokenizer.json)
 *   -> max_expected_frames(phonemes); gaps_to_silence(gaps)               (vieneu_utils/core_utils.py)
 * Thread-safe: one vnfe handle may be used from many threads at once. */
#ifndef VIENEU_FRONTEND_H
#define VIENEU_FRONTEND_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct vnfe vnfe;
typedef struct vnfe_result vnfe_result;

typedef struct vnfe_chunk {
  const char* text;        /* normalized chunk text (UTF-8, NUL-terminated); the per-chunk seed hashes it */
  const char* phonemes;    /* phoneme string fed to the tokenizer */
  const int32_t* ids;      /* phoneme token ids (no special tokens) */
  int32_t n_ids;
  int32_t max_frames;      /* vendor max_expected_frames(phonemes) (the caller applies its own hard cap) */
  float pause_before_s;    /* gaps_to_silence() of the boundary before this chunk; 0 for the first chunk */
} vnfe_chunk;

/* sea_g2p_bin: the SEA-G2P 0.9.1 dictionary; tokenizer_json: the model's tokenizer.json.
 * Returns NULL on failure (message in vnfe_last_error()). */
vnfe* vnfe_create(const char* sea_g2p_bin, const char* tokenizer_json);
void vnfe_destroy(vnfe* fe);

/* Full frontend for one request. Returns NULL on failure. An empty/blank text gives a result with 0 chunks. */
vnfe_result* vnfe_prepare(vnfe* fe, const char* text_utf8, int32_t max_chars, int32_t min_chunk_chars);
int32_t vnfe_result_count(const vnfe_result* r);
/* Fills *out with pointers owned by r (valid until vnfe_result_free). Returns 0, or -1 for a bad index. */
int32_t vnfe_result_chunk(const vnfe_result* r, int32_t i, vnfe_chunk* out);
void vnfe_result_free(vnfe_result* r);

/* Parity hooks (tools/frontend_parity.py): the intermediate strings, '\n'-joined; caller frees with
 * vnfe_string_free. what: 0 = chunks, 1 = gaps, 2 = phonemes per chunk, 3 = ids per chunk (space-separated). */
char* vnfe_debug(vnfe* fe, const char* text_utf8, int32_t max_chars, int32_t min_chunk_chars, int32_t what);
void vnfe_string_free(char* s);

/* Last error of the calling thread (empty string when none). */
const char* vnfe_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
