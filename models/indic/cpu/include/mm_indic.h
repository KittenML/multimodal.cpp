/* Multimodal.cpp IndicConformer 600M CPU engine: C ABI.
 *
 * One engine object owns one set of ONNX Runtime sessions (CPU EP, FP32, MLAS) for
 * the vendor graphs, built once and shared by every caller thread. Calls are
 * thread-safe: ORT sessions allow concurrent Run(), and all per-request state
 * lives on the caller's stack.
 *
 * Numerics contract (X tier, FP32): the encoder, CTC head and RNNT prediction/
 * joint networks run the vendor ONNX graphs; the only graph changes are exact
 * rewrites (linear_pos -> precomputed table, padding-mask Where removal, pointwise
 * Conv -> MatMul), each checked for identical encoder output bits by
 * tools/check_exact.py before use; transcripts are gated by gate E.
 *
 * This header is the engine's own C ABI (tools, CLI, parity harnesses). Production serving goes through the
 * Multimodal.cpp plugin (models/indic/cpu/src/plugin_cpu.cc, core multimodal.h ABI).
 */
#ifndef MM_INDIC_H
#define MM_INDIC_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mm_indic_engine mm_indic_engine;

typedef struct mm_indic_config {
  const char *assets_dir;      /* directory holding assets/{encoder,ctc_decoder,...}.onnx and vc_pack/ */
  const char *encoder_path;    /* optional override (e.g. the rewritten encoder); NULL = assets/encoder.onnx */
  const char *language;        /* one code ("hi") or a comma list ("hi,bn,ta"); the first is the default */
  int decoding;                /* 0 = CTC, 1 = RNNT, 2 = both heads loaded (per-request choice; default CTC) */
  int encoder_threads;         /* ORT intra-op threads for the encoder session */
  int small_threads;           /* ORT intra-op threads for the decoder/joint sessions (1 is best: GEMV latency) */
  int allow_spinning;          /* ORT session.intra_op.allow_spinning (1 = ORT default) */
  int rnnt_cache;              /* 1 = re-run the prediction network only after an emission (exact) */
  int frontend;                /* 0 = native C++ NeMo filterbank; 1 = caller supplies features */
  int decoder_threads;         /* ORT intra-op threads for rnnt_decoder (LSTM GEMVs); 0 = small_threads */
  const char *thread_cores;    /* optional comma list of logical CPUs: entry 0 pins the calling thread,
                                  entries 1.. pin the encoder's ORT intra-op threads (NULL = OS placement) */
  int ctc_fast;                /* 1 = language-column CTC head (vc_pack/ctc_<lang>.onnx) with an exact
                                  margin guard that falls back to the vendor ctc_decoder per utterance */
  int joint_block;             /* RNNT: frames per joint evaluation block (1 = vendor-like per step) */
  float guard_margin;          /* logit margin below which a fast-path argmax is re-checked exactly */
  int global_pool;             /* >0: one process-wide ORT intra-op pool of this many threads shared by
                                  every session and every concurrent request (encoder_threads ignored) */
  /* ---- updated (appended) ---- */
  const char *global_pool_affinity; /* ORT global intra-op thread affinity, ORT syntax ("2;3;4;5", 1-based
                                       logical CPUs, one entry per pool thread); NULL = OS placement */
  int global_spin;             /* global pool spinning: 1 = spin (ORT default), 0 = block */
} mm_indic_config;

/* Returns NULL on failure; the error text is available from mm_indic_last_error(NULL). */
mm_indic_engine *mm_indic_create(const mm_indic_config *cfg);
void mm_indic_destroy(mm_indic_engine *e);
const char *mm_indic_last_error(mm_indic_engine *e);

/* Transcribe mono 16 kHz PCM16 with the default language and head. Writes UTF-8 text (NUL-terminated) into out.
 * Returns the text length, or -1 on error, or -(needed+2) if out is too small.
 * stats (optional, MM_INDIC_NSTATS doubles): [0] frontend ms, [1] encoder ms, [2] decode ms,
 * [3] total ms, [4] encoder frames, [5] decoder (LSTM) runs, [6] joint steps, [7] tokens,
 * [8] prediction-net ms, [9] joint ms, [10] joint_enc / CTC-head ms, [11] guard fallbacks,
 * [12] joint runs. */
#define MM_INDIC_NSTATS 16
int mm_indic_transcribe_pcm16(mm_indic_engine *e, const int16_t *pcm, size_t n_samples,
                              char *out, size_t out_cap, double *stats);

/* updated: language (NULL = default) and head (-1 = default, 0 = CTC, 1 = RNNT) per call. Returns as above, plus
 * -3 for a language the engine did not load and -4 for a head it did not load. */
int mm_indic_transcribe_pcm16_ex(mm_indic_engine *e, const char *language, int decoding, const int16_t *pcm,
                                 size_t n_samples, char *out, size_t out_cap, double *stats);

/* Same, from precomputed features [80 x n_frames] (row-major, mel-major as the
 * vendor preprocessor emits) with valid length n_valid. For exactness tests. */
int mm_indic_transcribe_features(mm_indic_engine *e, const float *feats, int64_t n_frames,
                                 int64_t n_valid, char *out, size_t out_cap, double *stats);

/* Native frontend only: write features [80 x n_frames]; returns n_frames (or -1).
 * Call with feats = NULL to get the frame count. */
int64_t mm_indic_features(mm_indic_engine *e, const int16_t *pcm, size_t n_samples,
                          float *feats, int64_t cap_frames, int64_t *n_valid);

/* Encoder only: run the encoder on features; writes [1024 x T] (channel-major as the
 * vendor graph emits) into out (cap floats). Returns T or -1. For bit-identity tests. */
int64_t mm_indic_encode_features(mm_indic_engine *e, const float *feats, int64_t n_frames,
                                 int64_t n_valid, float *out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
