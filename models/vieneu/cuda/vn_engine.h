// models/vieneu/cuda/vn_engine.h: the VieNeu-TTS v3 Turbo CUDA engine.
// Owns the weight pack on the device, the per-slot LM state (backbone KV, sampler state, codes ring), the codec
// rings, one CUDA graph per row bucket for the whole frame (VIENEU-31) and one per (row bucket, frames) for the
// codec (VIENEU-34), each captured when first used. The conductor (vn_conductor.h) drives it from one thread; nothing here is thread-safe.
#pragma once

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../../../kernels/gpu/vieneu/vn_kernels.h"
#include "../../kitten_tts/kt2n/include/kt2n/lazy_range.h"

namespace vn {

struct EngineOptions {
  int bmax = 64;          // decode slots (rows of the largest frame graph)
  int maxlen = 1024;      // backbone KV positions per slot (prompt + frames)
  int rep_window = 64;    // vendor DEFAULT_REP_WINDOW
  int codes_ring = 32;    // frames of codes kept per slot for the codec
  int codec_extra = 128;  // codec ring = context + this (4 frames x 32 tokens at the 400 Hz stage)
  bool graphs = true;
  bool fuse_norm = true;  // RMSNorm fused into the following GEMM (bit-identical, fewer launches)
  bool lm_priority = false;  // LM stream at high priority, codec at low (screened before it becomes a default)
};

struct Voice {
  std::string name;
  std::vector<std::string> aliases;
  int ref_frames = 0;
  const bf16* xvec = nullptr;  // [768] device
  const bf16* ref = nullptr;   // [ref_frames][768] device (reference-row embeddings, xvec included)
};

struct CodecStage {
  int tpf, layers, ctx, cap, in_dim, out_dim;
  float max_period;
  const float* w_in;
  const float* w_out;
  struct Layer {
    const float *n1w, *n1b, *n2w, *n2b, *qkv, *o, *ls1, *ls2, *ff1, *ff2;
    float *kring, *vring;  // slot 0 of [4][cap][64]; slot s is slot_stride_ bytes further on (slot bmax pads)
  };
  std::vector<Layer> L;
};

struct RowParams {
  float temperature = 0.8f, top_p = 0.95f, penalty = 1.2f;
  int top_k = 25;
  int cap = 300;
  uint64_t seed = 0;
};

class Engine {
 public:
  ~Engine();
  // Loads `<pack>.bin`. Returns "" or an error message.
  std::string load(const std::string& pack_path, const EngineOptions& opt, int device = 0);

  const std::vector<Voice>& voices() const { return voices_; }
  int voice_index(const std::string& name) const;
  int default_voice() const { return default_voice_; }
  const vc::json::Value& header() const { return header_; }
  int bmax() const { return opt_.bmax; }
  int maxlen() const { return opt_.maxlen; }
  int samples_per_frame() const { return spf_; }
  cudaStream_t lm_stream() const { return s_lm_; }
  cudaStream_t codec_stream() const { return s_codec_; }

  // Back the KV, codec rings and codec scratch of slots [0, n). false: the GPU has no room; slots already backed stay.
  bool ensure_slots(int n);
  // Admission: prefill `ids` (text tokens: style, tps, phonemes, tpe) + the voice's reference rows into `slot`,
  // and arm the slot for decoding. Eager launches on the LM stream (no host sync).
  std::string admit(int slot, const std::vector<int>& ids, int voice, const RowParams& p);
  void release(int slot);  // the slot stops stepping (async, LM stream)

  // One frame for slots [0, rows): graph replay of the smallest bucket >= rows. Status lands in status().
  void frame(int rows);
  const int* status() const { return status_h_; }  // [bmax][4]: rowframe, finished, length, eos (host mapped)
  int bucket_for(int rows) const;

  // Codec: decode k frames per row for rows (slot, first frame index) on the codec stream, after `after` (event
  // recorded on the LM stream once those frames exist). Mono fp32 lands in out_host() [n][k*spf] when the
  // returned event completes. One call in flight per (k) group buffer; the conductor serialises them.
  cudaEvent_t codec(const std::vector<int>& slots, const std::vector<int>& first, int k, cudaEvent_t after);
  const float* codec_out_host(int k) const { return cout_h_[k]; }
  void codec_reset(int slot);  // a new row in this slot starts its codec history at position 0

  // Debug / parity: copy device state to the host.
  void read_h(int slot, std::vector<float>* out);
  void read_codes(int slot, int frame, int* out16);  // from the codes ring (frame index of that row)
  // Parity: run the codec eagerly on given codes (k frames for one slot).
  void codec_decode_codes(int slot, const std::vector<int>& codes_k16, int k, std::vector<float>* mono);
  // Parity: one eager frame for slots [0, rows) emitting `forced` codes ([rows][16]); returns the raw codebook
  // logits [16][rows][1024] and text logits [rows][448] it computed.
  void debug_frame(int rows, const std::vector<int>& forced, std::vector<float>* logits, std::vector<float>* tlog);

 private:
  void enqueue_frame(int rows, cudaStream_t s);
  void enqueue_local_layers(bf16* x, int rows, int ntok, int p0, cudaStream_t s);
  void enqueue_codec(int nrows, int k, cudaStream_t s);
  template <class F>
  cudaGraphExec_t capture(cudaStream_t s, F&& enqueue);
  // ensure_slots, and the prefill scratch for a prompt of `prompt` ids: all that admit() into `slot` needs.
  bool ensure_room(int slot, size_t prompt, int voice);
  int codec_bucket(int rows) const;
  size_t codec_scratch(int rows, char* base);  // bytes for a codec call of `rows`; with `base`, points cz_.. into it
  size_t prefill_scratch(int T, char* base);   // the same for a prompt of T positions (px_.. pg_)
  // A device buffer of `bytes` that is backed (and zeroed) as it is used; allocated whole where the GPU cannot.
  // keep: what a map leaves free for the launches and cuBLAS; everything else is allocated already
  char* reserve(std::unique_ptr<kt2n::LazyRange>* range, size_t bytes, size_t keep = size_t(256) << 20);
  static bool back(const std::unique_ptr<kt2n::LazyRange>& range, size_t off, size_t len);
  void sgemm(const float* X, const float* W, float* Y, int M, int N, int K, cudaStream_t s);
  const bf16* tb(const std::string& name) const;
  const float* tf(const std::string& name) const;

  EngineOptions opt_;
  vc::json::Value header_;
  void* dev_weights_ = nullptr;
  std::map<std::string, std::pair<size_t, size_t>> tensors_;  // name -> (offset, nbytes)
  std::vector<Voice> voices_;
  int default_voice_ = 0;
  int L_ = 12, LL_ = 1, spf_ = 3840;
  float rope_theta_ = 10000.f, eps_ = 1e-6f;
  int sgs_ = 5, eos_ = 6;

  cudaStream_t s_lm_ = nullptr, s_codec_ = nullptr;
  // prefill GEMMs (M = prompt length) go through cuBLAS bf16 (fp32 compute), like the vendor's HF prefill; one prompt
  // per call, so a prompt's K/V depend only on that prompt (batch-invariant admissions)
  cublasHandle_t cublas_ = nullptr;
  void* cublas_ws_ = nullptr;
  bf16* pg_ = nullptr;  // [maxlen][6144] GEMM output before the epilogue
  void pgemm(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K, cudaStream_t s);

  // LM device state
  bf16 *kc_ = nullptr, *vc_ = nullptr;  // slot 0; [layers][4][maxlen][64]
  // one block of slot_stride_ bytes per slot: backbone K, backbone V, then every codec ring
  std::unique_ptr<kt2n::LazyRange> slots_, cscratch_, pscratch_;
  char* slot_base_ = nullptr;
  size_t slot_stride_ = 0, kv_bytes_ = 0;
  int slots_ready_ = 0;
  char *cscratch_base_ = nullptr, *pscratch_base_ = nullptr;
  int device_ = 0;
  int *len_ = nullptr, *rowframe_ = nullptr, *cap_ = nullptr, *length_ = nullptr, *codes_ = nullptr;
  uint8_t *active_ = nullptr, *finished_ = nullptr, *counts_ = nullptr;
  int16_t *ring_ = nullptr, *codes_ring_ = nullptr;
  float *temp_ = nullptr, *topp_ = nullptr, *pen_ = nullptr;
  int* topk_ = nullptr;
  uint64_t* seed_ = nullptr;
  bf16 *xvec_ = nullptr, *h_ = nullptr, *x_ = nullptr, *xn_ = nullptr, *qkv_ = nullptr, *attn_ = nullptr,
       *mid_ = nullptr, *lx_ = nullptr, *lx1_ = nullptr, *lh_ = nullptr, *lkc_ = nullptr, *lvc_ = nullptr;
  float *logits_ = nullptr, *tlogits_ = nullptr;
  int* status_h_ = nullptr;
  int* status_d_ = nullptr;
  // prefill scratch
  bf16 *px_ = nullptr, *pxn_ = nullptr, *pqkv_ = nullptr, *pattn_ = nullptr, *pmid_ = nullptr;
  int *pids_ = nullptr, *ppos_ = nullptr, *pslot_ = nullptr;
  int* pids_h_ = nullptr;
  struct RowInit {
    float temp, topp, pen;
    int topk, cap, len;
    uint64_t seed;
  };
  RowInit* rowinit_h_ = nullptr;
  std::vector<int> buckets_;
  std::map<int, cudaGraphExec_t> frame_graphs_;

  // codec
  std::vector<CodecStage> stages_;
  std::vector<std::pair<int, int>> plan_;  // (0 = patch, size) or (1 = stage, index)
  const float *rlfq_table_ = nullptr, *rlfq_w_ = nullptr, *rlfq_b_ = nullptr;
  int* fdone_ = nullptr;
  int* cslots_ = nullptr;    // [5][bmax] per k: slots
  int* cfirst_ = nullptr;    // [5][bmax] per k: first frame
  int* cslots_h_ = nullptr;  // pinned staging
  int* ccodes_ = nullptr;    // [bmax*4][16]
  float *cz_ = nullptr, *cx_ = nullptr, *cy_ = nullptr, *cln_ = nullptr, *cqkv_ = nullptr, *cq_ = nullptr,
        *catt_ = nullptr, *co_ = nullptr, *cff_ = nullptr, *cmono_ = nullptr;
  float* cout_h_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t cev_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  std::vector<int> cbuckets_;
  std::map<std::pair<int, int>, cudaGraphExec_t> codec_graphs_;
  int cur_ck_ = 1;  // k of the codec call being enqueued
  int* force_d_ = nullptr;
  float* dbg_ = nullptr;
  bool debug_ = false;
};

}  // namespace vn
