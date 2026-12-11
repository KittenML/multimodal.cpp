// Kyutai TTS 1.6B language model on CPU: 16-layer backbone + 4-layer depformer (32 sub-steps per frame),
// fp32 arithmetic on the checkpoint's exact bf16 weights (used in place from the memory-mapped file).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "st.h"
#include "util.h"

namespace mm_kyutai {

struct Lin {
  const uint16_t* w = nullptr;  // bf16 [n][k], row-major (checkpoint layout)
  int64_t n = 0, k = 0;
  const uint8_t* q = nullptr;   // P tier only: block-quantised copy (kernels pq::), qbits 8 or 4
  int qbits = 0;
};

struct LmGeometry {
  int64_t D = 2048, H = 16, HD = 128, CTX = 500, FF = 5632, NTEXT = 8000, NL = 16;
  int64_t DD = 1024, DH = 16, DHD = 64, DFF = 2048, NQ = 32, CARD = 2048, NDL = 4, NSETS = 11;
  std::vector<int64_t> sched;  // codebook -> depformer weight set
  float max_period = 10000.f;
};

// One voice: condition sum [D] and per-layer cross-attention K/V [NL][Tc][D] (fp32, exported offline with the
// reference's own fp32 math).
struct Voice {
  std::string id, alias;
  int64_t tc = 0;
  std::vector<float> cond_sum;
  std::vector<float> ck, cv;  // [NL][Tc][D]
};

// Per-frame depformer scratch for a set of rows (keys/values of the 32 sub-steps, depformer_in cache).
struct DepFrame {
  int64_t rows = 0;
  std::vector<float> dk, dv;               // [layer][row][NQ][DD]
  std::vector<std::vector<float>> depin;   // [set] -> [row][DD]
  std::vector<char> depin_valid;
};

class Lm {
 public:
  Lm(const SafeTensors& st, LmGeometry g, Pool* pool);
  const LmGeometry& geo() const { return g_; }

  void alloc_slots(int64_t nslots);           // KV caches for nslots concurrent rows
  void reset_slot(int64_t s) { pos_[s] = 0; }
  int64_t slots() const { return nslots_; }

  // Backbone input for one row: seq[33] = text token + 32 audio tokens (vendor forward_text sum + condition).
  void embed_row(const int64_t* seq, const Voice& v, float* x) const;
  // n rows: x [n][D] (overwritten), slots[n], voices[n] -> hid [n][D] (after out_norm), logits [n][NTEXT].
  void backbone(float* x, const int64_t* slots, const Voice* const* voices, int64_t n, float* hid, float* logits);
  // Batched: seqs [n][n_streams] -> x [n][D]; the text out1/out2 projections run as one pooled GEMV per stream.
  void embed_rows(const int64_t* seqs, int64_t n_streams, int64_t n, const Voice* const* voices, float* x);
  // Depformer token embedding for sub-step cb (cb 0 = text stream, demuxed) -> out [DD].
  void dep_embed(int64_t cb, int64_t token, float* out) const;
  // Batched: tokens [n] -> out [n][DD] (pooled GEMV).
  void dep_embed_rows(int64_t cb, const int64_t* tokens, int64_t n, float* out);
  // One depformer sub-step for n rows: hid [n][D], tok [n][DD] -> logits [n][CARD].
  void depformer_substep(int64_t cb, const float* hid, const float* tok, int64_t n, DepFrame& fr, float* logits);

  void gemv(const Lin& l, const float* X, int64_t M, float* Y);
  // P tier (KYUTAI-30): quantise the large backbone / depformer linears (bits 0 = keep bf16). Embedding projections
  // and norms stay bf16/fp32. Returns the quantised bytes.
  int64_t quantize(int bits_backbone, int bits_depformer);

 private:
  struct BLayer {
    const uint16_t *norm1, *norm2, *normc_w, *normc_b;
    std::vector<float> n1, n2, ncw, ncb;
    Lin in_proj, out_proj, cq, co, lin_in, lin_out;
  };
  struct DLayer {
    std::vector<float> n1, n2;
    std::vector<Lin> in_proj, out_proj, lin_in, lin_out;  // per weight set
  };
  LmGeometry g_;
  Pool* pool_;
  bool gemv_v2_ = true;
  std::vector<std::vector<uint8_t>> qstore_;  // MM_KYUTAI_GEMV=1 selects the initial two-accumulator kernel
  std::vector<BLayer> L_;
  std::vector<float> out_norm_;
  Lin text_linear_;
  std::vector<DLayer> DL_;
  std::vector<Lin> dep_in_, heads_;
  // embeddings
  std::vector<const uint16_t*> audio_emb_;  // [NQ] -> [CARD+1][D]
  const uint16_t* text_emb_ = nullptr;      // [NTEXT+1][D]
  Lin text_out1_, text_out2_;
  std::vector<const uint16_t*> dep_emb_;    // [NQ-1] -> [CARD+1][128]
  std::vector<Lin> dep_low_rank_;           // [NQ-1] (DD x 128)
  const uint16_t* dep_text_emb_ = nullptr;  // [NTEXT+1][128]
  Lin dep_text_out1_, dep_text_out2_;
  int64_t emb_rank_ = 128, text_vocab_ = 8001;
  std::vector<float> rope_freq_;
  // per-slot backbone state
  int64_t nslots_ = 0;
  std::vector<int64_t> pos_;
  std::vector<std::vector<float>> kcache_, vcache_;  // [layer] -> [slot][CTX][D]
};

void bf16_to_f32(const uint16_t* src, int64_t n, float* dst);
std::vector<float> bf16_vec(const TensorView& t);

}  // namespace mm_kyutai
