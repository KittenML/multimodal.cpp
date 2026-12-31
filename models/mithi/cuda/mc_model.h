// mc_model.h - Mithi v1 Flash on CUDA: weights and the three GPU stages.
//
//   prefill  : IndicBERT (ALBERT) -> word vectors -> writer encoder (read) -> cross K/V, for a batch of pieces
//   writer   : batched KV-cached writer step for up to kSlots rows, one CUDA graph per row bucket, on-device sampler
//              that replays torch.multinomial's Philox draws (seed, element i, offset 4j)
//   decoder  : decode() on the host, Kokoro text encoder (vck conv + persistent LSTM), iSTFTNet decoder/generator on
//              the core vck conv family, torch-exact SineGen noise, DFT stft/istft -> float audio
// X tier: fp32 storage and arithmetic, no TF32, no fast-math. Every row-wise kernel reduces in a fixed order that
// does not depend on how many rows run together, so a piece's bytes do not depend on load (plan 2.4).
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "mk.h"

namespace mithi_cuda {

constexpr int kD = 384;        // writer width
constexpr int kE = 768;        // IndicBERT hidden
constexpr int kSlots = 64;     // writer rows
constexpr int kTmax = 1024;    // max writer tokens per piece (incl. breaths)
constexpr int kEmax = 512;     // max encoder tokens per piece
constexpr int kNK = 13;        // depth heads
constexpr int kRefP = 20, kRefE = 24;

struct Tensor {
  float* d = nullptr;               // device copy
  const float* h = nullptr;         // host copy (a mapped pack), for build()
  std::vector<int64_t> shape;
  size_t numel() const {
    size_t n = 1;
    for (auto s : shape) n *= (size_t)s;
    return n;
  }
};

// Front-end products of one piece (models/mithi/frontend/mithi_fe_helper.py)
struct PieceIn {
  std::vector<int> ids;        // phoneme ids incl. the 0 at both ends
  std::vector<int> tok_word;   // per id: word group or -1
  bool has_words = false;
  int n_words = 0;
  std::vector<int> sp_ids, sp_owner;
  int n_ps = 0;
};

// What the writer produced for one piece
struct PieceCodes {
  std::vector<int> dec_ids;                    // incl. inserted breaths
  std::vector<std::array<int, kNK>> codes;     // absolute 13-column layout
  int draws = 0;                               // multinomial calls (Philox offset 4 * draws)
};

struct AdaIN {           // one AdaIN1d: InstanceNorm affine + style fc slice
  int C = 0;
  int off = 0;           // offset of gamma in the per-request fc output (beta at off + C)
  const float* w_in = nullptr;
  const float* b_in = nullptr;
};

struct ConvW {           // packed vck conv weights
  float* wp = nullptr;
  const float* bias = nullptr;
  int cin = 0, cout = 0, K = 0, dil = 1, pad = 0, transposed = 0;
};

struct ResBlk1 {         // AdaINResBlock1 (generator)
  int C = 0, K = 0;
  ConvW c1[3], c2[3];
  AdaIN n1[3], n2[3];
  float *a1[3], *ia1[3], *a2[3], *ia2[3];   // Snake alpha and 1/alpha (device)
};

struct AdaBlk {          // AdainResBlk1d (decoder)
  int cin = 0, cout = 0;
  bool upsample = false, learned_sc = false;
  ConvW conv1, conv2, sc;
  AdaIN n1, n2;
  const float *pool_w = nullptr, *pool_b = nullptr;  // depthwise ConvT (upsample block)
};

struct Options {
  int device = 0;
  bool graphs = true;
  int check_every = 4;        // writer: host checks finished rows every N steps
  int decoder_threads = 2;
  bool writer_high_priority = true;
};

class Model {
 public:
  // weights: the published GGUF, with `pack` the folder that holds manifest.json; empty: `pack` is a .vcmp file.
  bool load(const std::string& pack, const std::string& weights, const Options& opt, std::string* err);
  ~Model();

  const std::vector<std::string>& voices() const { return voices_; }
  const std::vector<std::string>& writer_langs() const { return wlangs_; }
  int voice_rows(int v) const { return voice_rows_[v]; }
  const std::string& pack_sha() const { return pack_sha_; }
  const Options& opt() const { return opt_; }

  // ---- weights (device) ----
  Tensor& T(const std::string& name);
  bool has(const std::string& name) const { return w_.count(name) != 0; }

  // writer weights, flattened per layer
  struct WLayer {
    const float *ln1g, *ln1b, *ln2g, *ln2b, *ln3g, *ln3b;
    const float *qkv_w, *qkv_b, *o_w, *o_b;          // self attention
    const float *cq_w, *cq_b, *ckv_w, *ckv_b, *co_w, *co_b;  // cross attention (decoder only)
    const float *f1_w, *f1_b, *f2_w, *f2_b;
    // bf16 copies (exact; nullptr if the matrix is not bf16-exact)
    const unsigned short *qkv_h = nullptr, *o_h = nullptr, *cq_h = nullptr, *co_h = nullptr, *f1_h = nullptr,
                         *f2_h = nullptr;
  };
  WLayer enc_[4], dec_[4];
  const float *enc_norm_g, *enc_norm_b, *dec_norm_g, *dec_norm_b;
  const float *tok_emb, *word_w, *word_b, *no_word, *spk_emb, *lang_emb, *pos_w, *pos_b, *start;
  const float* code_emb[kNK];
  const float *d1_w[kNK], *d1_b[kNK], *d2_w[kNK], *d2_b[kNK];
  const unsigned short *d1_h[kNK] = {}, *d2_h[kNK] = {};
  bool bf16_writer = true;   // MM_MITHI_FP32_WRITER=1 keeps fp32 weight reads (same results)
  const unsigned short* bf16_of(const float* host, size_t n);
  int abs_classes[kNK], rel_classes[kNK];
  unsigned char pause_tab[256];
  int breath_id = 0;
  float writer_temp = 0.7f, voicing_temp = 0.f, pitch_shift = 0.6f;
  int edge_max = 2, max_phonemes = 400;
  unsigned long long default_seed = 0;
  // IndicBERT
  const float *b_word, *b_pos, *b_type, *b_eln_g, *b_eln_b, *b_map_w, *b_map_b;
  const float *b_qkv_w, *b_qkv_b, *b_dense_w, *b_dense_b, *b_aln_g, *b_aln_b, *b_ffn_w, *b_ffn_b, *b_ffo_w, *b_ffo_b,
      *b_fln_g, *b_fln_b;
  int bert_layers = 12, bert_heads = 12;
  // Kokoro text encoder
  const float* te_emb;
  ConvW te_conv[3];
  const float *te_ln_g[3], *te_ln_b[3];
  ConvW te_gin;        // W_ih fwd|bwd as a K=1 conv, bias = b_ih + b_hh
  float* te_whh = nullptr;
  // decoder
  const float *f0c_w, *f0c_b, *nc_w, *nc_b;
  ConvW asr_res;
  AdaBlk encode, dec[4];
  // generator
  const float *src_lw, *src_lb;
  float* nc0_w = nullptr;  // noise_convs[0] weights (plain [256][22][12])
  const float* nc0_b;
  ConvW nc1, ups[2], conv_post;
  ResBlk1 noise_res[2], resblocks[6];
  const float* stft_win;
  // style fc (all AdaIN layers concatenated): [n_fc][128]
  float *fc_w = nullptr, *fc_b = nullptr;
  int n_fc = 0;
  const float* voice_pack[8];     // device [rows][256] per voice
  int sm_count = 28, max_threads_per_sm = 1536;

 private:
  std::string map_pack(const std::string& path);
  bool build(std::string* err);
  ConvW conv(const std::string& pfx, int dil, int pad, bool transposed, bool has_bias, std::string* err);
  AdaIN adain(const std::string& pfx, std::vector<float>& fcw, std::vector<float>& fcb);
  std::map<std::string, Tensor> w_;
  std::vector<std::string> voices_, wlangs_;
  std::vector<int> voice_rows_;
  std::string pack_sha_;
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::vector<void*> dev_allocs_;
  Options opt_;
};

// ------------------------------------------------------------------------------------------- prefill + writer
class Writer {
 public:
  explicit Writer(Model* m);
  ~Writer();
  bool init(std::string* err);
  // Prefill a batch of pieces into the given free slots (one ragged pass), then mark them active.
  void admit(const std::vector<const PieceIn*>& pieces, const std::vector<int>& slots, const std::vector<int>& spk,
             const std::vector<int>& lang, const std::vector<unsigned long long>& seeds);
  // Run n steps for rows [0, bucket(max_active+1)).
  void steps(int n, int max_slot);
  // Copy row flags to host (async) and wait; returns slots that finished since the last poll.
  std::vector<int> poll_finished();
  void read_codes(int slot, PieceCodes* out);
  void release(int slot);
  void deactivate(int slot);    // cancellation
  cudaStream_t stream() const { return st_; }
  // debug: H of a slot (enc_len x 384), for parity
  void read_H(int slot, int E, std::vector<float>* out);
  void read_wv(std::vector<float>* out, int* W);   // word vectors of the last admitted batch's first piece

 private:
  void capture_or_run(int bucket);
  void step_body(int B);
  Model* m_;
  cudaStream_t st_ = nullptr;
  mk::StepState ss_{};
  // device buffers
  float *Hs_ = nullptr, *Ks_[4] = {}, *Vs_[4] = {}, *cK_[4] = {}, *cV_[4] = {};
  float *x_ = nullptr, *h_ = nullptr, *qkv_ = nullptr, *a_ = nullptr, *f_ = nullptr, *hid_ = nullptr, *logit_ = nullptr;
  int *lenself_ = nullptr, *enclen_ = nullptr;
  // prefill scratch
  float *pb_x_ = nullptr, *pb_h_ = nullptr, *pb_qkv_ = nullptr, *pb_a_ = nullptr, *pb_f_ = nullptr, *pb_e_ = nullptr;
  float *pw_x_ = nullptr, *pw_h_ = nullptr, *pw_qkv_ = nullptr, *pw_a_ = nullptr, *pw_f_ = nullptr, *pw_y_ = nullptr;
  float *wv_ = nullptr, *wp_ = nullptr, *ckv_ = nullptr, *gemm_ws_ = nullptr;
  int* pint_ = nullptr;           // device int scratch for prefill index arrays
  int* hint_ = nullptr;           // pinned host mirror
  size_t pint_cap_ = 0;
  int last_W_ = 0;
  // host mirrors
  int *h_active_ = nullptr, *h_n_ = nullptr, *h_draws_ = nullptr;
  std::vector<int> was_active_;
  std::map<int, cudaGraphExec_t> graphs_;
  cudaEvent_t ev_ = nullptr;
  // fused LN+GEMV and head logits+decision: bit-identical but REFUTED for speed (B=1 0.450 vs 0.357 ms/step, B=32
  // 2.11 vs 1.51 ms: each warp's serial per-row chain grows more than the saved launches); MM_MITHI_FUSE=1 enables it
  bool fuse_ = false;
  // buckets with B <= lb_max_ use the last-block head decision (one launch fewer per head, same bytes). REFUTED for
  // speed (wbench B=1 0.342 vs 0.327 ms/step, B=2 0.473 vs 0.356: the decision waits for the slowest logits block plus
  // the ticket/fence), so off by default; MM_MITHI_LB_MAX=N enables it for B <= N
  int lb_max_ = 0;
  int* lb_counter_ = nullptr;
};

// ------------------------------------------------------------------------------------------- decoder
struct DecodeOut {
  std::vector<float> audio;     // float, [-1, 1] not clipped (synthesize clips the concatenation)
  double ms_host = 0, ms_te = 0, ms_dec = 0, ms_gen = 0;
};

class Decoder {
 public:
  explicit Decoder(Model* m, int priority = 0);
  ~Decoder();
  // codes -> audio for one piece. voice = voice index, n_ps = phoneme string length (pack row), seed + draws position
  // the generator RNG exactly as the reference after the writer.
  bool run(const PieceCodes& pc, int voice, int n_ps, unsigned long long seed, DecodeOut* out, std::string* err,
           std::map<std::string, std::vector<float>>* trace = nullptr);
  cudaStream_t stream() const { return st_; }

 private:
  float* buf(int i, size_t n);
  void ada_fold(const float* x, int C, int T, const AdaIN& a, float* sc, float* sh);
  void resblk(const ResBlk1& r, float* x, float* out, int L, float* t1, float* t2, float* sc, float* sh);
  void adablk(const AdaBlk& b, const float* x, int T, float* out, float* t1, float* t2, float* t3, float* sc,
              float* sh);
  void conv(const ConvW& w, const float* x, int lin, float* y, int lout, const float* res = nullptr,
            float out_scale = 1.f, int pre = 0, float slope = 0.f, long long y_cstride = 0, long long y_tstride = 0);
  Model* m_;
  cudaStream_t st_ = nullptr;
  std::vector<std::pair<float*, size_t>> bufs_;
  float* gb_ = nullptr;       // style fc output
  int* ibuf_ = nullptr;
  size_t ibuf_cap_ = 0;
  void* lstm_ws_ = nullptr;
  float* hpin_ = nullptr;
  size_t hpin_cap_ = 0;
  std::map<int, int> r2c_, c2r_;   // cuFFT plans per frame count (cufftHandle), like torch's plan cache
  // generator concurrency: B = source/noise path, C/D = 2 of the 3 resblocks per stage (MM_MITHI_DEC_STREAMS=1 off)
  cudaStream_t st2_ = nullptr, st3_ = nullptr, st4_ = nullptr, cur_ = nullptr;
  cudaEvent_t ev_[12] = {};
  bool multi_ = true;
  int plan(bool r2c, int frames);
  bool use_cufft_ = true;
};

// host decode(): P5 codes -> dur, f0 (with pitch shift), energy  (prosody.py:37-56, tts.py:83-85)
void host_decode(const PieceCodes& pc, int edge_max, float pitch_shift, std::vector<int>* dur, std::vector<float>* f0,
                 std::vector<float>* en);

}  // namespace mithi_cuda
