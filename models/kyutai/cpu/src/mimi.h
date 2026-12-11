// Mimi decoder (Kyutai codec) in C++, streaming, batched over rows with per-row (per-slot) state:
// RVQ decode -> depthwise ConvTranspose upsample x2 -> 8-layer causal transformer (context 250, RoPE)
// -> SEANet decoder (conv, 4 x [ELU, ConvTranspose, residual block], ELU, conv) -> 1920 samples per frame.
// fp32 throughout (the reference's Mimi runs fp32 on CPU). Activations are token-major [cols][C] with
// cols = (row, time); every conv / linear is the NT GEMM (gemm_nt_f32_avx2.h: one 8-lane accumulator per output in
// k order + a fixed horizontal sum), so a row's PCM does not depend on the other rows in the call (batch invariance).
// Semantics follow moshi (pinned e6a55d27) modules/conv.py StreamingConv1d / StreamingConvTranspose1d,
// modules/transformer.py (RingKVCache, causal mask with context), modules/resample.py ConvTrUpsample1d.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "st.h"
#include "util.h"

namespace mm_kyutai {

class Mimi {
 public:
  // w: the Mimi checkpoint; aux: kyutai_aux.safetensors (codebooks as torch computes them).
  Mimi(const SafeTensors& w, const SafeTensors& aux, Pool* pool, int64_t max_slots, int64_t n_q = 32);
  void reset_slot(int64_t s);
  // codes [n][n_q] (one frame per row), slots[n] -> pcm [n][1920] (fp32, model scale)
  void decode(const int64_t* codes, const int64_t* slots, int64_t n, float* pcm);
  static constexpr int64_t kFrame = 1920;
  int64_t max_slots() const { return max_slots_; }

 private:
  struct Conv {      // StreamingConv1d, causal, constant pad: A = weight prepacked [cout][k*cin] (kk-major)
    std::vector<float> a;
    const float* b = nullptr;
    int64_t cin = 0, cout = 0, k = 0, dil = 1, tp = 0;
    std::vector<float> prev;  // [slot][tp][cin]
  };
  struct ConvTr {    // StreamingConvTranspose1d: A = W^T [cout*k][cin] (prepacked), partial [slot][cout][k-s]
    std::vector<float> a;
    const float* b = nullptr;
    int64_t cin = 0, cout = 0, k = 0, s = 0;
    std::vector<float> partial;  // [slot][k-s][cout]
  };
  struct TLayer {
    const float *ln1w, *ln1b, *ln2w, *ln2b, *ls1, *ls2, *in_proj, *out_proj, *lin1, *lin2;
    std::vector<float> kc, vc;  // [slot][cap][512]
  };
  void conv_fwd(Conv& c, const float* x, int64_t T, const int64_t* slots, int64_t n, float* y);
  void convtr_fwd(ConvTr& c, const float* x, int64_t T, const int64_t* slots, int64_t n, float* y);
  void resblock(Conv& a, Conv& b, float* x, int64_t C, int64_t T, const int64_t* slots, int64_t n);
  void gemm(const float* W, int64_t M, int64_t K, const float* X, int64_t N, float* Y);  // Y[N][M] = X[N][K].W^T
  void transformer(float* x, const int64_t* slots, int64_t n);

  Pool* pool_;
  int64_t max_slots_, n_q_;
  std::vector<const float*> codebooks_;   // [n_q] -> [2048][256]
  const float *proj_first_ = nullptr, *proj_rest_ = nullptr;  // [512][256]
  const float* up_w_ = nullptr;           // [512][1][4]
  std::vector<float> up_partial_;         // [slot][2][512]
  std::vector<TLayer> tl_;
  std::vector<int64_t> t_offset_;         // [slot] transformer position (= ring end offset)
  std::vector<float> rope_freq_;
  Conv conv0_, convf_;
  ConvTr tr_[4];
  Conv res_a_[4], res_b_[4];
  // per-stage profile (MM_MIMI_PROF=1 prints at destruction)
 public:
  ~Mimi();
  int64_t prof_[12] = {0};
  int64_t prof_calls_ = 0;
  bool prof_on_ = false;
 private:
  // scratch
  std::vector<float> s_col_, s_a_, s_b_, s_c_, s_d_;
};

}  // namespace mm_kyutai
