// S3Gen token-to-mel for Chatterbox Turbo on CPU, FP32 (X tier): input embedding, UpsampleConformerEncoder
// (6 + 4 conformer layers with espnet relative-position attention), encoder_proj, then the 2-step meanflow Euler
// solve with the ConditionalDecoder estimator. Same op order as the reference (chatterbox 0.1.7 flow.py /
// flow_matching.py / upsample_encoder.py); every heavy op runs on the render team (render_ops.cc).
#pragma once

#include <vector>

#include "common.h"

namespace vc::turbo_cpu {

class Flow {
 public:
  void load(const Pack& pk);
  // tokens: speech tokens + 3 silence tokens (the reference's flow input after the prompt). z: noise [80][T]
  // with T = 2 * (n_prompt + n), or nullptr to draw it from rng. mel out: [80][T - mel_len1] (channel-major,
  // as torch). mu_out (optional, tests): encoder_proj output [80][T].
  int infer(vcr* r, const int32_t* tokens, int n, const float* z, Rng* rng, std::vector<float>* mel,
            std::vector<float>* mu_out = nullptr);
  int n_prompt() const { return n_prompt_; }
  int mel_len1() const { return mel_len1_; }

 private:
  struct Layer {
    const float *nmha_w, *nmha_b, *nff_w, *nff_b, *pbu, *pbv;
    LinPtr qkv, pos, out, w1, w2;
  };
  struct Res {  // estimator CausalResnetBlock1D
    LinPtr c1, c2, res;
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    int cin, cout, tv_off;
  };
  struct TBlock {
    const float *n1_w, *n1_b, *n3_w, *n3_b;
    LinPtr qkv, out, ff1, ff2;
  };
  void encoder(vcr* r, const int32_t* tok, int T, Buf* h);
  void conformer(vcr* r, Layer& L, Buf& x, int T, const Buf& pp_in);
  void estimator(vcr* r, const float* X, int T, int step, float* dxdt);
  void resnet(vcr* r, Res& p, const float* X, int T, const float* tv, Buf* out);
  void tblock(vcr* r, TBlock& p, Buf& h, int T);
  void conv3(vcr* r, const vcr_lin* l, int k, const float* X, int T, int C, float* Y);

  const float* emb_ = nullptr;  // [vocab][512]
  int vocab_ = 0;
  std::vector<int32_t> prompt_tok_;
  const float* prompt_feat_ = nullptr;  // [mel_len1][80]
  int n_prompt_ = 0, mel_len1_ = 0;
  const float* spks_ = nullptr;  // [80]
  const float* pe_ = nullptr;    // [2*maxlen-1][512] espnet rel-pos table
  int pe_rows_ = 0;
  LinPtr embed_lin_, upembed_lin_, pre1_, pre2_, upconv_, proj_;
  const float *embed_ln_w_, *embed_ln_b_, *upembed_ln_w_, *upembed_ln_b_, *after_w_, *after_b_;
  std::vector<Layer> enc_, up_;
  // estimator
  Res down_res_, up_res_;
  std::vector<TBlock> down_t_, up_t_;
  std::vector<Res> mid_res_;
  std::vector<std::vector<TBlock>> mid_t_;
  LinPtr ds_, us_, final_c_, est_proj_;
  const float *final_ln_w_, *final_ln_b_;
  const float* tv_ = nullptr;  // [2][tv_total]
  int tv_total_ = 0;
};

}  // namespace vc::turbo_cpu
