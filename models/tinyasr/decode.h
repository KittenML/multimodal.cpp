// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/model.rs): the stateless (+ LSTM / gated convolution) decoder, the joiner, RNN-T and TDT
// greedy and beam search, and the end-of-turn head. It runs on the host: its steps are small and one per token.
#pragma once

#include "context.h"
#include "host.h"
#include "model.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace tinyasr {

// The decoder's state after the tokens so far, and its projected output.
struct DecoderState {
  std::vector<uint32_t> ctx;  // the last `context` tokens
  std::vector<float> out, h, c;
  int lang = 0;
  int skip = 0;  // TDT: frames of the next chunk already jumped over
  int run = 0;   // TDT: zero-duration tokens in a row on the current frame
};

class Decoder {
 public:
  explicit Decoder(const Weights& w);

  DecoderState start(int lang) const;
  // Greedy decoding of e's frames, continuing from `dec`; frame numbers start at frame0.
  std::vector<Token> greedy(const Encoded& e, int lang, DecoderState& dec, uint32_t frame0) const;
  // Beam search of this width over a complete segment (greedy for beam 1). `context` biases the beam search.
  std::vector<Token> search(const Encoded& e, int lang, int beam, const ContextGraph* context = nullptr) const;
  // The context graph of a request in one language; empty when the text gives nothing to bias toward.
  std::optional<ContextGraph> context(int lang, const ContextText& text) const {
    return ContextGraph::make(w_.pieces, ids_[static_cast<size_t>(lang)], text);
  }
  bool has_head() const { return head_dim_ > 0; }
  // P(the speaker has finished) after e, given its tokens.
  float head(const Encoded& e, const std::vector<Token>& tokens) const;

 private:
  // A host matrix packed for panel_mm (host.h): rows in panels of 16; int8 codes keep one scale per row.
  struct Matrix {
    std::vector<int8_t> q;
    Wide8 wide;  // int8 rows on an ARM CPU with i8mm (then `q`, `w`, `scale` are empty)
    std::vector<float> w, scale, bias;  // `scale` and `bias` padded to whole panels; `w` for f32 weights
    int rows = 0, cols = 0;
    // y[j] = W x[j] + b for m <= 4 rows of x (cols each); y[j] is resized to `rows`.
    void apply(const float* const* x, int m, std::vector<float>* const* y) const;
    void apply(const float* x, std::vector<float>& y) const {
      std::vector<float>* out = &y;
      apply(&x, 1, &out);
    }
  };
  // Tensor `name`.w (+ .b): every row, or the rows `ids`.
  Matrix matrix(const std::string& name, bool bias = true, const std::vector<uint32_t>* ids = nullptr) const;
  void embedding(uint32_t id, float* out) const;  // row `id` of the decoder's embedding
  void decoder_y(const std::vector<uint32_t>& ctx, std::vector<float>& y) const;
  // The LSTM's input part W_ih emb(id) + b depends on the token alone: kept for the last 64 tokens advanced on.
  struct InputCache {
    std::vector<std::pair<uint32_t, std::vector<float>>> at;
    const std::vector<float>* find(uint32_t id) const;
  };
  void lstm_step(const float* x, std::vector<float>& h, std::vector<float>& c) const;
  void output(DecoderState* const* decs, size_t n) const;  // decoder outputs, the matrices shared by up to four
  void output(DecoderState& dec) const {
    DecoderState* d = &dec;
    output(&d, 1);
  }
  // decs[k] takes the token ids[k].
  void advance(DecoderState* const* decs, const uint32_t* ids, size_t n, InputCache& cache) const;
  void advance(DecoderState& dec, uint32_t id, InputCache& cache) const {
    DecoderState* d = &dec;
    advance(&d, &id, 1, cache);
  }
  // tanh(ep[i] + dec.out), then the language's output rows (and durations)
  void joint(const float* ep, const DecoderState& dec, std::vector<float>& h) const;
  // the language's output rows for n hypotheses' joint vectors at once
  void logits(int lang, const std::vector<std::vector<float>>& h, size_t n, std::vector<std::vector<float>>& out) const;
  std::vector<Token> greedy_tdt(const Encoded& e, int lang, DecoderState& dec, uint32_t frame0) const;
  std::vector<Token> beam_rnnt(const Encoded& e, int lang, int beam, const ContextGraph* context) const;
  std::vector<Token> beam_tdt(const Encoded& e, int lang, int beam, const ContextGraph* context) const;

  const Weights& w_;
  const int8_t* emb_q_ = nullptr;  // dim_ x vocab_: int8 codes with one scale per row, or f32
  const float *emb_w_ = nullptr, *emb_scale_ = nullptr;
  int dim_ = 0, vocab_ = 0, joint_dim_ = 0, hidden_ = 0, head_dim_ = 0, enc_dim_ = 0;
  std::vector<Matrix> out_;  // each language's output rows (in ids_ order)
  Matrix proj_dec_, dur_, ih_, hh_, lstm_proj_, c2_in_, c2_out_;
  Matrix he_, hd_, out0_, out2_, att_;
  const float* head_pos_ = nullptr;
  float lstm_gate_ = 0, c2_gate_ = 0;
  std::vector<std::vector<uint32_t>> ids_;  // each language's output tokens; the blank (0) first
};

}  // namespace tinyasr
