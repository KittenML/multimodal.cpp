// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (https://github.com/dkaraush/tinyasr, src/model.rs and src/zapformer.rs).
// The model file, and the Zipformer2 / Zapformer encoders as ggml graphs on the shared backend.
#pragma once

#include "audio.h"
#include "host.h"
#include "text.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tinyasr {

struct Config {
  bool zap = false;
  int n_stacks = 0, left = 0, chunk = 0, context = 0, n_langs = 0, shared = 0, lang_size = 0, first_block_all = 1;
  int conv2_k = 0, pos_dim = 0, out_ds = 2;
  std::vector<int> dim, layers, ds, heads, qd, vd, pd, kernel;
};

// The file: matrix and convolution weights on the backend in the file's types; everything the host reads as f32 (the
// decoder, joiner output, end-of-turn head, voice detector, and every vector).
// A matrix kept as the pack stores it: int8 codes with one scale per row.
struct Int8Matrix {
  std::vector<int8_t> q;
  std::vector<float> scale;
};

class Weights {
 public:
  Weights(const std::string& path, ggml_backend_t backend);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  Config cfg;
  std::vector<std::string> pieces;
  std::vector<Lang> langs;
  float vad_on = 0.5f, vad_off = 0.35f;
  VadWeights vad;
  std::string precision;

  ggml_tensor* tensor(const std::string& name) const;         // a backend weight; throws if absent
  const std::vector<float>& host(const std::string& name) const;  // throws if absent
  const Int8Matrix* int8(const std::string& name) const;  // a host matrix held as int8, else null (then host())
  // Frees the int8 codes but the embedding's, once the decoder has packed its matrices from them.
  void drop_codes() const {
    std::erase_if(int8_, [](const auto& m) { return m.first != "dec.emb"; });
  }
  const Wide8* wide(const std::string& name) const;        // an int8 graph matrix packed for the i8mm kernel, else null
  // A float matrix kept for panel_mm on a CPU backend, panel_pack()ed, else null (then tensor()): a linear layer's
  // out x in, or a front-end convolution's out x (9 in), channel fastest, then freq tap, then time tap.
  struct Panels {
    std::vector<float> w;
    int in = 0, out = 0;  // channels
  };
  const Panels* panels(const std::string& name) const;
  std::vector<int64_t> shape(const std::string& name) const;  // ggml order: ne0 (inputs) first
  bool has(const std::string& name) const { return shapes_.count(name) != 0; }

 private:
  ggml_context *ctx_ = nullptr, *repack_ctx_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr, repack_buffer_ = nullptr;
  std::map<std::string, ggml_tensor*> tensors_;
  std::map<std::string, std::vector<float>> host_;
  mutable std::map<std::string, Int8Matrix> int8_;  // drop_codes()
  std::map<std::string, Wide8> wide_;
  std::map<std::string, Panels> panels_;
  std::map<std::string, std::vector<int64_t>> shapes_;
};

// Encoder output: t frames of 40 ms, enc (t x enc_dim) and the joiner's projection of it (t x joiner_dim).
struct Encoded {
  int t = 0;
  std::vector<float> enc, ep;
};

struct LayerCache {
  std::vector<float> key, nonlin, val1, val2, conv1, conv2;
};

// What a stream carries from chunk to chunk. Zipformer2: the front end's 3 cached frames and every layer's left
// context. Zapformer: a sliding window of feature frames that each step encodes again.
struct EncoderState {
  std::vector<float> embed;
  std::vector<std::vector<LayerCache>> stacks;
  std::vector<float> zap_feats;
  int64_t processed = 0, chunks = 0;
};

// The encoder's compute state: one per thread that runs it.
class Encoder {
 public:
  Encoder(const Weights& w, ggml_backend_t backend);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Full context over t feature frames of 80 bins (t >= 16).
  Encoded full(const float* feats, int t, int lang);
  int window() const { return 2 * w_.cfg.chunk + 13; }  // feature frames one streaming step reads
  EncoderState start() const;
  // One streaming step over window() feature frames; returns the frames it adds, and their first frame's number.
  Encoded step(const float* feats, int lang, EncoderState& st, int64_t* frame0);

  int enc_dim() const { return enc_dim_; }
  bool on_cpu() const { return ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU; }

 private:
  Encoded run(const float* feats, int t, int lang, EncoderState* st, bool zap_chunked);

  const Weights& w_;
  ggml_backend_t backend_;
  ggml_gallocr_t alloc_;
  std::unique_ptr<uint8_t[]> meta_;  // graph headers, reused by every run; left unzeroed so unused pages stay unmapped
  size_t meta_size_ = 0;
  int enc_dim_ = 0;
};

}  // namespace tinyasr
