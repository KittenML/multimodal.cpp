// mc_model.cu - Mithi v1 Flash CUDA backend: weights, prefill, batched writer, decoder. See mc_model.h.
#include "mc_model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include <cufft.h>

#include "vck/vck.h"
#include "../gpu_weights.h"

#define CK(x)                                                                                                    \
  do {                                                                                                           \
    cudaError_t e_ = (x);                                                                                        \
    if (e_ != cudaSuccess)                                                                                       \
      throw std::runtime_error(std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" +        \
                               std::to_string(__LINE__));                                                        \
  } while (0)
#define VK(x)                                                                                                    \
  do {                                                                                                           \
    int r_ = (x);                                                                                                \
    if (r_ != 0) throw std::runtime_error("vck error " + std::to_string(r_) + " at " + std::to_string(__LINE__)); \
  } while (0)

namespace mithi_cuda {

using json = nlohmann::json;

namespace {
template <class T>
T* dalloc(size_t n) {
  void* p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// ============================================================================================= Model
Model::~Model() {
  for (void* p : dev_allocs_) cudaFree(p);
  if (map_) munmap(map_, map_size_);
}

Tensor& Model::T(const std::string& name) {
  auto it = w_.find(name);
  if (it == w_.end()) throw std::runtime_error("mithi pack: missing tensor " + name);
  return it->second;
}

// A pack converted on this computer (tools/convert_pack.py): maps it, points w_ into the mapping, returns its settings.
std::string Model::map_pack(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open pack " + path);
  struct stat sb {};
  fstat(fd, &sb);
  map_size_ = (size_t)sb.st_size;
  map_ = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    throw std::runtime_error("mmap failed");
  }
  const char* base = static_cast<const char*>(map_);
  if (map_size_ < 16 || std::memcmp(base, "VCMP1\0\0\0", 8) != 0) throw std::runtime_error("not a VCMP1 pack");
  uint64_t hlen = 0;
  std::memcpy(&hlen, base + 8, 8);
  json hdr = json::parse(std::string(base + 16, base + 16 + hlen));
  const size_t data0 = (16 + hlen + 63) / 64 * 64;
  if (hdr["meta"].contains("pack_sha256")) pack_sha_ = hdr["meta"]["pack_sha256"].get<std::string>();
  for (auto it = hdr["tensors"].begin(); it != hdr["tensors"].end(); ++it) {
    Tensor t;
    for (auto& d : (*it)["shape"]) t.shape.push_back(d.get<int64_t>());
    t.h = reinterpret_cast<const float*>(base + data0 + (*it)["offset"].get<size_t>());
    w_[it.key()] = t;
  }
  return hdr["meta"].dump();
}

bool Model::load(const std::string& pack, const std::string& weights, const Options& opt, std::string* err) {
  opt_ = opt;
  try {
    CK(cudaSetDevice(opt.device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, opt.device));
    sm_count = prop.multiProcessorCount;
    max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    json meta;
    mithi::GpuTensors host;  // of a GGUF: read only until build() has copied what it needs
    if (weights.empty()) {
      meta = json::parse(map_pack(pack));
    } else {
      meta = mithi::read_manifest(pack);
      mithi::GgufPack gguf(weights);
      host = mithi::cuda_tensors(gguf, pack, meta);
      for (auto& [name, t] : host) {
        w_[name].shape = t.shape;
        w_[name].h = t.v.data();
      }
    }
    size_t total = 0;
    for (const auto& kv : w_) total += (kv.second.numel() + 63) / 64 * 64;
    float* dev = dalloc<float>(total);
    dev_allocs_.push_back(dev);
    size_t o = 0;
    for (auto& kv : w_) {
      kv.second.d = dev + o;
      CK(cudaMemcpy(kv.second.d, kv.second.h, kv.second.numel() * 4, cudaMemcpyHostToDevice));
      o += (kv.second.numel() + 63) / 64 * 64;
    }
    for (auto& v : meta["voices"]) voices_.push_back(v.get<std::string>());
    for (auto& v : meta["writer_langs"]) wlangs_.push_back(v.get<std::string>());
    const json& st = meta["settings"];
    writer_temp = st["writer_temp"].get<float>();
    voicing_temp = st["voicing_temp"].get<float>();
    pitch_shift = st["pitch_shift"].get<float>();
    edge_max = st["edge_max"].get<int>();
    max_phonemes = st["max_phonemes_per_piece"].get<int>();
    default_seed = st["seed"].get<unsigned long long>();
    std::memset(pause_tab, 0, sizeof pause_tab);
    for (auto& p : meta["pause_ids"]) pause_tab[p.get<int>() & 255] = 1;
    breath_id = meta["breath_id"].get<int>();
    for (int k = 0; k < kNK; ++k) {
      abs_classes[k] = meta["abs_classes"][k].get<int>();
      rel_classes[k] = meta["rel_classes"][k].get<int>();
    }
    if (writer_temp <= 0.f) throw std::runtime_error("writer_temp must be > 0");
    if (std::abs(st["writer_top_p"].get<float>() - 1.0f) > 0 || voicing_temp != 0.f)
      throw std::runtime_error("this build implements writer_top_p = 1.0 and voicing_temp = 0 (the shipped settings)");
    const bool ok = build(err);
    if (!host.empty())
      for (auto& kv : w_) kv.second.h = nullptr;
    return ok;
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
}

const unsigned short* Model::bf16_of(const float* host, size_t n) {
  std::vector<unsigned short> v(n);
  for (size_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, host + i, 4);
    if (u & 0xffffu) return nullptr;   // not a bf16 value: keep fp32 for this matrix
    v[i] = (unsigned short)(u >> 16);
  }
  unsigned short* d = dalloc<unsigned short>(n);
  dev_allocs_.push_back(d);
  CK(cudaMemcpy(d, v.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}

ConvW Model::conv(const std::string& pfx, int dil, int pad, bool transposed, bool has_bias, std::string*) {
  ConvW c;
  Tensor& w = T(pfx + ".weight");
  c.K = (int)w.shape[2];
  c.dil = dil;
  c.pad = pad;
  c.transposed = transposed ? 1 : 0;
  std::vector<float> packed;
  if (!transposed) {
    c.cout = (int)w.shape[0];
    c.cin = (int)w.shape[1];
    packed.resize(vck_conv1d_packed_floats(c.cin, c.cout, c.K));
    vck_conv1d_pack(w.h, c.cin, c.cout, c.K, packed.data());
  } else {
    c.cin = (int)w.shape[0];
    c.cout = (int)w.shape[1];
    packed.resize(vck_convt1d_packed_floats(c.cin, c.cout, c.K, dil));
    vck_convt1d_pack(w.h, c.cin, c.cout, c.K, dil, packed.data());
  }
  c.wp = dalloc<float>(packed.size());
  dev_allocs_.push_back(c.wp);
  CK(cudaMemcpy(c.wp, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice));
  c.bias = has_bias ? T(pfx + ".bias").d : nullptr;
  return c;
}

AdaIN Model::adain(const std::string& pfx, std::vector<float>& fcw, std::vector<float>& fcb) {
  AdaIN a;
  Tensor& fw = T(pfx + ".fc.weight");   // [2C][128]
  Tensor& fb = T(pfx + ".fc.bias");
  a.C = (int)fw.shape[0] / 2;
  a.off = (int)fcb.size();
  fcw.insert(fcw.end(), fw.h, fw.h + fw.numel());
  fcb.insert(fcb.end(), fb.h, fb.h + fb.numel());
  a.w_in = T(pfx + ".norm.weight").d;
  a.b_in = T(pfx + ".norm.bias").d;
  return a;
}

bool Model::build(std::string* err) {
  // ---- writer
  auto P = [&](const std::string& n) { return (const float*)T(n).d; };
  const std::string W = "writer.";
  for (int l = 0; l < 4; ++l) {
    for (int dec = 0; dec < 2; ++dec) {
      WLayer& L = dec ? dec_[l] : enc_[l];
      const std::string p = W + (dec ? "dec" : "enc") + ".layers." + std::to_string(l) + ".";
      L.ln1g = P(p + "norm1.weight"); L.ln1b = P(p + "norm1.bias");
      L.ln2g = P(p + "norm2.weight"); L.ln2b = P(p + "norm2.bias");
      L.qkv_w = P(p + "self_attn.in_proj_weight"); L.qkv_b = P(p + "self_attn.in_proj_bias");
      L.o_w = P(p + "self_attn.out_proj.weight"); L.o_b = P(p + "self_attn.out_proj.bias");
      L.f1_w = P(p + "linear1.weight"); L.f1_b = P(p + "linear1.bias");
      L.f2_w = P(p + "linear2.weight"); L.f2_b = P(p + "linear2.bias");
      if (dec) {
        L.ln3g = P(p + "norm3.weight"); L.ln3b = P(p + "norm3.bias");
        const float* ipw = P(p + "multihead_attn.in_proj_weight");
        const float* ipb = P(p + "multihead_attn.in_proj_bias");
        L.cq_w = ipw; L.cq_b = ipb;
        L.ckv_w = ipw + (size_t)kD * kD; L.ckv_b = ipb + kD;     // rows [D, 3D): K then V
        L.co_w = P(p + "multihead_attn.out_proj.weight"); L.co_b = P(p + "multihead_attn.out_proj.bias");
      }
    }
  }
  // bf16 copies of the per-step writer weights (exact: every value must be a bf16 number, else fp32 stays in use)
  if (const char* e = std::getenv("MM_MITHI_FP32_WRITER")) bf16_writer = std::string(e) != "1";
  if (bf16_writer) {
    for (int l = 0; l < 4; ++l) {
      const std::string p = W + "dec.layers." + std::to_string(l) + ".";
      WLayer& L = dec_[l];
      Tensor& sa = T(p + "self_attn.in_proj_weight");
      Tensor& ca = T(p + "multihead_attn.in_proj_weight");
      L.qkv_h = bf16_of(sa.h, sa.numel());
      L.o_h = bf16_of(T(p + "self_attn.out_proj.weight").h, (size_t)kD * kD);
      L.cq_h = bf16_of(ca.h, (size_t)kD * kD);
      L.co_h = bf16_of(T(p + "multihead_attn.out_proj.weight").h, (size_t)kD * kD);
      L.f1_h = bf16_of(T(p + "linear1.weight").h, (size_t)4 * kD * kD);
      L.f2_h = bf16_of(T(p + "linear2.weight").h, (size_t)4 * kD * kD);
    }
    for (int k = 0; k < kNK; ++k) {
      const std::string sk = std::to_string(k);
      Tensor& a = T(W + "depth." + sk + ".0.weight");
      Tensor& b = T(W + "depth." + sk + ".2.weight");
      d1_h[k] = bf16_of(a.h, a.numel());
      d2_h[k] = bf16_of(b.h, b.numel());
    }
  }
  enc_norm_g = P(W + "enc_norm.weight"); enc_norm_b = P(W + "enc_norm.bias");
  dec_norm_g = P(W + "dec_norm.weight"); dec_norm_b = P(W + "dec_norm.bias");
  tok_emb = P(W + "tok.weight"); word_w = P(W + "word.weight"); word_b = P(W + "word.bias");
  no_word = P(W + "no_word"); spk_emb = P(W + "spk.weight"); lang_emb = P(W + "lang.weight");
  pos_w = P(W + "enc_pos.weight"); pos_b = P(W + "enc_pos.bias"); start = P(W + "start");
  for (int k = 0; k < kNK; ++k) {
    const std::string s = std::to_string(k);
    code_emb[k] = P(W + "code_emb." + s + ".weight");
    d1_w[k] = P(W + "depth." + s + ".0.weight"); d1_b[k] = P(W + "depth." + s + ".0.bias");
    d2_w[k] = P(W + "depth." + s + ".2.weight"); d2_b[k] = P(W + "depth." + s + ".2.bias");
  }
  // ---- IndicBERT (ALBERT, one shared layer)
  const std::string B = "bert.";
  b_word = P(B + "embeddings.word_embeddings.weight");
  b_pos = P(B + "embeddings.position_embeddings.weight");
  b_type = P(B + "embeddings.token_type_embeddings.weight");
  b_eln_g = P(B + "embeddings.LayerNorm.weight"); b_eln_b = P(B + "embeddings.LayerNorm.bias");
  b_map_w = P(B + "encoder.embedding_hidden_mapping_in.weight");
  b_map_b = P(B + "encoder.embedding_hidden_mapping_in.bias");
  const std::string A = B + "encoder.albert_layer_groups.0.albert_layers.0.";
  {
    std::vector<float> qkvw, qkvb;
    for (const char* n : {"query", "key", "value"}) {
      Tensor& w = T(A + "attention." + n + ".weight");
      Tensor& b = T(A + "attention." + n + ".bias");
      qkvw.insert(qkvw.end(), w.h, w.h + w.numel());
      qkvb.insert(qkvb.end(), b.h, b.h + b.numel());
    }
    float* d = dalloc<float>(qkvw.size() + qkvb.size());
    dev_allocs_.push_back(d);
    CK(cudaMemcpy(d, qkvw.data(), qkvw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d + qkvw.size(), qkvb.data(), qkvb.size() * 4, cudaMemcpyHostToDevice));
    b_qkv_w = d;
    b_qkv_b = d + qkvw.size();
  }
  b_dense_w = P(A + "attention.dense.weight"); b_dense_b = P(A + "attention.dense.bias");
  b_aln_g = P(A + "attention.LayerNorm.weight"); b_aln_b = P(A + "attention.LayerNorm.bias");
  b_ffn_w = P(A + "ffn.weight"); b_ffn_b = P(A + "ffn.bias");
  b_ffo_w = P(A + "ffn_output.weight"); b_ffo_b = P(A + "ffn_output.bias");
  b_fln_g = P(A + "full_layer_layer_norm.weight"); b_fln_b = P(A + "full_layer_layer_norm.bias");
  // ---- Kokoro text encoder
  const std::string K = "kokoro.";
  te_emb = P(K + "text_encoder.embedding.weight");
  for (int i = 0; i < 3; ++i) {
    te_conv[i] = conv(K + "text_encoder.cnn." + std::to_string(i) + ".0", 1, 2, false, true, err);
    te_ln_g[i] = P(K + "text_encoder.cnn." + std::to_string(i) + ".1.gamma");
    te_ln_b[i] = P(K + "text_encoder.cnn." + std::to_string(i) + ".1.beta");
  }
  {
    const std::string L = K + "text_encoder.lstm.";
    Tensor& wf = T(L + "weight_ih_l0");
    Tensor& wb = T(L + "weight_ih_l0_reverse");
    const int H4 = (int)wf.shape[0], In = (int)wf.shape[1];  // 1024, 512
    std::vector<float> w((size_t)2 * H4 * In), bias(2 * H4);
    std::memcpy(w.data(), wf.h, wf.numel() * 4);
    std::memcpy(w.data() + wf.numel(), wb.h, wb.numel() * 4);
    const float* bif = T(L + "bias_ih_l0").h; const float* bhf = T(L + "bias_hh_l0").h;
    const float* bib = T(L + "bias_ih_l0_reverse").h; const float* bhb = T(L + "bias_hh_l0_reverse").h;
    for (int i = 0; i < H4; ++i) {
      bias[i] = bif[i] + bhf[i];
      bias[H4 + i] = bib[i] + bhb[i];
    }
    std::vector<float> packed(vck_conv1d_packed_floats(In, 2 * H4, 1));
    vck_conv1d_pack(w.data(), In, 2 * H4, 1, packed.data());
    te_gin.cin = In; te_gin.cout = 2 * H4; te_gin.K = 1; te_gin.dil = 1; te_gin.pad = 0;
    float* d = dalloc<float>(packed.size() + bias.size());
    dev_allocs_.push_back(d);
    CK(cudaMemcpy(d, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d + packed.size(), bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    te_gin.wp = d;
    te_gin.bias = d + packed.size();
    std::vector<float> whh((size_t)2 * H4 * (H4 / 4));
    Tensor& hf = T(L + "weight_hh_l0");
    Tensor& hb = T(L + "weight_hh_l0_reverse");
    std::memcpy(whh.data(), hf.h, hf.numel() * 4);
    std::memcpy(whh.data() + hf.numel(), hb.h, hb.numel() * 4);
    std::vector<float> wpk(vck_lstm_packed_floats(H4 / 4, 2));
    vck_lstm_pack(whh.data(), H4 / 4, 2, wpk.data());
    te_whh = dalloc<float>(wpk.size());
    dev_allocs_.push_back(te_whh);
    CK(cudaMemcpy(te_whh, wpk.data(), wpk.size() * 4, cudaMemcpyHostToDevice));
  }
  // ---- decoder
  std::vector<float> fcw, fcb;
  const std::string D = K + "decoder.";
  f0c_w = P(D + "F0_conv.weight"); f0c_b = P(D + "F0_conv.bias");
  nc_w = P(D + "N_conv.weight"); nc_b = P(D + "N_conv.bias");
  asr_res = conv(D + "asr_res.0", 1, 0, false, true, err);
  auto ada_blk = [&](const std::string& p, bool up) {
    AdaBlk b;
    b.conv1 = conv(p + ".conv1", 1, 1, false, true, err);
    b.conv2 = conv(p + ".conv2", 1, 1, false, true, err);
    b.cin = b.conv1.cin;
    b.cout = b.conv1.cout;
    b.upsample = up;
    b.learned_sc = b.cin != b.cout;
    if (b.learned_sc) b.sc = conv(p + ".conv1x1", 1, 0, false, false, err);
    b.n1 = adain(p + ".norm1", fcw, fcb);
    b.n2 = adain(p + ".norm2", fcw, fcb);
    if (up) {
      b.pool_w = P(p + ".pool.weight");
      b.pool_b = P(p + ".pool.bias");
    }
    return b;
  };
  encode = ada_blk(D + "encode", false);
  for (int i = 0; i < 4; ++i) dec[i] = ada_blk(D + "decode." + std::to_string(i), i == 3);
  // ---- generator
  const std::string G = D + "generator.";
  src_lw = P(G + "m_source.l_linear.weight"); src_lb = P(G + "m_source.l_linear.bias");
  nc0_w = T(G + "noise_convs.0.weight").d; nc0_b = P(G + "noise_convs.0.bias");
  nc1 = conv(G + "noise_convs.1", 1, 0, false, true, err);
  ups[0] = conv(G + "ups.0", 10, 5, true, true, err);
  ups[1] = conv(G + "ups.1", 6, 3, true, true, err);
  conv_post = conv(G + "conv_post", 1, 3, false, true, err);
  auto rb = [&](const std::string& p, int ksz) {
    ResBlk1 r;
    const int dl[3] = {1, 3, 5};
    for (int j = 0; j < 3; ++j) {
      const std::string s = std::to_string(j);
      r.c1[j] = conv(p + ".convs1." + s, dl[j], (ksz * dl[j] - dl[j]) / 2, false, true, err);
      r.c2[j] = conv(p + ".convs2." + s, 1, (ksz - 1) / 2, false, true, err);
      r.n1[j] = adain(p + ".adain1." + s, fcw, fcb);
      r.n2[j] = adain(p + ".adain2." + s, fcw, fcb);
      for (int which = 0; which < 2; ++which) {
        Tensor& a = T(p + (which ? ".alpha2." : ".alpha1.") + s);
        const int C = (int)a.numel();
        std::vector<float> v(2 * C);
        for (int c = 0; c < C; ++c) {
          v[c] = a.h[c];
          v[C + c] = 1.0f / a.h[c];   // (1 / a) as the reference computes it (true division, rounded once)
        }
        float* d = dalloc<float>(2 * C);
        dev_allocs_.push_back(d);
        CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        (which ? r.a2 : r.a1)[j] = d;
        (which ? r.ia2 : r.ia1)[j] = d + C;
      }
    }
    r.C = r.c1[0].cin;
    r.K = ksz;
    return r;
  };
  noise_res[0] = rb(G + "noise_res.0", 7);
  noise_res[1] = rb(G + "noise_res.1", 11);
  const int rks[3] = {3, 7, 11};
  for (int i = 0; i < 6; ++i) resblocks[i] = rb(G + "resblocks." + std::to_string(i), rks[i % 3]);
  stft_win = P("stft.window");
  // style fc
  n_fc = (int)fcb.size();
  fc_w = dalloc<float>(fcw.size());
  fc_b = dalloc<float>(fcb.size());
  dev_allocs_.push_back(fc_w);
  dev_allocs_.push_back(fc_b);
  CK(cudaMemcpy(fc_w, fcw.data(), fcw.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(fc_b, fcb.data(), fcb.size() * 4, cudaMemcpyHostToDevice));
  for (size_t v = 0; v < voices_.size() && v < 8; ++v) {
    Tensor& t = T("voice." + voices_[v]);
    voice_pack[v] = t.d;
    voice_rows_.push_back((int)t.shape[0]);
  }
  mk::init_tables();
  CK(cudaDeviceSynchronize());
  return true;
}

// ============================================================================================= Writer
Writer::Writer(Model* m) : m_(m) {
  if (const char* e = std::getenv("MM_MITHI_FUSE")) fuse_ = std::string(e) == "1";
  if (const char* e = std::getenv("MM_MITHI_LB_MAX")) lb_max_ = std::atoi(e);
}

Writer::~Writer() {
  for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
  if (st_) cudaStreamDestroy(st_);
}

bool Writer::init(std::string* err) {
  try {
    int lo = 0, hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CK(cudaStreamCreateWithPriority(&st_, cudaStreamNonBlocking, m_->opt().writer_high_priority ? hi : lo));
    const size_t S = kSlots;
    Hs_ = dalloc<float>(S * kEmax * kD);
    for (int l = 0; l < 4; ++l) {
      Ks_[l] = dalloc<float>(S * kTmax * kD);
      Vs_[l] = dalloc<float>(S * kTmax * kD);
      cK_[l] = dalloc<float>(S * kEmax * kD);
      cV_[l] = dalloc<float>(S * kEmax * kD);
    }
    x_ = dalloc<float>(S * kD); h_ = dalloc<float>(S * kD); qkv_ = dalloc<float>(S * 3 * kD);
    a_ = dalloc<float>(S * kD); f_ = dalloc<float>(S * 4 * kD); hid_ = dalloc<float>(S * 256);
    logit_ = dalloc<float>(S * 256);
    lenself_ = dalloc<int>(S); enclen_ = dalloc<int>(S);
    lb_counter_ = dalloc<int>(16);
    CK(cudaMemset(lb_counter_, 0, 16 * 4));
    auto& s = ss_;
    s.active = dalloc<int>(S); s.tok = dalloc<int>(S); s.encpos = dalloc<int>(S); s.enc_len = enclen_;
    s.t = dalloc<int>(S); s.jrng = dalloc<int>(S); s.jtmp = dalloc<int>(S); s.prev_p5 = dalloc<int>(S);
    s.prev_e3 = dalloc<int>(S); s.row = dalloc<int>(S * 16); s.enc_ids = dalloc<int>(S * kEmax);
    s.codes_out = dalloc<int>(S * kTmax * 13); s.dec_ids_out = dalloc<int>(S * kTmax);
    s.dec_map_out = dalloc<int>(S * kTmax); s.n_out = dalloc<int>(S);
    s.seed = dalloc<unsigned long long>(S);
    s.prev_e = dalloc<float>(S * kD); s.esum = dalloc<float>(S * kD); s.acc = dalloc<float>(S * kD);
    unsigned char* pause = dalloc<unsigned char>(256);
    CK(cudaMemcpy(pause, m_->pause_tab, 256, cudaMemcpyHostToDevice));
    s.pause = pause;
    s.emax = kEmax; s.tmax = kTmax; s.breath_id = m_->breath_id;
    CK(cudaMemset(s.active, 0, S * 4));
    CK(cudaMemset(s.t, 0, S * 4));
    CK(cudaMemset(enclen_, 0, S * 4));
    CK(cudaMemset(s.encpos, 0, S * 4));
    CK(cudaMemset(s.tok, 0, S * 4));
    CK(cudaMemset(s.enc_ids, 0, S * kEmax * 4));
    CK(cudaMemset(s.jrng, 0, S * 4));
    CK(cudaMemset(s.seed, 0, S * 8));
    // prefill scratch (sized for a batch of up to 4096 writer tokens / 4096 BERT pieces)
    const size_t PT = 4096;
    pb_x_ = dalloc<float>(PT * kE); pb_h_ = dalloc<float>(PT * kE); pb_qkv_ = dalloc<float>(PT * 3 * kE);
    pb_a_ = dalloc<float>(PT * kE); pb_f_ = dalloc<float>(PT * 3072); pb_e_ = dalloc<float>(PT * 128);
    pw_x_ = dalloc<float>(PT * kD); pw_h_ = dalloc<float>(PT * kD); pw_qkv_ = dalloc<float>(PT * 3 * kD);
    pw_a_ = dalloc<float>(PT * kD); pw_f_ = dalloc<float>(PT * 4 * kD); pw_y_ = dalloc<float>(PT * kD);
    wv_ = dalloc<float>(PT * kE); wp_ = dalloc<float>(PT * kD); ckv_ = dalloc<float>(PT * 2 * kD);
    // split-K workspace for small prefill GEMMs: S (<= 12 for K = 3072) x M x N partials with M x N <= 256 x 3072
    gemm_ws_ = dalloc<float>((size_t)12 * 256 * 3072);
    mk::set_gemm_workspace(gemm_ws_, (size_t)12 * 256 * 3072);
    pint_cap_ = 64 * 1024;
    pint_ = dalloc<int>(pint_cap_);
    CK(cudaMallocHost(&hint_, pint_cap_ * 4));
    CK(cudaMallocHost(&h_active_, S * 4));
    CK(cudaMallocHost(&h_n_, S * 4));
    CK(cudaMallocHost(&h_draws_, S * 4));
    was_active_.assign(S, 0);
    CK(cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming));
    CK(cudaDeviceSynchronize());
    return true;
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
}

// One ragged prefill for P pieces. Layout of the int scratch (device + pinned host mirror):
//   bert: ids[Tb], off[P+1], seg[Tb], owner_global[Tb] (word row in the batch or -1)
//   writer: ids[Te], has[Te], wrow[Te], off[P+1], seg[Te], seg_spk[P], seg_lang[P]
void Writer::admit(const std::vector<const PieceIn*>& pieces, const std::vector<int>& slots,
                   const std::vector<int>& spk, const std::vector<int>& lang,
                   const std::vector<unsigned long long>& seeds) {
  const int P = (int)pieces.size();
  if (P == 0) return;
  std::vector<int> bids, boff{0}, bseg, bown, wid, whas, wrow, woff{0}, wseg, sspk, slang;
  int Wtot = 0;
  for (int p = 0; p < P; ++p) {
    const PieceIn& pc = *pieces[p];
    const int wbase = Wtot;
    if (pc.has_words) {
      for (size_t t = 0; t < pc.sp_ids.size(); ++t) {
        bids.push_back(pc.sp_ids[t]);
        bseg.push_back(p);
        bown.push_back(pc.sp_owner[t] >= 0 ? wbase + pc.sp_owner[t] : -1);
      }
      Wtot += pc.n_words;
    }
    boff.push_back((int)bids.size());
    for (size_t t = 0; t < pc.ids.size(); ++t) {
      wid.push_back(pc.ids[t]);
      const bool h = pc.has_words && pc.tok_word[t] >= 0;
      whas.push_back(h ? 1 : 0);
      wrow.push_back(h ? wbase + pc.tok_word[t] : 0);
      wseg.push_back(p);
    }
    woff.push_back((int)wid.size());
    sspk.push_back(spk[p]);
    slang.push_back(lang[p]);
  }
  const int Tb = (int)bids.size(), Te = (int)wid.size();
  if (Tb > 4096 || Te > 4096 || Wtot > 4096) throw std::runtime_error("prefill batch too large");
  std::vector<int> all;
  auto put = [&](const std::vector<int>& v) {
    const size_t o = all.size();
    all.insert(all.end(), v.begin(), v.end());
    return o;
  };
  const size_t o_bids = put(bids), o_boff = put(boff), o_bseg = put(bseg), o_bown = put(bown);
  const size_t o_wid = put(wid), o_whas = put(whas), o_wrow = put(wrow), o_woff = put(woff), o_wseg = put(wseg),
               o_sspk = put(sspk), o_slang = put(slang);
  if (all.size() > pint_cap_) throw std::runtime_error("prefill index scratch too small");
  std::memcpy(hint_, all.data(), all.size() * 4);
  cudaStream_t s = st_;
  CK(cudaMemcpyAsync(pint_, hint_, all.size() * 4, cudaMemcpyHostToDevice, s));
  const int* d = pint_;
  Model& M = *m_;
  static const bool wtrace = std::getenv("MM_MITHI_WTRACE") != nullptr;
  cudaEvent_t pe[4] = {};
  if (wtrace)
    for (auto& e : pe) {
      cudaEventCreate(&e);
    }
  if (wtrace) cudaEventRecord(pe[0], s);
  // ---- IndicBERT over every piece that has words
  if (Tb > 0) {
    mk::bert_embed(s, d + o_bids, d + o_boff, d + o_bseg, M.b_word, M.b_type, M.b_pos, pb_e_, Tb, 128);
    mk::layernorm(s, pb_e_, 128, pb_e_, 128, Tb, 128, M.b_eln_g, M.b_eln_b, 1e-12f);
    mk::gemm(s, pb_e_, 128, M.b_map_w, M.b_map_b, pb_x_, kE, Tb, kE, 128, mk::ACT_NONE);
    cudaEvent_t le[8] = {};
    const bool lt = wtrace && Tb > 0;
    if (lt) for (auto& e : le) cudaEventCreate(&e);
    for (int l = 0; l < M.bert_layers; ++l) {
      const bool rec = lt && l == 0;
      if (rec) cudaEventRecord(le[0], s);
      mk::gemm(s, pb_x_, kE, M.b_qkv_w, M.b_qkv_b, pb_qkv_, 3 * kE, Tb, 3 * kE, kE, mk::ACT_NONE);
      if (rec) cudaEventRecord(le[1], s);
      mk::attn_full(s, pb_qkv_, pb_a_, d + o_boff, d + o_bseg, Tb, kE, M.bert_heads);
      if (rec) cudaEventRecord(le[2], s);
      mk::gemm(s, pb_a_, kE, M.b_dense_w, M.b_dense_b, pb_h_, kE, Tb, kE, kE, mk::ACT_NONE, pb_x_, kE);
      if (rec) cudaEventRecord(le[3], s);
      mk::layernorm(s, pb_h_, kE, pb_h_, kE, Tb, kE, M.b_aln_g, M.b_aln_b, 1e-12f);   // attention_output
      if (rec) cudaEventRecord(le[4], s);
      mk::gemm(s, pb_h_, kE, M.b_ffn_w, M.b_ffn_b, pb_f_, 3072, Tb, 3072, kE, mk::ACT_GELU);
      if (rec) cudaEventRecord(le[5], s);
      mk::gemm(s, pb_f_, 3072, M.b_ffo_w, M.b_ffo_b, pb_x_, kE, Tb, kE, 3072, mk::ACT_NONE, pb_h_, kE);
      if (rec) cudaEventRecord(le[6], s);
      mk::layernorm(s, pb_x_, kE, pb_x_, kE, Tb, kE, M.b_fln_g, M.b_fln_b, 1e-12f);
      if (rec) cudaEventRecord(le[7], s);
    }
    if (lt) {
      cudaEventSynchronize(le[7]);
      float t[7];
      for (int i = 0; i < 7; ++i) cudaEventElapsedTime(&t[i], le[i], le[i + 1]);
      std::fprintf(stderr, "{\"wtrace\":\"bert_layer0\",\"qkv\":%.3f,\"attn\":%.3f,\"dense\":%.3f,\"ln1\":%.3f,\"ffn\":%.3f,\"ffo\":%.3f,\"ln2\":%.3f}\n",
                   t[0], t[1], t[2], t[3], t[4], t[5], t[6]);
      for (auto& e : le) cudaEventDestroy(e);
    }
    mk::word_pool(s, pb_x_, d + o_bown, Tb, wv_, Wtot, kE);
    mk::gemm(s, wv_, kE, M.word_w, M.word_b, wp_, kD, Wtot, kD, kE, mk::ACT_NONE);
  }
  last_W_ = Wtot;
  if (wtrace) cudaEventRecord(pe[1], s);
  // ---- writer.read over every piece
  mk::writer_embed_ex(s, d + o_wid, d + o_whas, d + o_wrow, M.tok_emb, wp_, M.no_word, M.spk_emb, M.lang_emb,
                      d + o_wseg, d + o_sspk, d + o_slang, pw_x_, Te, kD);
  mk::writer_pos(s, pw_x_, pw_y_, M.pos_w, M.pos_b, d + o_woff, d + o_wseg, Te, kD);
  float* x = pw_y_;
  for (int l = 0; l < 4; ++l) {
    const Model::WLayer& L = M.enc_[l];
    mk::layernorm(s, x, kD, pw_h_, kD, Te, kD, L.ln1g, L.ln1b, 1e-5f);
    mk::gemm(s, pw_h_, kD, L.qkv_w, L.qkv_b, pw_qkv_, 3 * kD, Te, 3 * kD, kD, mk::ACT_NONE);
    mk::attn_full(s, pw_qkv_, pw_a_, d + o_woff, d + o_wseg, Te, kD, 6);
    mk::gemm(s, pw_a_, kD, L.o_w, L.o_b, x, kD, Te, kD, kD, mk::ACT_NONE, x, kD);
    mk::layernorm(s, x, kD, pw_h_, kD, Te, kD, L.ln2g, L.ln2b, 1e-5f);
    mk::gemm(s, pw_h_, kD, L.f1_w, L.f1_b, pw_f_, 4 * kD, Te, 4 * kD, kD, mk::ACT_RELU);
    mk::gemm(s, pw_f_, 4 * kD, L.f2_w, L.f2_b, x, kD, Te, kD, 4 * kD, mk::ACT_NONE, x, kD);
  }
  mk::layernorm(s, x, kD, pw_h_, kD, Te, kD, M.enc_norm_g, M.enc_norm_b, 1e-5f);   // H (all pieces)
  if (wtrace) cudaEventRecord(pe[2], s);
  // ---- per piece: H and cross K/V into the slot, row state
  std::vector<int> hrow(P * 16);
  for (int p = 0; p < P; ++p) {
    const int sl = slots[p], t0 = woff[p], E = woff[p + 1] - woff[p];
    if (E > kEmax) throw std::runtime_error("piece longer than kEmax");
    CK(cudaMemcpyAsync(Hs_ + (size_t)sl * kEmax * kD, pw_h_ + (size_t)t0 * kD, (size_t)E * kD * 4,
                       cudaMemcpyDeviceToDevice, s));
  }
  for (int l = 0; l < 4; ++l) {
    const Model::WLayer& L = M.dec_[l];
    mk::gemm(s, pw_h_, kD, L.ckv_w, L.ckv_b, ckv_, 2 * kD, Te, 2 * kD, kD, mk::ACT_NONE);
    for (int p = 0; p < P; ++p) {
      const int sl = slots[p], t0 = woff[p], E = woff[p + 1] - woff[p];
      CK(cudaMemcpy2DAsync(cK_[l] + (size_t)sl * kEmax * kD, kD * 4, ckv_ + (size_t)t0 * 2 * kD, 2 * kD * 4, kD * 4,
                           E, cudaMemcpyDeviceToDevice, s));
      CK(cudaMemcpy2DAsync(cV_[l] + (size_t)sl * kEmax * kD, kD * 4, ckv_ + (size_t)t0 * 2 * kD + kD, 2 * kD * 4,
                           kD * 4, E, cudaMemcpyDeviceToDevice, s));
    }
  }
  // row state: one small upload per slot (ids, scalars), prev_e = start
  for (int p = 0; p < P; ++p) {
    const int sl = slots[p], E = woff[p + 1] - woff[p];
    const PieceIn& pc = *pieces[p];
    CK(cudaMemcpyAsync(ss_.enc_ids + (size_t)sl * kEmax, d + o_wid + woff[p], (size_t)E * 4,
                       cudaMemcpyDeviceToDevice, s));
    int* hv = hrow.data() + p * 16;
    hv[0] = 1;            // active
    hv[1] = pc.ids[0];    // tok
    hv[2] = 0;            // encpos
    hv[3] = E;            // enc_len
    hv[4] = 0;            // t
    hv[5] = 0;            // jrng
    hv[6] = kRefP;
    hv[7] = kRefE;
    CK(cudaMemcpyAsync(m_->start == nullptr ? nullptr : ss_.prev_e + (size_t)sl * kD, M.start, kD * 4,
                       cudaMemcpyDeviceToDevice, s));
  }
  // scatter the scalars (pinned staging after the index block)
  int* stage = hint_ + all.size();
  if (all.size() + P * 16 + P * 2 > pint_cap_) throw std::runtime_error("row staging too small");
  std::memcpy(stage, hrow.data(), P * 16 * 4);
  unsigned long long* sd = reinterpret_cast<unsigned long long*>(stage + P * 16 + ((P * 16) & 1));
  for (int p = 0; p < P; ++p) sd[p] = seeds[p];
  for (int p = 0; p < P; ++p) {
    const int sl = slots[p];
    const int* hv = stage + p * 16;
    CK(cudaMemcpyAsync(ss_.active + sl, hv + 0, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.tok + sl, hv + 1, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.encpos + sl, hv + 2, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(enclen_ + sl, hv + 3, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.t + sl, hv + 4, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.jrng + sl, hv + 5, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.prev_p5 + sl, hv + 6, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.prev_e3 + sl, hv + 7, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.n_out + sl, hv + 4, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(ss_.seed + sl, sd + p, 8, cudaMemcpyHostToDevice, s));
    was_active_[sl] = 1;
  }
  // the pinned staging is reused by the next admit: make sure these copies have been consumed
  if (wtrace) cudaEventRecord(pe[3], s);
  CK(cudaStreamSynchronize(s));
  if (wtrace) {
    float a = 0, b = 0, c = 0;
    cudaEventElapsedTime(&a, pe[0], pe[1]);
    cudaEventElapsedTime(&b, pe[1], pe[2]);
    cudaEventElapsedTime(&c, pe[2], pe[3]);
    std::fprintf(stderr, "{\"wtrace\":\"prefill\",\"Tb\":%d,\"Te\":%d,\"bert_ms\":%.3f,\"enc_ms\":%.3f,\"kv_state_ms\":%.3f}\n",
                 Tb, Te, a, b, c);
    for (auto& e : pe) cudaEventDestroy(e);
  }
}

static void gemv(cudaStream_t s, const float* X, int ldx, const float* W, const unsigned short* Wh, const float* b,
                 float* Y, int ldy, int M, int N, int K, int act, const float* R = nullptr, int ldr = 0) {
  if (Wh) mk::gemv_rows_bf16(s, X, ldx, Wh, b, Y, ldy, M, N, K, act, R, ldr);
  else mk::gemv_rows(s, X, ldx, W, b, Y, ldy, M, N, K, act, R, ldr);
}

void Writer::step_body(int B) {
  cudaStream_t s = st_;
  Model& M = *m_;
  // profiling only (wbench): MM_MITHI_STEP_SKIP=layers|heads|attn drops that part of the step (outputs invalid)
  static const std::string skip = std::getenv("MM_MITHI_STEP_SKIP") ? std::getenv("MM_MITHI_STEP_SKIP") : "";
  mk::step_len(s, ss_, lenself_, B);
  mk::step_input(s, ss_, Hs_, M.tok_emb, x_, B, kD);
  for (int l = 0; l < (skip == "layers" ? 0 : 4); ++l) {
    const Model::WLayer& L = M.dec_[l];
    // self attention (KV cache append at t)
    if (fuse_ && L.qkv_h) {
      mk::gemv_ln_rows_bf16(s, x_, kD, L.ln1g, L.ln1b, 1e-5f, L.qkv_h, L.qkv_b, qkv_, 3 * kD, B, 3 * kD, kD,
                            mk::ACT_NONE);
    } else {
      mk::layernorm(s, x_, kD, h_, kD, B, kD, L.ln1g, L.ln1b, 1e-5f);
      gemv(s, h_, kD, L.qkv_w, L.qkv_h, L.qkv_b, qkv_, 3 * kD, B, 3 * kD, kD, mk::ACT_NONE);
    }
    if (skip != "attn")
      mk::attn_step(s, qkv_, 3 * kD, Ks_[l], (long long)kTmax * kD, Vs_[l], (long long)kTmax * kD, lenself_, a_, kD,
                    B, kD, 6, qkv_ + kD, qkv_ + 2 * kD, 3 * kD, Ks_[l], Vs_[l]);
    gemv(s, a_, kD, L.o_w, L.o_h, L.o_b, x_, kD, B, kD, kD, mk::ACT_NONE, x_, kD);
    // cross attention over the piece's encoder memory
    if (fuse_ && L.cq_h) {
      mk::gemv_ln_rows_bf16(s, x_, kD, L.ln2g, L.ln2b, 1e-5f, L.cq_h, L.cq_b, qkv_, kD, B, kD, kD, mk::ACT_NONE);
    } else {
      mk::layernorm(s, x_, kD, h_, kD, B, kD, L.ln2g, L.ln2b, 1e-5f);
      gemv(s, h_, kD, L.cq_w, L.cq_h, L.cq_b, qkv_, kD, B, kD, kD, mk::ACT_NONE);
    }
    if (skip != "attn")
      mk::attn_step(s, qkv_, kD, cK_[l], (long long)kEmax * kD, cV_[l], (long long)kEmax * kD, enclen_, a_, kD, B, kD,
                    6, nullptr, nullptr, 0, nullptr, nullptr);
    gemv(s, a_, kD, L.co_w, L.co_h, L.co_b, x_, kD, B, kD, kD, mk::ACT_NONE, x_, kD);
    // feed forward
    if (fuse_ && L.f1_h) {
      mk::gemv_ln_rows_bf16(s, x_, kD, L.ln3g, L.ln3b, 1e-5f, L.f1_h, L.f1_b, f_, 4 * kD, B, 4 * kD, kD,
                            mk::ACT_RELU);
    } else {
      mk::layernorm(s, x_, kD, h_, kD, B, kD, L.ln3g, L.ln3b, 1e-5f);
      gemv(s, h_, kD, L.f1_w, L.f1_h, L.f1_b, f_, 4 * kD, B, 4 * kD, kD, mk::ACT_RELU);
    }
    gemv(s, f_, 4 * kD, L.f2_w, L.f2_h, L.f2_b, x_, kD, B, kD, 4 * kD, mk::ACT_NONE, x_, kD);
  }
  mk::layernorm(s, x_, kD, ss_.acc, kD, B, kD, M.dec_norm_g, M.dec_norm_b, 1e-5f);
  const float inv_temp = 1.0f / M.writer_temp;
  for (int k = 0; k < (skip == "heads" ? 0 : kNK); ++k) {
    gemv(s, ss_.acc, kD, M.d1_w[k], M.d1_h[k], M.d1_b[k], hid_, 256, B, 256, kD, mk::ACT_GELU);
    if (fuse_ && M.d2_h[k]) {
      mk::head_logits_decide(s, ss_, hid_, 256, M.d2_h[k], M.d2_b[k], k, M.rel_classes[k], M.code_emb[k], inv_temp, B,
                             kD);
    } else if (B <= lb_max_ && M.d2_h[k]) {
      mk::head_logits_lb(s, ss_, hid_, 256, M.d2_h[k], M.d2_b[k], logit_, 256, k, M.rel_classes[k], M.code_emb[k],
                         inv_temp, B, kD, lb_counter_);
    } else {
      gemv(s, hid_, 256, M.d2_w[k], M.d2_h[k], M.d2_b[k], logit_, 256, B, M.rel_classes[k], 256, mk::ACT_NONE);
      mk::head_decide(s, ss_, logit_, 256, k, M.rel_classes[k], M.code_emb[k], inv_temp, B, kD);
    }
  }
  mk::step_finish(s, ss_, B, kD);
}

static int bucket_of(int n) {
  static const int b[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64};
  for (int x : b)
    if (n <= x) return x;
  return kSlots;
}

void Writer::capture_or_run(int B) {
  if (!m_->opt().graphs) {
    step_body(B);
    return;
  }
  auto it = graphs_.find(B);
  if (it == graphs_.end()) {
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    step_body(B);
    CK(cudaStreamEndCapture(st_, &g));
    cudaGraphExec_t ge = nullptr;
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaGraphDestroy(g);
    it = graphs_.emplace(B, ge).first;
  }
  CK(cudaGraphLaunch(it->second, st_));
}

void Writer::steps(int n, int max_slot) {
  const int B = bucket_of(max_slot + 1);
  for (int i = 0; i < n; ++i) capture_or_run(B);
}

std::vector<int> Writer::poll_finished() {
  CK(cudaMemcpyAsync(h_active_, ss_.active, kSlots * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaMemcpyAsync(h_n_, ss_.n_out, kSlots * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaMemcpyAsync(h_draws_, ss_.jrng, kSlots * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaStreamSynchronize(st_));
  std::vector<int> done;
  for (int s = 0; s < kSlots; ++s)
    if (was_active_[s] && !h_active_[s]) {
      done.push_back(s);
      was_active_[s] = 0;
    }
  return done;
}

void Writer::read_codes(int slot, PieceCodes* out) {
  const int n = h_n_[slot];
  std::vector<int> codes((size_t)n * 13), ids(n);
  CK(cudaMemcpyAsync(codes.data(), ss_.codes_out + (size_t)slot * kTmax * 13, (size_t)n * 13 * 4,
                     cudaMemcpyDeviceToHost, st_));
  CK(cudaMemcpyAsync(ids.data(), ss_.dec_ids_out + (size_t)slot * kTmax, (size_t)n * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaStreamSynchronize(st_));
  out->dec_ids = ids;
  out->codes.resize(n);
  for (int t = 0; t < n; ++t)
    for (int k = 0; k < kNK; ++k) out->codes[t][k] = codes[(size_t)t * 13 + k];
  out->draws = h_draws_[slot];
}

void Writer::release(int slot) { was_active_[slot] = 0; }

void Writer::deactivate(int slot) {
  static const int zero = 0;
  CK(cudaMemcpyAsync(ss_.active + slot, &zero, 4, cudaMemcpyHostToDevice, st_));
  CK(cudaStreamSynchronize(st_));
  was_active_[slot] = 0;
}

void Writer::read_H(int slot, int E, std::vector<float>* out) {
  out->resize((size_t)E * kD);
  CK(cudaMemcpyAsync(out->data(), Hs_ + (size_t)slot * kEmax * kD, out->size() * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaStreamSynchronize(st_));
}

void Writer::read_wv(std::vector<float>* out, int* W) {
  *W = last_W_;
  out->resize((size_t)last_W_ * kE);
  CK(cudaMemcpyAsync(out->data(), wv_, out->size() * 4, cudaMemcpyDeviceToHost, st_));
  CK(cudaStreamSynchronize(st_));
}

// ============================================================================================= host decode()
// numpy.interp(np.arange(n), pos, points) with pos = (arange(k) + 0.5) / k * n - 0.5 (prosody.py:_interp)
static void np_interp_frames(const double* pts, int k, int n, std::vector<double>* out) {
  out->assign(n, 0.0);
  if (n == 0) return;
  std::vector<double> xp(k);
  for (int i = 0; i < k; ++i) xp[i] = ((double)i + 0.5) / (double)k * (double)n - 0.5;
  for (int i = 0; i < n; ++i) {
    const double x = (double)i;
    double r;
    if (x < xp[0]) r = pts[0];
    else if (x > xp[k - 1]) r = pts[k - 1];
    else {
      int j = 0;
      while (j + 1 < k && xp[j + 1] <= x) ++j;   // xp[j] <= x < xp[j+1]
      if (j == k - 1) r = pts[k - 1];
      else if (xp[j] == x) r = pts[j];
      else {
        const double slope = (pts[j + 1] - pts[j]) / (xp[j + 1] - xp[j]);
        r = slope * (x - xp[j]) + pts[j];
        if (std::isnan(r)) {
          r = slope * (x - xp[j + 1]) + pts[j + 1];
          if (std::isnan(r) && pts[j] == pts[j + 1]) r = pts[j];
        }
      }
    }
    (*out)[i] = r;
  }
}

void host_decode(const PieceCodes& pc, int edge_max, float pitch_shift, std::vector<int>* dur, std::vector<float>* f0,
                 std::vector<float>* en) {
  const int N = (int)pc.codes.size();
  // P5 layout: [dur, uv0, uv1, p1..p5, e1..e3] = absolute columns 0, 2..11
  std::vector<std::array<int, 11>> c(N);
  for (int t = 0; t < N; ++t) {
    c[t][0] = pc.codes[t][0];
    for (int j = 1; j < 11; ++j) c[t][j] = pc.codes[t][j + 1];
  }
  if (N > 0) {
    c[0][0] = std::min(c[0][0], edge_max);
    c[N - 1][0] = std::min(c[N - 1][0], edge_max);
  }
  dur->resize(N);
  long long tot = 0;
  for (int t = 0; t < N; ++t) {
    (*dur)[t] = c[t][0];
    tot += c[t][0];
  }
  const int n = (int)(2 * tot);
  f0->assign(n, 0.f);
  en->assign(n, 0.f);
  long long s = 0;
  std::vector<double> tmp;
  for (int t = 0; t < N; ++t) {
    const int d = c[t][0];
    if (d == 0) continue;
    const int a = (int)(2 * s), b = (int)(2 * (s + d));
    s += d;
    double ep[3];
    for (int j = 0; j < 3; ++j) ep[j] = -6.0 + 0.25 * (double)c[t][8 + j];
    np_interp_frames(ep, 3, b - a, &tmp);
    for (int i = 0; i < b - a; ++i) (*en)[a + i] = (float)tmp[i];
    bool none = false;
    for (int j = 0; j < 5; ++j) none |= c[t][3 + j] == 81;
    if (none) continue;
    const int v0 = a + std::min(c[t][1], b - a), v1 = b - std::min(c[t][2], b - a);
    if (v1 > v0) {
      double st[5];
      for (int j = 0; j < 5; ++j) st[j] = -10.0 + 0.5 * (double)c[t][3 + j];
      np_interp_frames(st, 5, v1 - v0, &tmp);
      for (int i = 0; i < v1 - v0; ++i) (*f0)[v0 + i] = (float)(100.0 * std::pow(2.0, tmp[i] / 12.0));
    }
  }
  const float shift = (float)std::pow(2.0, (double)pitch_shift / 12.0);   // np.float32(2 ** (pitch_shift / 12))
  for (auto& v : *f0) v = v * shift;
}

// ============================================================================================= Decoder
int Decoder::plan(bool r2c, int frames) {
  auto& cache = r2c ? r2c_ : c2r_;
  auto it = cache.find(frames);
  if (it != cache.end()) return it->second;
  if (cache.size() >= 64) {
    for (auto& kv : cache) cufftDestroy((cufftHandle)kv.second);
    cache.clear();
  }
  cufftHandle h;
  int n = 20;
  if (cufftPlanMany(&h, 1, &n, nullptr, 1, r2c ? 20 : 11, nullptr, 1, r2c ? 11 : 20, r2c ? CUFFT_R2C : CUFFT_C2R,
                    frames) != CUFFT_SUCCESS)
    throw std::runtime_error("cufftPlanMany failed");
  cufftSetStream(h, st_);
  cache[frames] = (int)h;
  return (int)h;
}

Decoder::Decoder(Model* m, int priority) : m_(m) {
  CK(cudaStreamCreateWithPriority(&st_, cudaStreamNonBlocking, priority));
  for (auto* x : {&st2_, &st3_, &st4_}) CK(cudaStreamCreateWithPriority(x, cudaStreamNonBlocking, priority));
  for (auto& e : ev_) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  cur_ = st_;
  if (const char* e = std::getenv("MM_MITHI_DEC_STREAMS")) multi_ = std::string(e) != "1";
  if (const char* e = std::getenv("MM_MITHI_DFT")) use_cufft_ = std::string(e) != "1";
  gb_ = dalloc<float>(m->n_fc);
  lstm_ws_ = dalloc<char>(vck_lstm_workspace_bytes(1, 256, 2));
}

Decoder::~Decoder() {
  for (auto& kv : r2c_) cufftDestroy((cufftHandle)kv.second);
  for (auto& kv : c2r_) cufftDestroy((cufftHandle)kv.second);
  for (auto& b : bufs_) cudaFree(b.first);
  cudaFree(gb_);
  cudaFree(ibuf_);
  cudaFree(lstm_ws_);
  if (hpin_) cudaFreeHost(hpin_);
  for (auto& e : ev_) cudaEventDestroy(e);
  for (auto x : {st2_, st3_, st4_}) if (x) cudaStreamDestroy(x);
  if (st_) cudaStreamDestroy(st_);
}

float* Decoder::buf(int i, size_t n) {
  if ((int)bufs_.size() <= i) bufs_.resize(i + 1, {nullptr, 0});
  auto& b = bufs_[i];
  if (b.second < n) {
    if (b.first) {
      for (auto x : {st_, st2_, st3_, st4_}) CK(cudaStreamSynchronize(x));
      cudaFree(b.first);
    }
    const size_t cap = n + n / 4 + 4096;
    b.first = dalloc<float>(cap);
    b.second = cap;
  }
  return b.first;
}

void Decoder::conv(const ConvW& w, const float* x, int lin, float* y, int lout, const float* res, float out_scale,
                   int pre, float slope, long long ycs, long long yts) {
  vck_conv1d_args a{};
  a.x = x;
  a.x_bstride = (long long)w.cin * lin;
  a.y = y;
  a.y_bstride = (long long)w.cout * lout;
  a.wp = w.wp;
  a.bias = w.bias;
  a.res = res;
  a.res_bstride = (long long)w.cout * lout;
  a.out_scale = out_scale;
  a.B = 1;
  a.cin = w.cin;
  a.cout = w.cout;
  a.lin = lin;
  a.lout = lout;
  a.K = w.K;
  a.dil = w.dil;
  a.pad = w.pad;
  a.transposed = w.transposed;
  a.pre = pre;
  a.slope = slope;
  a.y_cstride = ycs;
  a.y_tstride = yts;
  VK(vck_conv1d(&a, cur_));
}

void Decoder::ada_fold(const float* x, int C, int T, const AdaIN& a, float* sc, float* sh) {
  mk::adain_fold_affine(cur_, x, C, T, gb_ + a.off, gb_ + a.off + C, a.w_in, a.b_in, 1e-5f, sc, sh);
}

// AdaINResBlock1: x (C x L) -> out (may alias x). t1, t2: C x L scratch.
void Decoder::resblk(const ResBlk1& r, float* x, float* out, int L, float* t1, float* t2, float* sc, float* sh) {
  const int C = r.C;
  const float* cur = x;
  for (int j = 0; j < 3; ++j) {
    ada_fold(cur, C, L, r.n1[j], sc, sh);
    VK(vck_prologue_apply(cur, (long long)C * L, t1, (long long)C * L, 1, C, L, VCK_PRE_AFFINE_SNAKE, 0.f, r.a1[j],
                          r.ia1[j], sc, sh, cur_));
    conv(r.c1[j], t1, L, t2, L);
    ada_fold(t2, C, L, r.n2[j], sc, sh);
    VK(vck_prologue_apply(t2, (long long)C * L, t1, (long long)C * L, 1, C, L, VCK_PRE_AFFINE_SNAKE, 0.f, r.a2[j],
                          r.ia2[j], sc, sh, cur_));
    conv(r.c2[j], t1, L, out, L, cur);   // xt + x
    cur = out;
  }
}

// AdainResBlk1d: x (cin x T) -> out (cout x T or 2T)
void Decoder::adablk(const AdaBlk& b, const float* x, int T, float* out, float* t1, float* t2, float* t3, float* sc,
                     float* sh) {
  const float rs2 = 0.70710677f;   // torch.rsqrt(torch.tensor(2)) on the CPU
  const int To = b.upsample ? 2 * T : T;
  ada_fold(x, b.cin, T, b.n1, sc, sh);
  const float* y1in;
  if (!b.upsample) {
    VK(vck_prologue_apply(x, (long long)b.cin * T, t1, (long long)b.cin * T, 1, b.cin, T, VCK_PRE_AFFINE_LEAKY, 0.2f,
                          nullptr, nullptr, sc, sh, cur_));
    y1in = t1;
  } else {
    mk::affine_leaky(cur_, x, t1, b.cin, T, sc, sh, 0.2f);
    mk::dwconvT_k3s2(cur_, t1, t2, b.cin, T, b.pool_w, b.pool_b);
    y1in = t2;
  }
  conv(b.conv1, y1in, To, t3, To);                  // t3 = conv1(...)
  // shortcut
  const float* scut = x;
  if (b.upsample) {
    mk::upsample2(cur_, x, t1, b.cin, T);
    scut = t1;
  }
  float* scbuf = t2;
  if (b.learned_sc) {
    conv(b.sc, scut, To, scbuf, To);
    scut = scbuf;
  }
  ada_fold(t3, b.cout, To, b.n2, sc, sh);
  float* t4 = buf(20, (size_t)b.cout * To);
  VK(vck_prologue_apply(t3, (long long)b.cout * To, t4, (long long)b.cout * To, 1, b.cout, To, VCK_PRE_AFFINE_LEAKY,
                        0.2f, nullptr, nullptr, sc, sh, cur_));
  conv(b.conv2, t4, To, out, To, scut, rs2);        // (conv2 + shortcut) * rsqrt(2)
}

bool Decoder::run(const PieceCodes& pc, int voice, int n_ps, unsigned long long seed, DecodeOut* out,
                  std::string* err, std::map<std::string, std::vector<float>>* trace) {
  try {
    Model& M = *m_;
    cudaStream_t s = st_;
    static const bool prof = std::getenv("MM_MITHI_PROFILE") != nullptr;
    std::vector<std::pair<const char*, cudaEvent_t>> evs;
    auto mark = [&](const char* name) {
      if (!prof) return;
      cudaEvent_t e;
      cudaEventCreate(&e);
      cudaEventRecord(e, s);
      evs.push_back({name, e});
    };
    const double t0 = now_ms();
    std::vector<int> dur;
    std::vector<float> f0, en;
    host_decode(pc, M.edge_max, M.pitch_shift, &dur, &f0, &en);
    const int Nd = (int)pc.dec_ids.size();
    int T = 0;
    for (int d : dur) T += d;
    if (T <= 0 || Nd <= 0) {
      out->audio.clear();
      return true;
    }
    const int F2 = 2 * T, L1 = 20 * T, L2 = 120 * T + 1, L = 600 * T, frames = L / 5 + 1;
    // ints: dec_ids[Nd], tof[T], lens[1]; floats: f0[2T], en[2T]
    std::vector<int> tof(T);
    {
      int f = 0;
      for (int i = 0; i < Nd; ++i)
        for (int r = 0; r < dur[i]; ++r) tof[f++] = i;
    }
    const size_t ni = (size_t)Nd + T + 1;
    const size_t nfl = (size_t)2 * F2;
    const size_t nbytes = ni * 4 + nfl * 4;
    if (hpin_cap_ < nbytes) {
      if (hpin_) {
        CK(cudaStreamSynchronize(s));
        cudaFreeHost(hpin_);
      }
      hpin_cap_ = nbytes * 2;
      CK(cudaMallocHost(&hpin_, hpin_cap_));
    }
    CK(cudaStreamSynchronize(s));   // the pinned staging may still feed the previous request's copies
    int* hi = reinterpret_cast<int*>(hpin_);
    std::memcpy(hi, pc.dec_ids.data(), Nd * 4);
    std::memcpy(hi + Nd, tof.data(), T * 4);
    hi[Nd + T] = Nd;
    float* hf = reinterpret_cast<float*>(hi + ni);
    std::memcpy(hf, f0.data(), F2 * 4);
    std::memcpy(hf + F2, en.data(), F2 * 4);
    if (ibuf_cap_ < nbytes) {
      cudaFree(ibuf_);
      ibuf_cap_ = nbytes * 2;
      ibuf_ = dalloc<int>(ibuf_cap_ / 4 + 1);
    }
    CK(cudaMemcpyAsync(ibuf_, hpin_, nbytes, cudaMemcpyHostToDevice, s));
    const int* d_ids = ibuf_;
    const int* d_tof = ibuf_ + Nd;
    const int* d_len = ibuf_ + Nd + T;
    const float* d_f0 = reinterpret_cast<const float*>(ibuf_ + ni);
    const float* d_en = d_f0 + F2;
    const double t1 = now_ms();
    // ---- style fc for every AdaIN (ref = pack[min(len(ps), rows) - 1][:128])
    mark("start");
    const int row = std::min(n_ps, M.voice_rows(voice)) - 1;
    const float* sty = M.voice_pack[voice] + (size_t)std::max(row, 0) * 256;
    mk::gemv_rows(s, sty, 256, M.fc_w, M.fc_b, gb_, M.n_fc, 1, M.n_fc, 128, mk::ACT_NONE);
    if (multi_) CK(cudaEventRecord(ev_[0], s));   // the source path (stream B) may start from here
    float* sc = buf(0, 4096);
    float* sh = buf(1, 4096);
    // ---- Kokoro text encoder
    float* xa = buf(2, (size_t)512 * Nd);
    float* xb = buf(3, (size_t)512 * Nd);
    mk::embed_cm(s, d_ids, M.te_emb, xa, Nd, 512);
    for (int i = 0; i < 3; ++i) {
      conv(M.te_conv[i], xa, Nd, xb, Nd);
      mk::layernorm_ch_leaky(s, xb, xa, 512, Nd, M.te_ln_g[i], M.te_ln_b[i], 1e-5f, 0.2f);
    }
    float* gin = buf(4, (size_t)Nd * 2048);
    conv(M.te_gin, xa, Nd, gin, Nd, nullptr, 1.f, 0, 0.f, 1, 2048);
    VK(vck_lstm_persistent(gin, M.te_whh, d_len, 1, Nd, 256, 2, xb, lstm_ws_, s));
    // ---- decoder input: [asr (512) | F0 | N] x T
    float* xin = buf(5, (size_t)514 * T);
    mk::expand_frames(s, xb, Nd, d_tof, xin, 512, T);
    float* f0d = xin + (size_t)512 * T;
    float* nd = xin + (size_t)513 * T;
    mk::conv1_k3s2(s, d_f0, F2, M.f0c_w, M.f0c_b, f0d, T);
    mk::conv1_k3s2(s, d_en, F2, M.nc_w, M.nc_b, nd, T);
    mark("text_encoder");
    const double t2 = now_ms();
    if (trace) {
      CK(cudaStreamSynchronize(s));
      std::vector<float> v((size_t)512 * Nd);
      CK(cudaMemcpy(v.data(), xb, v.size() * 4, cudaMemcpyDeviceToHost));
      (*trace)["te"] = v;
      (*trace)["f0"] = f0;
      (*trace)["en"] = en;
    }
    // two [1090 x T] ping-pong buffers whose rows 1024..1089 hold [asr_res (64) | F0 | N]
    float* xA = buf(6, (size_t)1090 * T);
    float* xB = buf(7, (size_t)1090 * T);
    conv(M.asr_res, xin, T, xA + (size_t)1024 * T, T);
    CK(cudaMemcpyAsync(xA + (size_t)1088 * T, f0d, (size_t)2 * T * 4, cudaMemcpyDeviceToDevice, s));
    CK(cudaMemcpyAsync(xB + (size_t)1024 * T, xA + (size_t)1024 * T, (size_t)66 * T * 4, cudaMemcpyDeviceToDevice,
                       s));
    float* t1b = buf(8, (size_t)1090 * F2);
    float* t2b = buf(9, (size_t)1090 * F2);
    float* t3b = buf(10, (size_t)1090 * F2);
    adablk(M.encode, xin, T, xA, t1b, t2b, t3b, sc, sh);
    adablk(M.dec[0], xA, T, xB, t1b, t2b, t3b, sc, sh);
    adablk(M.dec[1], xB, T, xA, t1b, t2b, t3b, sc, sh);
    adablk(M.dec[2], xA, T, xB, t1b, t2b, t3b, sc, sh);
    float* x0 = buf(11, (size_t)512 * F2);
    adablk(M.dec[3], xB, T, x0, t1b, t2b, t3b, sc, sh);
    mark("decoder_blocks");
    // ---- generator. Stream B (st2_) runs the source path from the start (SineGen, STFT, noise convs, noise_res),
    // overlapping the text encoder + decoder blocks on stream A; streams C/D run two of the three resblocks of each
    // stage beside A. Same kernels and operands as the serial order, so the bytes do not change.
    cudaStream_t A = s, Bs = multi_ ? st2_ : s, Cs = multi_ ? st3_ : s, Ds = multi_ ? st4_ : s;
    float* g1 = buf(18, (size_t)128 * L2);
    float* g2 = buf(19, (size_t)128 * L2);
    float* g3 = buf(21, (size_t)128 * L2);
    float* g4 = buf(22, (size_t)128 * L2);
    float* g5 = buf(23, (size_t)128 * L2);
    float* g6 = buf(24, (size_t)128 * L2);
    float* src0 = buf(17, (size_t)256 * L1);
    float* src1 = buf(25, (size_t)128 * L2);
    float *b1 = g1, *b2 = g2, *c1 = g1, *c2 = g2, *d1 = g1, *d2 = g2;
    float *scB = sc, *shB = sh, *scC = sc, *shC = sh, *scD = sc, *shD = sh;
    if (multi_) {
      b1 = buf(29, (size_t)128 * L2); b2 = buf(30, (size_t)128 * L2);
      c1 = buf(31, (size_t)128 * L2); c2 = buf(32, (size_t)128 * L2);
      d1 = buf(33, (size_t)128 * L2); d2 = buf(34, (size_t)128 * L2);
      scB = buf(35, 4096); shB = buf(36, 4096); scC = buf(37, 4096); shC = buf(38, 4096);
      scD = buf(39, 4096); shD = buf(40, 4096);
    }
    auto fork = [&](cudaStream_t from, cudaStream_t to, int e) {
      if (from == to) return;
      CK(cudaEventRecord(ev_[e], from));
      CK(cudaStreamWaitEvent(to, ev_[e], 0));
    };
    if (Bs != A) CK(cudaStreamWaitEvent(Bs, ev_[0], 0));   // recorded after the uploads (f0) and the style fc (gb_)
    // ---- B: source + STFT + noise branches
    cur_ = Bs;
    mk::SineGenArgs sa{};
    sa.f0 = d_f0;
    sa.F2 = F2;
    sa.L = L;
    sa.seed = seed;
    sa.off0 = 4ULL * (unsigned long long)pc.draws;
    sa.sm_count = M.sm_count;
    sa.max_threads_per_sm = M.max_threads_per_sm;
    sa.l_w = M.src_lw;
    sa.l_b = M.src_lb;
    sa.rad = buf(12, (size_t)9 * L);
    sa.phase_ds = buf(13, (size_t)9 * F2);
    sa.sine = nullptr;
    sa.uv = buf(14, (size_t)L);
    sa.har_src = buf(15, (size_t)L);
    mk::sinegen_source(Bs, sa);
    float* har = buf(16, (size_t)22 * frames);
    float* fftbuf = buf(27, (size_t)22 * frames + 64);    // frames x 20 real | frames x 11 complex
    if (use_cufft_) {
      mk::stft_frames(Bs, sa.har_src, L, M.stft_win, fftbuf, frames);
      cufftComplex* X = reinterpret_cast<cufftComplex*>(buf(28, (size_t)22 * frames + 64));
      const cufftHandle h = (cufftHandle)plan(true, frames);
      cufftSetStream(h, Bs);
      if (cufftExecR2C(h, fftbuf, X) != CUFFT_SUCCESS) throw std::runtime_error("cufftExecR2C failed");
      mk::stft_polar(Bs, X, har, frames);
    } else {
      mk::stft20(Bs, sa.har_src, L, M.stft_win, har, frames);
    }
    mk::conv_strided(Bs, har, 22, frames, M.nc0_w, M.nc0_b, src0, 256, L1, 12, 6, 3);
    resblk(M.noise_res[0], src0, src0, L1, b1, b2, scB, shB);
    if (Bs != A) CK(cudaEventRecord(ev_[1], Bs));
    conv(M.nc1, har, frames, src1, L2);
    resblk(M.noise_res[1], src1, src1, L2, b1, b2, scB, shB);
    if (Bs != A) CK(cudaEventRecord(ev_[2], Bs));
    // ---- A: decoder blocks (above) -> stage 0
    cur_ = A;
    if (Bs != A) CK(cudaStreamWaitEvent(A, ev_[1], 0));
    mark("source_stft");
    float* xg = g3;
    conv(M.ups[0], x0, F2, xg, L1, src0, 1.f, VCK_PRE_LEAKY, 0.1f);    // ups(leaky(x)) + x_source
    fork(A, Cs, 3);
    fork(A, Ds, 4);
    cur_ = Cs;
    resblk(M.resblocks[1], xg, g5, L1, c1, c2, scC, shC);
    if (Cs != A) CK(cudaEventRecord(ev_[5], Cs));
    cur_ = Ds;
    resblk(M.resblocks[2], xg, g6, L1, d1, d2, scD, shD);
    if (Ds != A) CK(cudaEventRecord(ev_[6], Ds));
    cur_ = A;
    resblk(M.resblocks[0], xg, g4, L1, g1, g2, sc, sh);
    if (Cs != A) CK(cudaStreamWaitEvent(A, ev_[5], 0));
    if (Ds != A) CK(cudaStreamWaitEvent(A, ev_[6], 0));
    float* xs0 = g3;
    mk::add3_scale(A, g4, g5, g6, xs0, (size_t)256 * L1, 1.0f / 3.0f);
    mark("gen_stage0");
    // ---- stage 1 (128 ch, L2)
    if (Bs != A) CK(cudaStreamWaitEvent(A, ev_[2], 0));
    float* up1 = g4;
    conv(M.ups[1], xs0, L1, up1, 120 * T, nullptr, 1.f, VCK_PRE_LEAKY, 0.1f);
    float* x1 = g5;
    mk::reflpad1_add(A, up1, x1, 128, 120 * T, src1);
    fork(A, Cs, 7);
    fork(A, Ds, 8);
    cur_ = Cs;
    resblk(M.resblocks[4], x1, g6, L2, c1, c2, scC, shC);
    if (Cs != A) CK(cudaEventRecord(ev_[9], Cs));
    cur_ = Ds;
    resblk(M.resblocks[5], x1, g3, L2, d1, d2, scD, shD);
    if (Ds != A) CK(cudaEventRecord(ev_[10], Ds));
    cur_ = A;
    resblk(M.resblocks[3], x1, g4, L2, g1, g2, sc, sh);
    if (Cs != A) CK(cudaStreamWaitEvent(A, ev_[9], 0));
    if (Ds != A) CK(cudaStreamWaitEvent(A, ev_[10], 0));
    mk::add3_scale(A, g4, g6, g3, x1, (size_t)128 * L2, 1.0f / 3.0f);
    mark("gen_stage1");
    float* post = g1;
    conv(M.conv_post, x1, L2, post, L2, nullptr, 1.f, VCK_PRE_LEAKY, 0.01f);
    float* audio = buf(26, (size_t)L + (size_t)20 * frames + 64);
    if (use_cufft_) {
      cufftComplex* Z = reinterpret_cast<cufftComplex*>(buf(28, (size_t)22 * frames + 64));
      float* y = buf(27, (size_t)22 * frames + 64);
      mk::istft_spec(s, post, Z, frames);
      const cufftHandle hc = (cufftHandle)plan(false, frames);
      cufftSetStream(hc, s);
      if (cufftExecC2R(hc, Z, y) != CUFFT_SUCCESS)
        throw std::runtime_error("cufftExecC2R failed");
      mk::istft_ola(s, y, frames, M.stft_win, audio);
    } else {
      mk::istft20(s, post, frames, M.stft_win, audio);
    }
    mark("post_istft");
    out->audio.resize(L);
    CK(cudaMemcpyAsync(out->audio.data(), audio, (size_t)L * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (prof && evs.size() > 1) {
      std::string line = "{\"T\":" + std::to_string(T);
      for (size_t i = 1; i < evs.size(); ++i) {
        float ms = 0.f;
        cudaEventElapsedTime(&ms, evs[i - 1].second, evs[i].second);
        line += ",\"" + std::string(evs[i].first) + "\":" + std::to_string(ms);
      }
      std::fprintf(stderr, "%s}\n", line.c_str());
      for (auto& e : evs) cudaEventDestroy(e.second);
    }
    const double t3 = now_ms();
    out->ms_host = t1 - t0;
    out->ms_te = t2 - t1;
    out->ms_gen = t3 - t2;
    if (trace) {
      std::vector<float> v((size_t)514 * T);
      CK(cudaMemcpy(v.data(), xin, v.size() * 4, cudaMemcpyDeviceToHost));
      (*trace)["dec_in"] = v;
      v.resize((size_t)22 * frames);
      CK(cudaMemcpy(v.data(), har, v.size() * 4, cudaMemcpyDeviceToHost));
      (*trace)["har"] = v;
      v.resize((size_t)L);
      CK(cudaMemcpy(v.data(), sa.har_src, v.size() * 4, cudaMemcpyDeviceToHost));
      (*trace)["har_src"] = v;
      v.resize((size_t)512 * F2);
      CK(cudaMemcpy(v.data(), x0, v.size() * 4, cudaMemcpyDeviceToHost));
      (*trace)["dec_out"] = v;
    }
    return true;
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
}

}  // namespace mithi_cuda
