// models/vieneu/cuda/vn_engine.cc: see vn_engine.h.
#include "vn_engine.h"
#include "../../../core/include/vc/file_range.h"
#include "../../turbo/gguf_table.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace vn {
namespace {

#define VN_CK(x)                                                                                   \
  do {                                                                                             \
    cudaError_t e_ = (x);                                                                          \
    if (e_ != cudaSuccess)                                                                         \
      throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_) + " @" + __FILE__ + \
                               ":" + std::to_string(__LINE__));                                    \
  } while (0)

template <class T>
T* dalloc(size_t n) {
  void* p = nullptr;
  VN_CK(cudaMalloc(&p, n * sizeof(T) + 256));
  VN_CK(cudaMemset(p, 0, n * sizeof(T) + 256));
  return static_cast<T*>(p);
}
template <class T>
T* halloc(size_t n) {
  void* p = nullptr;
  VN_CK(cudaHostAlloc(&p, n * sizeof(T) + 256, cudaHostAllocDefault));
  std::memset(p, 0, n * sizeof(T) + 256);
  return static_cast<T*>(p);
}
// Carves [n elements + the 256 spare bytes of dalloc] out of a buffer, 512-byte aligned; returns the bytes so far.
template <class T>
void carve(T** p, char* base, size_t* off, size_t n) {
  if (base) *p = reinterpret_cast<T*>(base + *off);
  *off += (n * sizeof(T) + 256 + 511) / 512 * 512;
}
int num(const vc::json::Value* v, const char* k) {
  const vc::json::Value* x = v ? v->get(k) : nullptr;
  if (!x || !x->is_number()) throw std::runtime_error(std::string("pack header: missing number ") + k);
  return (int)x->num;
}

}  // namespace

Engine::~Engine() {
  for (auto& g : frame_graphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  for (auto& g : codec_graphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  // device and pinned buffers are released with the context (the process owns one engine)
}

const bf16* Engine::tb(const std::string& n) const {
  auto it = tensors_.find(n);
  if (it == tensors_.end()) throw std::runtime_error("pack: missing tensor " + n);
  return reinterpret_cast<const bf16*>(static_cast<const char*>(dev_weights_) + it->second.first);
}
const float* Engine::tf(const std::string& n) const { return reinterpret_cast<const float*>(tb(n)); }

int Engine::voice_index(const std::string& name) const {
  for (size_t i = 0; i < voices_.size(); ++i) {
    if (voices_[i].name == name) return (int)i;
    for (const auto& a : voices_[i].aliases)
      if (a == name) return (int)i;
  }
  return -1;
}

std::string Engine::load(const std::string& path, const EngineOptions& opt, int device) try {
  opt_ = opt;
  device_ = device;
  VN_CK(cudaSetDevice(device));
  {
    cudaDeviceProp prop{};
    VN_CK(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 8) return "vieneu-cuda needs compute capability 8.0+ (bf16 tensor cores); device is " +
                               std::to_string(prop.major) + "." + std::to_string(prop.minor);
  }
  vc::FileRange f(std::filesystem::u8path(path));
  if (!f) return "cannot open pack " + path;
  char pre[16] = {};
  f.read(0, pre, 16);
  std::vector<char> host;
  std::string hj, err;
  turbo_gguf::Table gguf;
  size_t skip = 0, total = 0;  // the tensor block is host[skip, skip + total)
  if (turbo_gguf::is_gguf(pre, 16)) {  // the published pack (tools/vieneu_to_gguf.py): the header is a KV
    if (!f.read_all(host)) return "pack truncated";
    gguf = turbo_gguf::table(reinterpret_cast<const uint8_t*>(host.data()), host.size(), host.size());
    hj = gguf.kv["vieneu.header"];
    skip = host.size();
    for (const auto& [name, s] : gguf.tensors) skip = std::min(skip, (size_t)s.offset);
    total = host.size() - skip;
  } else {
    if (std::memcmp(pre, "VNPK", 4) != 0) return "not a vieneu pack: " + path;
    uint64_t hlen = 0;
    std::memcpy(&hlen, pre + 8, 8);
    const size_t base = (16 + hlen + 255) / 256 * 256;
    if (hlen > f.size() || base > f.size()) return "pack truncated";
    hj.resize(hlen);
    total = f.size() - base;
    host.resize(total);
    if (f.read(16, hj.data(), hlen) != hlen || f.read(base, host.data(), total) != total) return "pack truncated";
  }
  if (!vc::json::parse(hj, &header_, &err)) return "pack header: " + err;
  VN_CK(cudaMalloc(&dev_weights_, total));
  VN_CK(cudaMemcpy(dev_weights_, host.data() + skip, total, cudaMemcpyHostToDevice));
  if (gguf.tensors.empty()) {
    for (const auto& m : header_.get("tensors")->obj)
      tensors_[m.first] = {(size_t)m.second.get("offset")->num, (size_t)m.second.get("nbytes")->num};
  } else {
    for (const auto& [name, s] : gguf.tensors) tensors_[name] = {(size_t)s.offset - skip, (size_t)s.nbytes};
  }

  const vc::json::Value* cfg = header_.get("config");
  L_ = num(cfg, "num_hidden_layers");
  LL_ = num(cfg, "local_num_hidden_layers");
  rope_theta_ = (float)cfg->get("rope_theta")->num;
  eps_ = (float)cfg->get("rms_norm_eps")->num;
  sgs_ = num(cfg, "speech_generation_start_token_id");
  eos_ = num(cfg, "speech_generation_end_token_id");
  if (num(cfg, "hidden_size") != 768 || num(cfg, "head_dim") != 64 || num(cfg, "num_key_value_heads") != 4 ||
      num(cfg, "num_attention_heads") != 12 || num(cfg, "n_vq") != 16 || num(cfg, "local_num_attention_heads") != 8)
    return "pack geometry does not match the compiled kernels";
  // voices
  int vi = 0;
  for (const auto& v : header_.get("voices")->arr) {
    Voice x;
    x.name = v.string_or("name", "");
    if (const auto* al = v.get("aliases"))
      for (const auto& a : al->arr) x.aliases.push_back(a.str);
    x.ref_frames = (int)v.number_or("ref_frames", 0);
    const std::string p = "voice." + std::to_string(vi);
    if (tensors_.count(p + ".xvec")) x.xvec = tb(p + ".xvec");
    if (x.ref_frames) x.ref = tb(p + ".ref");
    voices_.push_back(x);
    ++vi;
  }
  default_voice_ = std::max(0, voice_index(header_.string_or("default_voice", "")));

  if (opt_.lm_priority) {
    // the LM frame is the critical path (every row waits for it); the codec fills the SMs the LM leaves idle
    int lo = 0, hi = 0;
    VN_CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    VN_CK(cudaStreamCreateWithPriority(&s_lm_, cudaStreamNonBlocking, hi));
    VN_CK(cudaStreamCreateWithPriority(&s_codec_, cudaStreamNonBlocking, lo));
  } else {
    VN_CK(cudaStreamCreateWithFlags(&s_lm_, cudaStreamNonBlocking));
    VN_CK(cudaStreamCreateWithFlags(&s_codec_, cudaStreamNonBlocking));
  }
  if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) return "cublasCreate failed";
  VN_CK(cudaMalloc(&cublas_ws_, 32 << 20));
  if (cublasSetWorkspace(cublas_, cublas_ws_, 32 << 20) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(cublas_, s_lm_) != CUBLAS_STATUS_SUCCESS)
    return "cublas setup failed";

  const int B = opt_.bmax, ML = opt_.maxlen;
  len_ = dalloc<int>(B);
  rowframe_ = dalloc<int>(B);
  cap_ = dalloc<int>(B);
  length_ = dalloc<int>(B);
  codes_ = dalloc<int>((size_t)B * 16);
  active_ = dalloc<uint8_t>(B);
  finished_ = dalloc<uint8_t>(B);
  counts_ = dalloc<uint8_t>((size_t)B * 16 * 1024);
  ring_ = dalloc<int16_t>((size_t)B * 16 * opt_.rep_window);
  codes_ring_ = dalloc<int16_t>((size_t)(B + 1) * opt_.codes_ring * 16);
  temp_ = dalloc<float>(B);
  topp_ = dalloc<float>(B);
  pen_ = dalloc<float>(B);
  topk_ = dalloc<int>(B);
  seed_ = dalloc<uint64_t>(B);
  xvec_ = dalloc<bf16>((size_t)B * 768);
  h_ = dalloc<bf16>((size_t)B * 768);
  x_ = dalloc<bf16>((size_t)B * 768);
  xn_ = dalloc<bf16>((size_t)2 * B * 768);
  qkv_ = dalloc<bf16>((size_t)2 * B * 2304);
  attn_ = dalloc<bf16>((size_t)2 * B * 768);
  mid_ = dalloc<bf16>((size_t)2 * B * 3072);
  lx_ = dalloc<bf16>((size_t)2 * B * 768);
  lx1_ = dalloc<bf16>((size_t)B * 768);
  lh_ = dalloc<bf16>((size_t)2 * B * 768);
  lkc_ = dalloc<bf16>((size_t)B * 17 * 768);
  lvc_ = dalloc<bf16>((size_t)B * 17 * 768);
  logits_ = dalloc<float>((size_t)B * 1024);
  tlogits_ = dalloc<float>((size_t)B * 448);
  VN_CK(cudaHostAlloc(&status_h_, (size_t)B * 4 * sizeof(int), cudaHostAllocMapped));
  std::memset(status_h_, 0, (size_t)B * 4 * sizeof(int));
  VN_CK(cudaHostGetDevicePointer((void**)&status_d_, status_h_, 0));
  // a small margin: at most tens of MiB, and admit() has no way to wait for it once every slot is free
  pscratch_base_ = reserve(&pscratch_, prefill_scratch(ML, nullptr), size_t(16) << 20);
  pids_ = dalloc<int>(ML);
  ppos_ = dalloc<int>(ML);
  pslot_ = dalloc<int>(ML);
  pids_h_ = halloc<int>((size_t)B * ML);
  rowinit_h_ = halloc<RowInit>(B);
  VN_CK(cudaStreamSynchronize(nullptr));  // dalloc's zeros are not ordered with s_lm_: they could land on the positions
  fill_iota(ppos_, ML, 0, s_lm_);

  // codec
  const vc::json::Value* codec = header_.get("codec");
  spf_ = num(codec, "samples_per_frame");
  rlfq_table_ = tf("codec.rlfq.table");
  rlfq_w_ = tf("codec.rlfq.out_w");
  rlfq_b_ = tf("codec.rlfq.out_b");
  for (const auto& p : codec->get("plan")->arr) {
    if (p.string_or("kind", "") == "patch") {
      plan_.push_back({0, (int)p.number_or("size", 1)});
      continue;
    }
    CodecStage st;
    const int si = (int)p.number_or("index", 0);
    st.tpf = (int)p.number_or("tpf", 1);
    st.layers = (int)p.number_or("layers", 0);
    st.ctx = (int)p.number_or("context", 0);
    st.cap = st.ctx + opt_.codec_extra;
    st.in_dim = (int)p.number_or("in_dim", 0);
    st.out_dim = (int)p.number_or("out_dim", 0);
    st.max_period = (float)p.number_or("max_period", 0);
    if ((int)p.number_or("d_model", 0) != 256 || (int)p.number_or("heads", 0) != 4)
      return "codec geometry does not match the compiled kernels";
    const std::string b = "codec.s" + std::to_string(si);
    st.w_in = tf(b + ".in");
    st.w_out = tf(b + ".out");
    for (int l = 0; l < st.layers; ++l) {
      const std::string q = b + "." + std::to_string(l);
      CodecStage::Layer ly{tf(q + ".n1w"), tf(q + ".n1b"), tf(q + ".n2w"), tf(q + ".n2b"), tf(q + ".qkv"),
                           tf(q + ".o"),   tf(q + ".ls1"), tf(q + ".ls2"), tf(q + ".ff1"), tf(q + ".ff2"),
                           nullptr,        nullptr};
      st.L.push_back(ly);
    }
    stages_.push_back(st);
    plan_.push_back({1, (int)stages_.size() - 1});
  }
  fdone_ = dalloc<int>(B + 1);
  cslots_ = dalloc<int>((size_t)5 * B);
  cfirst_ = dalloc<int>((size_t)5 * B);
  cslots_h_ = halloc<int>((size_t)10 * B);
  ccodes_ = dalloc<int>((size_t)B * 4 * 16);
  cmono_ = dalloc<float>((size_t)B * 4 * spf_);  // a captured copy checks its source, so this is allocated whole
  for (int k = 1; k <= 4; ++k) {
    cout_h_[k] = halloc<float>((size_t)B * k * spf_);
    VN_CK(cudaEventCreateWithFlags(&cev_[k], cudaEventDisableTiming));
  }
  // one block per slot, backed as slots are used; scratch slot B (which pads codec buckets) has no backbone KV
  {
    const size_t kvl = (size_t)4 * ML * 64 * sizeof(bf16);  // one layer's K of one slot
    kv_bytes_ = 2 * L_ * kvl;
    size_t off = kv_bytes_;
    for (const auto& st : stages_) off += (size_t)st.layers * 2 * 4 * st.cap * 64 * sizeof(float);
    slot_stride_ = off;
    slot_base_ = reserve(&slots_, (size_t)(B + 1) * slot_stride_);
    kc_ = reinterpret_cast<bf16*>(slot_base_);
    vc_ = reinterpret_cast<bf16*>(slot_base_ + L_ * kvl);
    off = kv_bytes_;
    for (auto& st : stages_)
      for (auto& ly : st.L) {
        const size_t ring = (size_t)4 * st.cap * 64 * sizeof(float);
        ly.kring = reinterpret_cast<float*>(slot_base_ + off);
        ly.vring = reinterpret_cast<float*>(slot_base_ + off + ring);
        off += 2 * ring;
      }
    cscratch_base_ = reserve(&cscratch_, codec_scratch(B, nullptr));
    VN_CK(cudaStreamSynchronize(nullptr));  // as above, where the GPU made reserve() allocate whole
  }
  {
    std::vector<int> pad(5 * B, B);
    VN_CK(cudaMemcpy(cslots_, pad.data(), pad.size() * sizeof(int), cudaMemcpyHostToDevice));
  }

  for (int b : {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64})
    if (b < B) buckets_.push_back(b);
  buckets_.push_back(B);
  for (int b : {1, 2, 4, 8, 16, 32, 64})
    if (b < B) cbuckets_.push_back(b);
  cbuckets_.push_back(B);
  if (!back(slots_, (size_t)B * slot_stride_ + kv_bytes_, slot_stride_ - kv_bytes_) || !ensure_slots(1))
    return "out of GPU memory";
  VN_CK(cudaStreamSynchronize(s_lm_));

  if (opt_.graphs) {
    // warm-up (lazy module loading); the graphs are captured when a bucket is first used (frame(), codec())
    enqueue_frame(B, s_lm_);
    VN_CK(cudaStreamSynchronize(s_lm_));
    for (int k = 1; k <= 4; ++k) {
      cur_ck_ = k;
      enqueue_codec(cbuckets_.front(), k, s_codec_);  // only scratch slot B and the first scratch bucket are needed
    }
    VN_CK(cudaStreamSynchronize(s_codec_));
    // the warm-up stepped every slot: reset the state it touched
    VN_CK(cudaMemset(fdone_, 0, (B + 1) * sizeof(int)));
    VN_CK(cudaMemset(active_, 0, B));
    VN_CK(cudaMemset(len_, 0, B * sizeof(int)));
    VN_CK(cudaMemset(rowframe_, 0, B * sizeof(int)));
    VN_CK(cudaMemset(counts_, 0, (size_t)B * 16 * 1024));
    VN_CK(cudaDeviceSynchronize());
  }
  return "";
} catch (const std::exception& e) {
  return e.what();
}

int Engine::bucket_for(int rows) const {
  for (int b : buckets_)
    if (b >= rows) return b;
  return buckets_.back();
}

char* Engine::reserve(std::unique_ptr<kt2n::LazyRange>* range, size_t bytes, size_t keep) {
  *range = kt2n::LazyRange::reserve(device_, bytes);
  if (!*range) return dalloc<char>(bytes);
  (*range)->keep_free(keep);
  return (*range)->base();
}

bool Engine::back(const std::unique_ptr<kt2n::LazyRange>& range, size_t off, size_t len) {
  return !range || range->map(off, len);
}

bool Engine::ensure_slots(int n) {
  if (n <= slots_ready_) return true;
  if (!back(cscratch_, 0, codec_scratch(codec_bucket(n), nullptr)) ||
      !back(slots_, (size_t)slots_ready_ * slot_stride_, (size_t)(n - slots_ready_) * slot_stride_))
    return false;
  slots_ready_ = n;
  return true;
}

bool Engine::ensure_room(int slot, size_t prompt, int voice) {
  const size_t T = std::min(prompt + voices_.at(voice).ref_frames, (size_t)opt_.maxlen);  // admit() refuses longer ones
  return ensure_slots(slot + 1) && back(pscratch_, 0, prefill_scratch((int)T, nullptr));
}

int Engine::codec_bucket(int rows) const {
  for (int b : cbuckets_)
    if (b >= rows) return b;
  return cbuckets_.back();
}

size_t Engine::codec_scratch(int rows, char* base) {
  const size_t B = rows, maxtok = B * 4 * 32;
  // K-split workspace: the largest codec GEMM is ffn2 (K 1024 -> 4 chunks) at maxtok x 256, or rlfq (K 512) x 768
  const size_t ws = std::max<size_t>((size_t)4 * maxtok * 256, (size_t)2 * B * 4 * 768);
  size_t off = 0;
  float* split = nullptr;
  carve(&cz_, base, &off, B * 4 * 512);
  carve(&cx_, base, &off, maxtok * 384 + B * 4 * 7680);
  carve(&cy_, base, &off, maxtok * 768);
  carve(&cln_, base, &off, maxtok * 256);
  carve(&cqkv_, base, &off, maxtok * 768);
  carve(&cq_, base, &off, maxtok * 256);
  carve(&catt_, base, &off, maxtok * 256);
  carve(&co_, base, &off, maxtok * 256);
  carve(&cff_, base, &off, maxtok * 1024);
  carve(&split, base, &off, ws);
  if (base) sgemm_set_workspace(split, ws);
  return off;
}

size_t Engine::prefill_scratch(int T, char* base) {
  size_t off = 0;
  carve(&px_, base, &off, (size_t)T * 768);
  carve(&pxn_, base, &off, (size_t)T * 768);
  carve(&pqkv_, base, &off, (size_t)T * 1280);
  carve(&pattn_, base, &off, (size_t)T * 768);
  carve(&pmid_, base, &off, (size_t)T * 3072);
  carve(&pg_, base, &off, (size_t)T * 6144);
  return off;
}

void Engine::enqueue_local_layers(bf16* x, int rows, int ntok, int p0, cudaStream_t s) {
  const int M = rows * ntok;
  for (int l = 0; l < LL_; ++l) {
    const std::string p = "loc." + std::to_string(l);
    if (opt_.fuse_norm) {
      gemm_nrm(x, 768, tb(p + ".qkv"), M, 2304, 768, EPI_STORE, qkv_, 2304, nullptr, 0, tb(p + ".n1"), eps_, 2, s);
    } else {
      rmsnorm(x, 768, tb(p + ".n1"), xn_, 768, M, 768, eps_, false, s);
      gemm(xn_, 768, tb(p + ".qkv"), M, 2304, 768, EPI_STORE, qkv_, 2304, nullptr, 0, s);
    }
    LocAttnArgs la{qkv_, tb(p + ".qn"), tb(p + ".kn"), lkc_, lvc_, attn_, rows, ntok, p0, eps_};
    loc_attn(la, s);
    gemm(attn_, 768, tb(p + ".o"), M, 768, 768, EPI_RESID, x, 768, x, 768, s);
    if (opt_.fuse_norm) {
      gemm_nrm(x, 768, tb(p + ".gu"), M, 4096, 768, EPI_SWIGLU, mid_, 2048, nullptr, 0, tb(p + ".n2"), eps_, 2, s);
    } else {
      rmsnorm(x, 768, tb(p + ".n2"), xn_, 768, M, 768, eps_, false, s);
      gemm(xn_, 768, tb(p + ".gu"), M, 4096, 768, EPI_SWIGLU, mid_, 2048, nullptr, 0, s);
    }
    gemm(mid_, 2048, tb(p + ".down"), M, 768, 2048, EPI_RESID, x, 768, x, 768, s);
  }
}

void Engine::enqueue_frame(int rows, cudaStream_t s) {
  const bf16* te = tb("emb.text");
  const bf16* ae = tb("emb.audio");
  const bf16* pe = tb("loc.pos");
  // local decoder, step 0: [backbone hidden, text_emb(SGS)] at slot positions 0, 1
  loc_embed0(h_, te, pe, sgs_, lx_, rows, s);
  enqueue_local_layers(lx_, rows, 2, 0, s);
  if (opt_.fuse_norm) {  // final local norm fused into both heads (token 0 -> EOS head, token 1 -> codebook 0)
    gemm_nrm(lx_, 1536, tb("head.text"), rows, 448, 768, EPI_F32, tlogits_, 448, nullptr, 0, tb("loc.norm"), eps_, 2, s);
    gemm_nrm(lx_ + 768, 1536, ae, rows, 1024, 768, EPI_F32, logits_, 1024, nullptr, 0, tb("loc.norm"), eps_, 2, s);
  } else {
    rmsnorm(lx_, 768, tb("loc.norm"), lh_, 768, 2 * rows, 768, eps_, false, s);
    gemm(lh_, 1536, tb("head.text"), rows, 448, 768, EPI_F32, tlogits_, 448, nullptr, 0, s);  // EOS (token 0)
    gemm(lh_ + 768, 1536, ae, rows, 1024, 768, EPI_F32, logits_, 1024, nullptr, 0, s);       // codebook 0 (token 1)
  }
  SampleArgs sa{logits_, 1024, 0,     temp_, topk_,          topp_, pen_,  seed_, rowframe_, counts_, ring_,
                opt_.rep_window, codes_, ae, pe,  lx1_, active_, rows};
  if (debug_) {
    sa.force = force_d_;
    VN_CK(cudaMemcpyAsync(dbg_, logits_, (size_t)rows * 1024 * 4, cudaMemcpyDeviceToDevice, s));
  }
  sample(sa, s);
  for (int ch = 1; ch < 16; ++ch) {
    enqueue_local_layers(lx1_, rows, 1, ch + 1, s);
    if (opt_.fuse_norm) {
      gemm_nrm(lx1_, 768, ae + (size_t)ch * 1024 * 768, rows, 1024, 768, EPI_F32, logits_, 1024, nullptr, 0,
               tb("loc.norm"), eps_, 2, s);
    } else {
      rmsnorm(lx1_, 768, tb("loc.norm"), lh_, 768, rows, 768, eps_, false, s);
      gemm(lh_, 768, ae + (size_t)ch * 1024 * 768, rows, 1024, 768, EPI_F32, logits_, 1024, nullptr, 0, s);
    }
    sa.ch = ch;
    if (debug_)
      VN_CK(cudaMemcpyAsync(dbg_ + (size_t)ch * rows * 1024, logits_, (size_t)rows * 1024 * 4,
                            cudaMemcpyDeviceToDevice, s));
    sample(sa, s);
  }
  BookArgs ba{tlogits_, codes_, codes_ring_, opt_.codes_ring, rowframe_, cap_, finished_, length_, active_, te, ae,
              xvec_,    x_,     status_d_,   sgs_,            eos_,      rows};
  book(ba, s);
  for (int l = 0; l < L_; ++l) {
    const std::string p = "bb." + std::to_string(l);
    if (opt_.fuse_norm) {
      gemm_nrm(x_, 768, tb(p + ".qkv"), rows, 1280, 768, EPI_STORE, qkv_, 1280, nullptr, 0, tb(p + ".n1"), eps_, 1, s);
    } else {
      rmsnorm(x_, 768, tb(p + ".n1"), xn_, 768, rows, 768, eps_, true, s);
      gemm(xn_, 768, tb(p + ".qkv"), rows, 1280, 768, EPI_STORE, qkv_, 1280, nullptr, 0, s);
    }
    BbAttnArgs aa{qkv_, tb(p + ".qn"), tb(p + ".kn"), kc_ + (size_t)l * 4 * opt_.maxlen * 64,
                  vc_ + (size_t)l * 4 * opt_.maxlen * 64, slot_stride_ / sizeof(bf16), nullptr, len_, active_, attn_,
                  rows, opt_.maxlen, rope_theta_, eps_};
    bb_attn(aa, 0, s);
    gemm(attn_, 768, tb(p + ".o"), rows, 768, 768, EPI_RESID, x_, 768, x_, 768, s);
    if (opt_.fuse_norm) {
      gemm_nrm(x_, 768, tb(p + ".gu"), rows, 6144, 768, EPI_SWIGLU, mid_, 3072, nullptr, 0, tb(p + ".n2"), eps_, 1, s);
    } else {
      rmsnorm(x_, 768, tb(p + ".n2"), xn_, 768, rows, 768, eps_, true, s);
      gemm(xn_, 768, tb(p + ".gu"), rows, 6144, 768, EPI_SWIGLU, mid_, 3072, nullptr, 0, s);
    }
    gemm(mid_, 3072, tb(p + ".down"), rows, 768, 3072, EPI_RESID, x_, 768, x_, 768, s);
  }
  bb_final(x_, tb("bb.norm"), h_, len_, active_, rows, eps_, s);
}

std::string Engine::admit(int slot, const std::vector<int>& ids, int voice, const RowParams& p) try {
  const Voice& v = voices_.at(voice);
  const int T = (int)ids.size() + v.ref_frames;
  if (T + p.cap + 2 > opt_.maxlen) return "prompt + frame cap exceed the KV length";
  if (!ensure_room(slot, ids.size(), voice)) return "out of GPU memory";
  prefill_scratch(T, pscratch_base_);
  cudaStream_t s = s_lm_;
  int* hids = pids_h_ + (size_t)slot * opt_.maxlen;
  std::copy(ids.begin(), ids.end(), hids);
  VN_CK(cudaMemcpyAsync(pids_, hids, ids.size() * sizeof(int), cudaMemcpyHostToDevice, s));
  prompt_embed(pids_, (int)ids.size(), tb("emb.text"), v.xvec, v.ref, v.ref_frames, px_, s);
  fill_int(pslot_, T, slot, s);
  for (int l = 0; l < L_; ++l) {
    const std::string q = "bb." + std::to_string(l);
    rmsnorm(px_, 768, tb(q + ".n1"), pxn_, 768, T, 768, eps_, true, s);
    pgemm(pxn_, tb(q + ".qkv"), pqkv_, T, 1280, 768, s);
    BbAttnArgs aa{pqkv_, tb(q + ".qn"), tb(q + ".kn"), kc_ + (size_t)l * 4 * opt_.maxlen * 64,
                  vc_ + (size_t)l * 4 * opt_.maxlen * 64, slot_stride_ / sizeof(bf16), pslot_, ppos_, nullptr, pattn_,
                  T, opt_.maxlen, rope_theta_, eps_};
    bb_attn(aa, 1, s);
    bb_attn(aa, 2, s);
    pgemm(pattn_, tb(q + ".o"), pg_, T, 768, 768, s);
    add_resid(pg_, px_, (size_t)T * 768, s);
    rmsnorm(px_, 768, tb(q + ".n2"), pxn_, 768, T, 768, eps_, true, s);
    pgemm(pxn_, tb(q + ".gu"), pg_, T, 6144, 768, s);
    swiglu_il(pg_, pmid_, T, 3072, (int)header_.number_or("gu_group", 16), s);
    pgemm(pmid_, tb(q + ".down"), pg_, T, 768, 3072, s);
    add_resid(pg_, px_, (size_t)T * 768, s);
  }
  bb_final(px_ + (size_t)(T - 1) * 768, tb("bb.norm"), h_ + (size_t)slot * 768, nullptr, nullptr, 1, eps_, s);
  RowInit& ri = rowinit_h_[slot];
  ri = RowInit{p.temperature, p.top_p, p.penalty, std::min(std::max(p.top_k, 0), 1024), p.cap, T, p.seed};
  VN_CK(cudaMemcpyAsync(temp_ + slot, &ri.temp, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(topp_ + slot, &ri.topp, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(pen_ + slot, &ri.pen, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(topk_ + slot, &ri.topk, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(cap_ + slot, &ri.cap, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(len_ + slot, &ri.len, 4, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemcpyAsync(seed_ + slot, &ri.seed, 8, cudaMemcpyHostToDevice, s));
  VN_CK(cudaMemsetAsync(rowframe_ + slot, 0, 4, s));
  VN_CK(cudaMemsetAsync(length_ + slot, 0, 4, s));
  VN_CK(cudaMemsetAsync(finished_ + slot, 0, 1, s));
  VN_CK(cudaMemsetAsync(counts_ + (size_t)slot * 16 * 1024, 0, 16 * 1024, s));
  if (v.xvec)
    VN_CK(cudaMemcpyAsync(xvec_ + (size_t)slot * 768, v.xvec, 768 * 2, cudaMemcpyDeviceToDevice, s));
  VN_CK(cudaMemsetAsync(active_ + slot, 1, 1, s));
  status_h_[slot * 4 + 0] = 0;
  status_h_[slot * 4 + 1] = 0;
  status_h_[slot * 4 + 2] = 0;
  status_h_[slot * 4 + 3] = 0;
  return "";
} catch (const std::exception& e) {
  return e.what();
}

void Engine::pgemm(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K, cudaStream_t s) {
  (void)s;
  const float one = 1.f, zero = 0.f;
  // row-major Y[M][N] = X[M][K] * W[N][K]^T  <=>  column-major Y^T = W^T(op T) * X^T
  const cublasStatus_t st = cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X,
                                         CUDA_R_16BF, K, &zero, Y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx " + std::to_string((int)st));
}

void Engine::release(int slot) { VN_CK(cudaMemsetAsync(active_ + slot, 0, 1, s_lm_)); }

// The graph of what `enqueue` launches on `s`. nullptr: no graph could be made (say, no device memory left for it);
// the caller launches eagerly, this time and from then on.
template <class F>
cudaGraphExec_t Engine::capture(cudaStream_t s, F&& enqueue) {
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  cudaGetLastError();
  cudaError_t err = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
  if (err == cudaSuccess) {
    cudaError_t inside;
    try {
      enqueue();
      inside = cudaGetLastError();  // a kernel launch reports here
    } catch (const std::exception&) {
      cudaGetLastError();
      inside = cudaErrorStreamCaptureInvalidated;  // the eager launch meets the same error again and reports it
    }
    err = cudaStreamEndCapture(s, &g);  // ends the capture whatever it returns
    if (err == cudaSuccess) err = inside;
    if (err == cudaSuccess) err = cudaGraphInstantiate(&ge, g, 0);
    if (g) cudaGraphDestroy(g);
  }
  if (err != cudaSuccess) {
    cudaGetLastError();
    std::fprintf(stderr, "[vieneu-cuda] no graph (%s): this size is launched eagerly\n", cudaGetErrorString(err));
    return nullptr;
  }
  return ge;
}

void Engine::frame(int rows) {
  const int b = bucket_for(rows);
  auto it = frame_graphs_.find(b);  // captured once: a size that got no graph stays eager
  if (it == frame_graphs_.end() && opt_.graphs)
    it = frame_graphs_.emplace(b, capture(s_lm_, [&] { enqueue_frame(b, s_lm_); })).first;
  cudaGraphExec_t ge = it == frame_graphs_.end() ? nullptr : it->second;
  if (ge)
    VN_CK(cudaGraphLaunch(ge, s_lm_));
  else
    enqueue_frame(b, s_lm_);
}

void Engine::sgemm(const float* X, const float* W, float* Y, int M, int N, int K, cudaStream_t s) {
  // own fp32 GEMM (kernels/gpu/vieneu): batch-invariant rows, no TF32; cuBLAS is not used
  sgemm_nt(X, W, Y, M, N, K, s);
}

void Engine::enqueue_codec(int nb, int k, cudaStream_t s) {
  const int B = opt_.bmax;
  int* slots = cslots_ + (size_t)k * B;
  int* first = cfirst_ + (size_t)k * B;
  codec_scratch(nb, cscratch_base_);  // one call at a time on s_codec_, so buckets share the scratch buffer
  gather_codes(codes_ring_, opt_.codes_ring, slots, first, nb, k, ccodes_, s);
  int ntok = nb * k;
  rlfq_sum(ccodes_, ntok, 16, rlfq_table_, cz_, s);
  sgemm(cz_, rlfq_w_, cy_, ntok, 768, 512, s);
  int cdim = 768;
  bool first_patch = true;
  for (const auto& pi : plan_) {
    if (pi.first == 0) {
      add_bias_unpatch(cy_, first_patch ? rlfq_b_ : nullptr, ntok, cdim, pi.second, cx_, s);
      first_patch = false;
      ntok *= pi.second;
      cdim /= pi.second;
      continue;
    }
    CodecStage& st = stages_[pi.second];
    const int T = k * st.tpf;  // tokens per row in this call
    const int M = nb * T;
    sgemm(cx_, st.w_in, co_, M, 256, st.in_dim, s);  // residual stream in co_
    float* xres = co_;
    for (int l = 0; l < st.layers; ++l) {
      auto& ly = st.L[l];
      layernorm(xres, ly.n1w, ly.n1b, cln_, M, 256, 1e-5f, s);
      sgemm(cln_, ly.qkv, cqkv_, M, 768, 256, s);
      CodecAttnArgs ca{cqkv_, ly.kring, ly.vring, slot_stride_ / sizeof(float), slots, fdone_, catt_,
                       nb,    T,        st.tpf,   st.cap, st.ctx, st.max_period};
      codec_rope_write(ca, cq_, s);
      codec_attn(ca, cq_, s);
      sgemm(catt_, ly.o, cln_, M, 256, 256, s);
      scale_add(xres, cln_, ly.ls1, M, 256, s);
      layernorm(xres, ly.n2w, ly.n2b, cln_, M, 256, 1e-5f, s);
      sgemm(cln_, ly.ff1, cff_, M, 1024, 256, s);
      gelu(cff_, (size_t)M * 1024, s);
      sgemm(cff_, ly.ff2, cln_, M, 256, 1024, s);
      scale_add(xres, cln_, ly.ls2, M, 256, s);
    }
    sgemm(xres, st.w_out, cy_, M, st.out_dim, 256, s);
    cdim = st.out_dim;
    ntok = M;
  }
  // after the last patch (240 -> 1) cx_ holds nb*k*7680 interleaved stereo samples
  stereo_mean(cx_, nb * k * spf_, cmono_, s);
  fdone_add(fdone_, slots, nb, k, s);
  VN_CK(cudaMemcpyAsync(cout_h_[k], cmono_, (size_t)nb * k * spf_ * sizeof(float), cudaMemcpyDeviceToHost, s));
}

cudaEvent_t Engine::codec(const std::vector<int>& slots, const std::vector<int>& first, int k, cudaEvent_t after) {
  const int B = opt_.bmax, n = (int)slots.size();
  const int nb = codec_bucket(n);
  int* hs = cslots_h_ + (size_t)2 * k * B;
  for (int i = 0; i < nb; ++i) {
    hs[i] = i < n ? slots[i] : B;
    hs[B + i] = i < n ? first[i] : 0;
  }
  auto it = codec_graphs_.find({nb, k});
  if (it == codec_graphs_.end() && opt_.graphs)
    it = codec_graphs_.emplace(std::make_pair(nb, k), capture(s_codec_, [&] { enqueue_codec(nb, k, s_codec_); })).first;
  cudaGraphExec_t ge = it == codec_graphs_.end() ? nullptr : it->second;
  if (after) VN_CK(cudaStreamWaitEvent(s_codec_, after, 0));
  VN_CK(cudaMemcpyAsync(cslots_ + (size_t)k * B, hs, nb * sizeof(int), cudaMemcpyHostToDevice, s_codec_));
  VN_CK(cudaMemcpyAsync(cfirst_ + (size_t)k * B, hs + B, nb * sizeof(int), cudaMemcpyHostToDevice, s_codec_));
  if (ge)
    VN_CK(cudaGraphLaunch(ge, s_codec_));
  else
    enqueue_codec(nb, k, s_codec_);
  VN_CK(cudaEventRecord(cev_[k], s_codec_));
  return cev_[k];
}

void Engine::debug_frame(int rows, const std::vector<int>& forced, std::vector<float>* logits,
                         std::vector<float>* tlog) {
  if (!force_d_) {
    force_d_ = dalloc<int>((size_t)opt_.bmax * 16);
    dbg_ = dalloc<float>((size_t)16 * opt_.bmax * 1024);
  }
  VN_CK(cudaMemcpyAsync(force_d_, forced.data(), forced.size() * 4, cudaMemcpyHostToDevice, s_lm_));
  debug_ = true;
  enqueue_frame(rows, s_lm_);
  debug_ = false;
  VN_CK(cudaStreamSynchronize(s_lm_));
  logits->resize((size_t)16 * rows * 1024);
  tlog->resize((size_t)rows * 448);
  VN_CK(cudaMemcpy(logits->data(), dbg_, logits->size() * 4, cudaMemcpyDeviceToHost));
  VN_CK(cudaMemcpy(tlog->data(), tlogits_, tlog->size() * 4, cudaMemcpyDeviceToHost));
}

void Engine::codec_reset(int slot) { VN_CK(cudaMemsetAsync(fdone_ + slot, 0, sizeof(int), s_codec_)); }

void Engine::read_h(int slot, std::vector<float>* out) {
  VN_CK(cudaStreamSynchronize(s_lm_));
  std::vector<uint16_t> raw(768);
  VN_CK(cudaMemcpy(raw.data(), h_ + (size_t)slot * 768, 768 * 2, cudaMemcpyDeviceToHost));
  out->resize(768);
  for (int i = 0; i < 768; ++i) {
    const uint32_t u = (uint32_t)raw[i] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    (*out)[i] = f;
  }
}

void Engine::read_codes(int slot, int frame, int* out16) {
  VN_CK(cudaStreamSynchronize(s_lm_));
  int16_t c[16];
  VN_CK(cudaMemcpy(c, codes_ring_ + ((size_t)slot * opt_.codes_ring + frame % opt_.codes_ring) * 16, 32,
                   cudaMemcpyDeviceToHost));
  for (int i = 0; i < 16; ++i) out16[i] = c[i];
}

void Engine::codec_decode_codes(int slot, const std::vector<int>& codes_k16, int k, std::vector<float>* mono) {
  // parity helper: write the codes into this slot's codes ring at frames [0, k) and decode them as one call
  std::vector<int16_t> c(codes_k16.begin(), codes_k16.end());
  static int next_first = 0;
  (void)next_first;
  if (!ensure_slots(slot + 1)) throw std::runtime_error("out of GPU memory");
  // place frames at ring positions 0..k-1 (the caller decodes successive blocks with fresh ring positions)
  VN_CK(cudaMemcpy(codes_ring_ + (size_t)slot * opt_.codes_ring * 16, c.data(), c.size() * 2, cudaMemcpyHostToDevice));
  cudaEvent_t ev = codec({slot}, {0}, k, nullptr);
  VN_CK(cudaEventSynchronize(ev));
  mono->assign(cout_h_[k], cout_h_[k] + (size_t)k * spf_);
}

}  // namespace vn
