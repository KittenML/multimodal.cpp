// Shared helpers for the Turbo CPU stages: packed linears/convs built from pack tensors, an aligned float buffer,
// and the request-keyed RNG (counter-based, so a request's random streams never depend on batching or threads).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pack.h"
#include "render_ops.h"

namespace vc::turbo_cpu {

struct LinDel { void operator()(vcr_lin* l) const { vcr_lin_destroy(l); } };
using LinPtr = std::unique_ptr<vcr_lin, LinDel>;

// Linear from pack: W [N][K] (any trailing dims folded into K), optional bias [N].
inline LinPtr make_lin(const Pack& pk, const std::string& w, const std::string& b = "") {
  if (const Tensor* tq = pk.find(w); tq && tq->dtype == "Q8_0") {  // GGUF Q8_0 [N][K] blocks: keep them Q8_0
    if (tq->shape.size() != 2) throw std::runtime_error("pack: Q8_0 weight is not 2-D " + w);
    const int N = static_cast<int>(tq->shape[0]), K = static_cast<int>(tq->shape[1]);
    const float* bias = b.empty() ? nullptr : pk.need(b, "F32", N).f32();
    LinPtr l(vcr_lin_create_q8(tq->u8(), bias, N, K));
    if (!l) throw std::runtime_error("pack: Q8_0 weight K is not a multiple of 32: " + w);
    pk.release(*tq);
    return l;
  }
  const Tensor& tw = pk.need(w, "F32");
  if (tw.shape.empty()) throw std::runtime_error("pack: scalar weight " + w);
  const int N = static_cast<int>(tw.shape[0]);
  const int K = static_cast<int>(tw.numel() / N);
  const float* bias = nullptr;
  if (!b.empty()) bias = pk.need(b, "F32", N).f32();
  LinPtr l(vcr_lin_create(tw.f32(), bias, N, K));
  pk.release(tw);
  return l;
}

// Conv1d stored as [Co][K][Ci] (im2col order) plus geometry.
struct Conv {
  LinPtr lin;
  int K = 1, Ci = 0, Co = 0, stride = 1, pad = 0, dil = 1;
};
inline Conv make_conv(const Pack& pk, const std::string& prefix) {  // prefix_w, prefix_b, prefix_g
  Conv c;
  const Tensor& g = pk.need(prefix + "_g", "I32", 6);
  c.K = g.i32()[0]; c.Ci = g.i32()[1]; c.Co = g.i32()[2]; c.stride = g.i32()[3]; c.pad = g.i32()[4]; c.dil = g.i32()[5];
  c.lin = make_lin(pk, prefix + "_w", prefix + "_b");
  if (vcr_lin_n(c.lin.get()) != c.Co || vcr_lin_k(c.lin.get()) != c.K * c.Ci) throw std::runtime_error("conv shape " + prefix);
  return c;
}

// Float buffer (64-byte aligned, uninitialised).
class Buf {
 public:
  Buf() = default;
  explicit Buf(size_t n) { resize(n); }
  ~Buf() { std::free(p_); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_), cap_(o.cap_) { o.p_ = nullptr; o.n_ = o.cap_ = 0; }
  Buf& operator=(Buf&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); std::swap(cap_, o.cap_); return *this; }
  void resize(size_t n) {
    if (n <= cap_) { n_ = n; return; }
    std::free(p_);
    p_ = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&p_), 64, std::max<size_t>(n, 16) * sizeof(float)) != 0) throw std::bad_alloc();
    n_ = cap_ = n;
  }
  void zero() { std::memset(p_, 0, n_ * sizeof(float)); }
  float* data() { return p_; }
  const float* data() const { return p_; }
  float& operator[](size_t i) { return p_[i]; }
  float operator[](size_t i) const { return p_[i]; }
  size_t size() const { return n_; }

 private:
  float* p_ = nullptr;
  size_t n_ = 0, cap_ = 0;
};

// Counter-based RNG: philox-like quality is not needed; splitmix64 over (seed, stream, counter) gives independent,
// reproducible streams. Normals by Box-Muller in double, rounded to float.
struct Rng {
  uint64_t key;
  uint64_t ctr = 0;
  Rng(uint64_t seed, uint64_t stream) : key(mix(seed ^ (0x9E3779B97F4A7C15ull * (stream + 1)))) {}
  static uint64_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint64_t next() { return mix(key + 0x632BE59BD9B4E019ull * (++ctr)); }
  // Stateless draws by index (parallel-friendly): the q-th standard normal of this stream.
  double uniform_at(uint64_t c) const { return (mix(key + 0x632BE59BD9B4E019ull * (c + 1)) >> 11) * (1.0 / 9007199254740992.0); }
  float normal_at(uint64_t q) const {
    const uint64_t pr = q >> 1;
    double u1 = uniform_at(2 * pr);
    if (u1 < 1e-300) u1 = 1e-300;
    const double u2 = uniform_at(2 * pr + 1);
    const double rr = std::sqrt(-2.0 * std::log(u1)), th = 6.283185307179586 * u2;
    return static_cast<float>((q & 1) ? rr * std::sin(th) : rr * std::cos(th));
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
  void normals(float* out, size_t n) {
    size_t i = 0;
    while (i < n) {
      double u1 = uniform();
      if (u1 < 1e-300) u1 = 1e-300;
      const double u2 = uniform();
      const double rr = std::sqrt(-2.0 * std::log(u1)), th = 6.283185307179586 * u2;
      out[i++] = static_cast<float>(rr * std::cos(th));
      if (i < n) out[i++] = static_cast<float>(rr * std::sin(th));
    }
  }
};

}  // namespace vc::turbo_cpu
