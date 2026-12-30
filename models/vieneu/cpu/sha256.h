// Minimal SHA-256 (FIPS 180-4) for file verification in `multimodal pull` and the vieneu-cpu plugin. Streaming over
// files. Uses the CPU's SHA instructions when it has them (sha256_hw.h), else the portable code below.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../../core/include/vc/file_range.h"
#include "sha256_hw.h"

namespace vcvn {

class Sha256 {
 public:
  // hardware = false keeps to the portable code; tests compare the two.
  explicit Sha256(bool hardware = true) : hw_(hardware ? sha256_hw::blocks() : nullptr) { reset(); }
  void reset() {
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::memcpy(h_, h0, sizeof h_);
    len_ = 0;
    n_ = 0;
  }
  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    len_ += n;
    if (n_) {  // first fill the block an earlier call started
      const size_t k = std::min(n, size_t(64) - n_);
      std::memcpy(buf_ + n_, p, k);
      n_ += k;
      p += k;
      n -= k;
      if (n_ < 64) return;
      blocks(buf_, 1);
      n_ = 0;
    }
    if (const size_t whole = n / 64) {  // hashed where they are, in one run
      blocks(p, whole);
      p += 64 * whole;
      n -= 64 * whole;
    }
    if (n) std::memcpy(buf_, p, n), n_ = n;
  }
  std::string hex() {
    uint64_t bits = len_ * 8;
    const uint8_t pad = 0x80, zero = 0;
    update(&pad, 1);
    while (n_ != 56) update(&zero, 1);
    uint8_t L[8];
    for (int i = 0; i < 8; ++i) L[i] = uint8_t(bits >> (56 - 8 * i));
    update(L, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
    return std::string(out, 64);
  }
  static std::string file(const std::string& path, bool* ok) {
    const vc::FileRange f(path);
    Sha256 s;
    std::vector<char> b(1 << 20);
    uint64_t done = 0;
    while (const size_t r = f.read(done, b.data(), b.size())) {
      s.update(b.data(), r);
      done += r;
    }
    *ok = f && done == f.size();
    return *ok ? s.hex() : std::string();
  }

 private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void blocks(const uint8_t* p, size_t n) {
    if (hw_) return hw_(h_, p, n);
    for (; n; --n, p += 64) block(p);
  }
  void block(const uint8_t* c) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = uint32_t(c[4 * i]) << 24 | uint32_t(c[4 * i + 1]) << 16 | uint32_t(c[4 * i + 2]) << 8 | c[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], cc = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + S1 + ch + sha256_hw::K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
      const uint32_t t2 = S0 + mj;
      h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += cc; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }
  sha256_hw::Blocks hw_;
  uint32_t h_[8];
  uint8_t buf_[64];
  size_t n_ = 0;
  uint64_t len_ = 0;
};

}  // namespace vcvn
