// Self-check for the Q8_0 render linears (render_ops.cc vcr_lin_create_q8) and the q8_panel.h panel dequant:
// vcr_linear on a Q8_0 lin must equal, bit for bit, vcr_linear on an FP32 lin built from the dequantised matrix
// (every activation and the residual path), for the S3Gen shapes. Build (x86 or aarch64/Android, see build line in
// models/turbo/cpu/README.md), run: ./render_q8_check [threads]. Prints ok/MISMATCH per case and exits 1 on mismatch.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/turbo/q8_panel.h"
#include "models/turbo/cpu/src/render_ops.h"
#include "models/turbo/gguf_read.h"
#include "kernels/cpu/turbo/f32_panel.h"

using namespace vck::cpu::turbo;

static std::vector<uint8_t> random_q8(int N, int K, std::mt19937& rng) {
  std::vector<uint8_t> blocks(static_cast<size_t>(N) * K / 32 * 34);
  std::uniform_int_distribution<int> q(-127, 127), e(-14, -4), m(0, 1023);
  for (size_t b = 0; b < blocks.size() / 34; ++b) {
    const uint16_t h = static_cast<uint16_t>(((e(rng) + 15) << 10) | m(rng));  // positive normal f16 scale
    std::memcpy(&blocks[b * 34], &h, 2);
    for (int i = 0; i < 32; ++i) blocks[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q(rng)));
  }
  return blocks;
}

int main(int argc, char** argv) {
  const int threads = argc > 1 ? std::atoi(argv[1]) : 4;
  std::vector<int> cpus(threads, -1);
  vcr* r = vcr_create(threads, nullptr);
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> xv(-3.f, 3.f);
  int bad = 0;
  // panel dequant == turbo_gguf::dequant packed as FP32 panels
  {
    const int N = 40, K = 96;
    auto blk = random_q8(N, K, rng);
    const int np = (N + kNR - 1) / kNR;
    std::vector<int8_t> Q(static_cast<size_t>(np) * K * kNR);
    std::vector<uint16_t> S(static_cast<size_t>(np) * (K / 32) * kNR);
    pack_q8_nk(blk.data(), N, K, Q.data(), S.data());
    turbo_gguf::Tensor t; t.shape = {N, K}; t.type = 8; t.data = blk.data();
    const auto w = turbo_gguf::dequant(t);
    std::vector<float> ref(static_cast<size_t>(np) * K * kNR), got(ref.size());
    pack_nk(w.data(), N, K, ref.data());
    for (int p = 0; p < np; ++p)
      dequant_q8_panel(Q.data() + static_cast<size_t>(p) * K * kNR, S.data() + static_cast<size_t>(p) * (K / 32) * kNR, K,
                       got.data() + static_cast<size_t>(p) * K * kNR);
    const bool ok = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0;
    bad += !ok;
    std::printf("dequant_q8_panel N=%d K=%d: %s\n", N, K, ok ? "ok" : "MISMATCH");
  }
  // T3 kernels: GEMV and 6-row tiles == FP32 panel kernels on the dequantised matrix (odd N exercises padding)
  for (auto [N, K] : {std::pair<int, int>{6563, 1024}, {1024, 4096}, {48, 64}, {16, 32}}) {
    auto blk = random_q8(N, K, rng);
    const int np = (N + kNR - 1) / kNR;
    std::vector<int8_t> Q(static_cast<size_t>(np) * K * kNR);
    std::vector<uint16_t> S(static_cast<size_t>(np) * (K / 32) * kNR);
    pack_q8_nk(blk.data(), N, K, Q.data(), S.data());
    turbo_gguf::Tensor t; t.shape = {N, K}; t.type = 8; t.data = blk.data();
    const auto w = turbo_gguf::dequant(t);
    float* P = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&P), 64, static_cast<size_t>(np) * K * kNR * 4)) return 2;
    pack_nk(w.data(), N, K, P);
    std::vector<float> X(static_cast<size_t>(6) * K), a(static_cast<size_t>(np) * kNR), g(a.size());
    for (auto& v : X) v = xv(rng);
    gemv_panels(P, X.data(), K, np, a.data());
    gemv_q8_panels(Q.data(), S.data(), X.data(), K, np, g.data());
    bool ok = std::memcmp(a.data(), g.data(), a.size() * 4) == 0;
    for (int mr = 1; mr <= 6; ++mr)
      for (int p : {0, np - 1}) {
        float ya[6 * kNR], yb[6 * kNR];
        gemm_tile6(P + static_cast<size_t>(p) * K * kNR, X.data(), K, K, mr, ya, kNR);
        gemm_q8_tile6(Q.data() + static_cast<size_t>(p) * K * kNR, S.data() + static_cast<size_t>(p) * (K / 32) * kNR,
                      X.data(), K, K, mr, yb, kNR);
        ok = ok && std::memcmp(ya, yb, sizeof(float) * mr * kNR) == 0 &&
             std::memcmp(ya, a.data() + p * kNR, sizeof(float) * kNR) == 0;
      }
    free(P);
    bad += !ok;
    std::printf("gemv/tile6 q8 vs fp32 N=%d K=%d: %s\n", N, K, ok ? "ok" : "MISMATCH");
  }
  struct Case { int N, K, T, act; bool res; };
  for (const Case c : {Case{1536, 256, 628, 0, false}, Case{256, 512, 628, 0, true}, Case{1024, 256, 628, 1, false},
                       Case{256, 1024, 37, 0, true}, Case{2048, 512, 300, 3, false}, Case{80, 512, 628, 0, false},
                       Case{512, 512, 1, 2, true}, Case{1536, 512, 5, 0, false}}) {
    auto blk = random_q8(c.N, c.K, rng);
    turbo_gguf::Tensor t; t.shape = {c.N, c.K}; t.type = 8; t.data = blk.data();
    const auto w = turbo_gguf::dequant(t);
    std::vector<float> bias(c.N), X(static_cast<size_t>(c.T) * c.K), R(static_cast<size_t>(c.T) * c.N);
    for (auto& v : bias) v = xv(rng);
    for (auto& v : X) v = xv(rng) * 0.3f;
    for (auto& v : R) v = xv(rng);
    vcr_lin* lf = vcr_lin_create(w.data(), bias.data(), c.N, c.K);
    vcr_lin* lq = vcr_lin_create_q8(blk.data(), bias.data(), c.N, c.K);
    std::vector<float> yf(R), yq(R);  // in-place residual like the flow blocks
    vcr_linear(r, lf, X.data(), c.T, c.K, yf.data(), c.N, c.res ? yf.data() : nullptr, c.act);
    vcr_linear(r, lq, X.data(), c.T, c.K, yq.data(), c.N, c.res ? yq.data() : nullptr, c.act);
    const bool ok = std::memcmp(yf.data(), yq.data(), yf.size() * 4) == 0;
    bad += !ok;
    std::printf("vcr_linear q8 vs fp32 N=%d K=%d T=%d act=%d res=%d: %s\n", c.N, c.K, c.T, c.act, c.res, ok ? "ok" : "MISMATCH");
    vcr_lin_destroy(lf);
    vcr_lin_destroy(lq);
  }
  vcr_destroy(r);
  std::printf("%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
