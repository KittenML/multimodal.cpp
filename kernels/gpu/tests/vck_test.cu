// vck_test: device test of the vck kernels against a scalar fp64 CPU reference (ctest label gpu; CUDA and HIP).
//
// For every case it checks:
//   1. accuracy: max |gpu - ref64| / max |ref64| <= 1e-5 (fp32 FFMA class; the measured worst case is ~2.6e-6);
//   2. batch invariance: each row of a B=3 call is byte-identical to the same row run alone at B=1;
//   3. tuning invariance: the bytes after vck_conv1d_tune (any tile / tap mode / row merge) equal the untuned bytes;
//   4. LSTM: persistent == unrolled (byte-identical: same arithmetic; the unrolled form synchronises through kernel
//      boundaries, so equality also proves the persistent kernel's cross-block h exchange), 20 re-runs identical,
//      variable lengths (pack_padded semantics), rows at B=3 == B=1.
// Exit code 0 = pass, 1 = fail, 77 = no device (ctest SKIP_RETURN_CODE).
#include "../common/vck_runtime.h"
#include "../include/vck/vck.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(VCK_HIP)
#define tMalloc hipMalloc
#define tFree hipFree
#define tMemcpy hipMemcpy
#define tH2D hipMemcpyHostToDevice
#define tD2H hipMemcpyDeviceToHost
#define tSync hipDeviceSynchronize
#define tGetCount hipGetDeviceCount
#else
#define tMalloc cudaMalloc
#define tFree cudaFree
#define tMemcpy cudaMemcpy
#define tH2D cudaMemcpyHostToDevice
#define tD2H cudaMemcpyDeviceToHost
#define tSync cudaDeviceSynchronize
#define tGetCount cudaGetDeviceCount
#endif

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
      ++g_fail;                                  \
    }                                            \
  } while (0)

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t n_) : n(n_) {
    if (tMalloc((void**)&p, sizeof(T) * (n ? n : 1)) != 0) { std::printf("device alloc failed\n"); std::exit(1); }
  }
  Dev(const std::vector<T>& h) : Dev(h.size()) { tMemcpy(p, h.data(), sizeof(T) * n, tH2D); }
  ~Dev() { tFree(p); }
  std::vector<T> get() const {
    std::vector<T> h(n);
    tMemcpy(h.data(), p, sizeof(T) * n, tD2H);
    return h;
  }
};

std::vector<float> randv(size_t n, float sc, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.f, 1.f);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g) * sc;
  return v;
}

struct ConvCase {
  const char* name;
  int cin, cout, lin, K, ds, pad, tr, pre;
  bool res;
  float scale;
  int ksplit = 0;
};

double pre64(int pre, double v, double slope, double alpha, double inv, double sc, double sh) {
  if (pre == VCK_PRE_AFFINE_SNAKE || pre == VCK_PRE_AFFINE_LEAKY) v = v * sc + sh;
  if (pre == VCK_PRE_LEAKY || pre == VCK_PRE_AFFINE_LEAKY) return v > 0 ? v : v * slope;
  if (pre == VCK_PRE_SNAKE || pre == VCK_PRE_AFFINE_SNAKE) {
    const double s = std::sin(v * alpha);
    return v + inv * s * s;
  }
  return v;
}

// fp64 reference: Conv1d (w [cout][cin][K], dilation ds) or ConvTranspose1d (w [cin][cout][K], stride ds).
std::vector<double> conv_ref(const ConvCase& c, int B, int lout, const std::vector<float>& x, const std::vector<float>& w,
                             const std::vector<float>& bias, const std::vector<float>& res, const std::vector<float>& alpha,
                             const std::vector<float>& inv, const std::vector<float>& asc, const std::vector<float>& ash) {
  std::vector<double> y((size_t)B * c.cout * lout, 0.0);
  for (int b = 0; b < B; ++b) {
    std::vector<double> xp((size_t)c.cin * c.lin);
    for (int ci = 0; ci < c.cin; ++ci)
      for (int t = 0; t < c.lin; ++t) {
        const size_t o = (size_t)b * c.cin + ci;
        xp[(size_t)ci * c.lin + t] = pre64(c.pre, x[((size_t)b * c.cin + ci) * c.lin + t], 0.1, alpha.empty() ? 0 : alpha[ci],
                                          inv.empty() ? 0 : inv[ci], asc.empty() ? 1 : asc[o], ash.empty() ? 0 : ash[o]);
      }
    double* yb = &y[(size_t)b * c.cout * lout];
    if (!c.tr) {
      for (int co = 0; co < c.cout; ++co)
        for (int t = 0; t < lout; ++t) {
          double a = 0;
          for (int ci = 0; ci < c.cin; ++ci)
            for (int k = 0; k < c.K; ++k) {
              const int s = t - c.pad + k * c.ds;
              if (s >= 0 && s < c.lin) a += (double)w[((size_t)co * c.cin + ci) * c.K + k] * xp[(size_t)ci * c.lin + s];
            }
          yb[(size_t)co * lout + t] = a;
        }
    } else {
      for (int ci = 0; ci < c.cin; ++ci)
        for (int i = 0; i < c.lin; ++i)
          for (int k = 0; k < c.K; ++k) {
            const int t = i * c.ds - c.pad + k;
            if (t < 0 || t >= lout) continue;
            for (int co = 0; co < c.cout; ++co)
              yb[(size_t)co * lout + t] += (double)w[((size_t)ci * c.cout + co) * c.K + k] * xp[(size_t)ci * c.lin + i];
          }
    }
    for (int co = 0; co < c.cout; ++co)
      for (int t = 0; t < lout; ++t) {
        double v = yb[(size_t)co * lout + t] + bias[co];
        if (c.res) v += res[((size_t)b * c.cout + co) * lout + t];
        yb[(size_t)co * lout + t] = v * c.scale;
      }
  }
  return y;
}

void run_conv_case(const ConvCase& c, void* st) {
  const int B = 3;
  const int lout = c.tr ? (c.lin - 1) * c.ds - 2 * c.pad + c.K : c.lin + 2 * c.pad - c.ds * (c.K - 1);
  const auto x = randv((size_t)B * c.cin * c.lin, 0.5f, 11);
  const auto w = randv((size_t)c.cin * c.cout * c.K, 1.f / std::sqrt((float)c.cin * c.K), 12);
  const auto bias = randv(c.cout, 0.1f, 13);
  const auto res = c.res ? randv((size_t)B * c.cout * lout, 0.3f, 14) : std::vector<float>();
  std::vector<float> alpha, inv, asc, ash;
  if (c.pre == VCK_PRE_SNAKE || c.pre == VCK_PRE_AFFINE_SNAKE) {
    alpha = randv(c.cin, 0.3f, 15);
    for (auto& a : alpha) a = 1.f + std::fabs(a);
    for (float a : alpha) inv.push_back(1.f / (a + 1e-9f));
  }
  if (c.pre == VCK_PRE_AFFINE_SNAKE || c.pre == VCK_PRE_AFFINE_LEAKY) {
    asc = randv((size_t)B * c.cin, 0.2f, 16);
    for (auto& a : asc) a += 1.f;
    ash = randv((size_t)B * c.cin, 0.2f, 17);
  }
  std::vector<float> wp(c.tr ? vck_convt1d_packed_floats(c.cin, c.cout, c.K, c.ds) : vck_conv1d_packed_floats(c.cin, c.cout, c.K));
  if (c.tr) vck_convt1d_pack(w.data(), c.cin, c.cout, c.K, c.ds, wp.data());
  else vck_conv1d_pack(w.data(), c.cin, c.cout, c.K, wp.data());
  Dev<float> dx(x), dwp(wp), db(bias), dy((size_t)B * c.cout * lout), dy1((size_t)c.cout * lout);
  Dev<float> dres(res.empty() ? std::vector<float>(1) : res), dal(alpha.empty() ? std::vector<float>(1) : alpha),
      dinv(inv.empty() ? std::vector<float>(1) : inv), dsc(asc.empty() ? std::vector<float>(1) : asc),
      dsh(ash.empty() ? std::vector<float>(1) : ash);
  vck_conv1d_args a{};
  a.x = dx.p; a.x_bstride = (long long)c.cin * c.lin; a.y = dy.p; a.y_bstride = (long long)c.cout * lout;
  a.wp = dwp.p; a.bias = db.p; a.res = c.res ? dres.p : nullptr; a.res_bstride = (long long)c.cout * lout;
  a.out_scale = c.scale; a.B = B; a.cin = c.cin; a.cout = c.cout; a.lin = c.lin; a.lout = lout;
  a.K = c.K; a.dil = c.ds; a.pad = c.pad; a.transposed = c.tr; a.pre = c.pre; a.slope = 0.1f;
  a.alpha = alpha.empty() ? nullptr : dal.p; a.inv_alpha = inv.empty() ? nullptr : dinv.p;
  a.aff_scale = asc.empty() ? nullptr : dsc.p; a.aff_shift = ash.empty() ? nullptr : dsh.p;
  a.ksplit = c.ksplit;
  Dev<float> dws(vck_conv1d_ws_floats(&a));
  a.ws = dws.n ? dws.p : nullptr;
  int rc = vck_conv1d(&a, st);
  tSync();
  CHECK(rc == 0, "%s: vck_conv1d rc=%d", c.name, rc);
  if (rc) return;
  const auto y = dy.get();
  const auto ref = conv_ref(c, B, lout, x, w, bias, res, alpha, inv, asc, ash);
  double mx = 0, me = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    mx = std::fmax(mx, std::fabs(ref[i]));
    me = std::fmax(me, std::fabs(ref[i] - (double)y[i]));
  }
  const double rel = me / (mx > 0 ? mx : 1);
  CHECK(rel <= 1e-5, "%s: max rel err %.3g", c.name, rel);
  // batch invariance: every row alone at B=1 (pointers offset into the same buffers)
  int rows_eq = 0;
  for (int b = 0; b < B; ++b) {
    vck_conv1d_args a1 = a;
    a1.B = 1; a1.x = dx.p + (size_t)b * c.cin * c.lin; a1.y = dy1.p;
    if (c.res) a1.res = dres.p + (size_t)b * c.cout * lout;
    if (a1.aff_scale) { a1.aff_scale = dsc.p + (size_t)b * c.cin; a1.aff_shift = dsh.p + (size_t)b * c.cin; }
    rc = vck_conv1d(&a1, st);
    tSync();
    const auto y1 = dy1.get();
    rows_eq += rc == 0 && !std::memcmp(y1.data(), &y[(size_t)b * c.cout * lout], sizeof(float) * c.cout * lout);
  }
  CHECK(rows_eq == B, "%s: batch invariance %d/%d rows", c.name, rows_eq, B);
  // tuning never changes bytes
  const int choice = vck_conv1d_tune(&a, st);
  rc = vck_conv1d(&a, st);
  tSync();
  const auto yt = dy.get();
  CHECK(choice >= 0 && rc == 0 && !std::memcmp(yt.data(), y.data(), sizeof(float) * y.size()),
        "%s: tuned bytes differ (choice %d rc %d)", c.name, choice, rc);
  std::printf("conv %-22s lout %6d rel %.2e rows %d/%d tuned-choice %d\n", c.name, lout, rel, rows_eq, B, choice);
}

double sig(double v) { return 1.0 / (1.0 + std::exp(-v)); }

void run_lstm(void* st) {
  const int B = 3, T = 41, H = 256, ND = 2;
  const std::vector<int> lens = {41, 29, 7};
  const auto gin = randv((size_t)B * T * ND * 4 * H, 0.8f, 21);   // [B][T][ND*4H], bias already folded in
  const auto whh = randv((size_t)ND * 4 * H * H, 1.f / 16.f, 22);  // [ND][4H][H]
  // fp64 reference (PyTorch semantics, pack_padded)
  std::vector<double> ref((size_t)B * ND * H * T, 0.0);
  for (int b = 0; b < B; ++b)
    for (int d = 0; d < ND; ++d) {
      std::vector<double> h(H, 0.0), c(H, 0.0), hn(H);
      for (int s = 0; s < lens[b]; ++s) {
        const int t = d == 0 ? s : lens[b] - 1 - s;
        for (int u = 0; u < H; ++u) {
          double g[4];
          for (int q = 0; q < 4; ++q) {
            double a = gin[((size_t)b * T + t) * ND * 4 * H + (size_t)d * 4 * H + (size_t)q * H + u];
            const float* wr = &whh[((size_t)d * 4 * H + (size_t)q * H + u) * H];
            for (int j = 0; j < H; ++j) a += (double)wr[j] * h[j];
            g[q] = a;
          }
          c[u] = sig(g[1]) * c[u] + sig(g[0]) * std::tanh(g[2]);
          hn[u] = sig(g[3]) * std::tanh(c[u]);
          ref[((size_t)b * ND * H + (size_t)d * H + u) * T + t] = hn[u];
        }
        h = hn;
      }
    }
  std::vector<float> wp(vck_lstm_packed_floats(H, ND));
  vck_lstm_pack(whh.data(), H, ND, wp.data());
  Dev<float> dg(gin), dwp(wp), dwhh(whh), dout((size_t)B * ND * H * T), dout1((size_t)ND * H * T);
  Dev<int> dl(lens);
  Dev<char> ws(vck_lstm_workspace_bytes(B, H, ND));
  int rc = vck_lstm_persistent(dg.p, dwp.p, dl.p, B, T, H, ND, dout.p, ws.p, st);
  tSync();
  CHECK(rc == 0, "lstm persistent rc=%d", rc);
  if (rc) return;
  const auto o = dout.get();
  double mx = 0, me = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    mx = std::fmax(mx, std::fabs(ref[i]));
    me = std::fmax(me, std::fabs(ref[i] - (double)o[i]));
  }
  CHECK(me / mx <= 1e-5, "lstm max rel err %.3g", me / mx);
  int same = 0;
  for (int r = 0; r < 20; ++r) {
    vck_lstm_persistent(dg.p, dwp.p, dl.p, B, T, H, ND, dout.p, ws.p, st);
    tSync();
    same += !std::memcmp(dout.get().data(), o.data(), sizeof(float) * o.size());
  }
  CHECK(same == 20, "lstm re-runs identical %d/20", same);
  rc = vck_lstm_unrolled(dg.p, dwhh.p, dl.p, B, T, H, ND, dout.p, ws.p, st);
  tSync();
  const auto ou = dout.get();
  CHECK(rc == 0 && !std::memcmp(ou.data(), o.data(), sizeof(float) * o.size()), "lstm persistent != unrolled (rc %d)", rc);
  int rows_eq = 0;
  for (int b = 0; b < B; ++b) {
    rc = vck_lstm_persistent(dg.p + (size_t)b * T * ND * 4 * H, dwp.p, dl.p + b, 1, T, H, ND, dout1.p, ws.p, st);
    tSync();
    rows_eq += rc == 0 && !std::memcmp(dout1.get().data(), &o[(size_t)b * ND * H * T], sizeof(float) * ND * H * T);
  }
  CHECK(rows_eq == B, "lstm batch invariance %d/%d rows", rows_eq, B);
  std::printf("lstm B=%d T=%d H=%d varlen rel %.2e reruns %d/20 persistent==unrolled %d rows %d/%d\n", B, T, H, me / mx,
              same, (int)!std::memcmp(ou.data(), o.data(), sizeof(float) * o.size()), rows_eq, B);
}

}  // namespace

int main() {
  int n = 0;
  if (tGetCount(&n) != 0 || n == 0) {
    std::printf("no GPU: skipped\n");
    return 77;
  }
  void* st = nullptr;  // default stream
  const ConvCase cases[] = {
      {"k1_proj", 64, 96, 50, 1, 1, 0, 0, VCK_PRE_NONE, false, 1.f},
      {"k3_d1_res_scale", 40, 72, 300, 3, 1, 1, 0, VCK_PRE_NONE, true, 0.5f},
      {"k3_d5_leaky", 48, 48, 257, 3, 5, 5, 0, VCK_PRE_LEAKY, false, 1.f},
      {"k5_d2_snake", 33, 40, 199, 5, 2, 4, 0, VCK_PRE_SNAKE, true, 1.f},
      {"k7_d3_affsnake", 64, 64, 300, 7, 3, 9, 0, VCK_PRE_AFFINE_SNAKE, false, 1.f},
      {"k7_d12_contig", 24, 24, 700, 7, 12, 36, 0, VCK_PRE_LEAKY, true, 1.f},
      {"k11_d1", 32, 136, 130, 11, 1, 5, 0, VCK_PRE_AFFINE_LEAKY, false, 1.f},
      {"k2_valid", 20, 30, 91, 2, 1, 0, 0, VCK_PRE_NONE, false, 1.f},
      {"post_cout1", 24, 1, 900, 7, 1, 3, 0, VCK_PRE_LEAKY, false, 1.f},
      {"post_cout3_d2", 16, 3, 400, 5, 2, 4, 0, VCK_PRE_NONE, false, 1.f},
      {"ct16s8", 48, 24, 60, 16, 8, 4, 1, VCK_PRE_NONE, false, 1.f},
      {"ct11s5_leaky", 40, 20, 77, 11, 5, 3, 1, VCK_PRE_LEAKY, false, 1.f},
      {"ct7s3_snake", 24, 12, 90, 7, 3, 2, 1, VCK_PRE_SNAKE, false, 1.f},
      {"ct20s10", 64, 32, 31, 20, 10, 5, 1, VCK_PRE_NONE, false, 1.f},
      {"ct12s6_res", 32, 16, 45, 12, 6, 3, 1, VCK_PRE_NONE, true, 1.f},
      // split-K (bytes differ from the unsplit call; the checks are against fp64 and across B / tiles)
      {"split3_k7_res_scale", 96, 40, 150, 7, 1, 3, 0, VCK_PRE_LEAKY, true, 0.5f, 3},
      {"split4_k3_d5", 130, 64, 200, 3, 5, 5, 0, VCK_PRE_NONE, false, 1.f, 4},
      {"split2_ct16s8", 64, 24, 40, 16, 8, 4, 1, VCK_PRE_NONE, true, 1.f, 2},
      {"split5_k1_contig", 70, 24, 90, 1, 1, 0, 0, VCK_PRE_AFFINE_SNAKE, false, 1.f, 5},
  };
  for (const auto& c : cases) run_conv_case(c, st);
  run_lstm(st);
  std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}
