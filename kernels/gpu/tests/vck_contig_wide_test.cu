// vck_contig_wide_test: regression for contiguous-tap convolution at long lengths.
// vck_conv1d used to return -3 for CONTIG-tap convs (cin <= 96 or dil >= 6) once a 16-column tile (PHASE-only) won
// choose_tile() at long lengths. Every shape below must return 0. Exit 0 = pass, 1 = fail, 77 = no device.
#include "../common/vck_runtime.h"
#include "../include/vck/vck.h"

#include <cstdio>

#if defined(VCK_HIP)
#define tMalloc hipMalloc
#define tFree hipFree
#define tMemset hipMemset
#define tSync hipDeviceSynchronize
#define tGetCount hipGetDeviceCount
#define tSuccess hipSuccess
#else
#define tMalloc cudaMalloc
#define tFree cudaFree
#define tMemset cudaMemset
#define tSync cudaDeviceSynchronize
#define tGetCount cudaGetDeviceCount
#define tSuccess cudaSuccess
#endif

int main() {
  int n = 0;
  if (tGetCount(&n) != tSuccess || n == 0) { std::printf("no device: skip\n"); return 77; }
  const int cins[] = {64, 128}, Ks[] = {3, 7, 11}, dils[] = {1, 3, 5, 6}, Ls[] = {2000, 8000, 24000, 48000};
  int bad = 0, total = 0;
  for (int cin : cins) for (int K : Ks) for (int d : dils) for (int L : Ls) {
    const int cout = cin, pad = (K * d - d) / 2;
    const size_t nf = vck_conv1d_packed_floats(cin, cout, K);
    float *wp, *x, *y, *b, *al, *ia;
    tMalloc((void**)&wp, nf * 4); tMemset(wp, 0, nf * 4);
    tMalloc((void**)&x, (size_t)cin * L * 4); tMemset(x, 0, (size_t)cin * L * 4);
    tMalloc((void**)&y, (size_t)cout * L * 4);
    tMalloc((void**)&b, cout * 4); tMemset(b, 0, cout * 4);
    tMalloc((void**)&al, cin * 4); tMemset(al, 0, cin * 4);
    tMalloc((void**)&ia, cin * 4); tMemset(ia, 0, cin * 4);
    vck_conv1d_args a{};
    a.x = x; a.x_bstride = (long long)cin * L; a.y = y; a.y_bstride = (long long)cout * L; a.wp = wp; a.bias = b;
    a.out_scale = 1.f; a.B = 1; a.cin = cin; a.cout = cout; a.lin = L; a.lout = L; a.K = K; a.dil = d; a.pad = pad;
    a.pre = VCK_PRE_SNAKE; a.alpha = al; a.inv_alpha = ia;
    const int rc = vck_conv1d(&a, nullptr);
    const bool ok = rc == 0 && tSync() == tSuccess;
    ++total;
    if (!ok) { ++bad; std::printf("FAIL cin=%d K=%d dil=%d L=%d rc=%d\n", cin, K, d, L, rc); }
    tFree(wp); tFree(x); tFree(y); tFree(b); tFree(al); tFree(ia);
  }
  std::printf("vck_contig_wide_test: %d/%d shapes ok\n", total - bad, total);
  return bad ? 1 : 0;
}
