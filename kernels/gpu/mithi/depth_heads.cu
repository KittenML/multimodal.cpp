// Mithi prosody writer: all 13 depth heads + device sampler + per-row state update in ONE kernel (MITHI-11).
//
// Replaces ~370 tiny torch kernels per writer step (13 x [Linear, GELU, Linear, softmax, sort, cumsum, ..., argmax,
// embedding, adds] plus the integer code rules) that dominated the step on an idle GPU and, on a busy GPU, each waited
// behind decoder convolutions for free SMs.
//
// Semantics (mithi_tts/prosody.py:132-163, 166-173), per row, heads k = 0..12 in order:
//   z = W2_k gelu(W1_k acc + b1_k) + b2_k
//   heads 1..3 (voicing, temperature 0): c = argmax z (first max)
//   other heads: p = softmax(z * (1/0.7)); sort descending; keep = cumsum - sp < top_p; sp *= keep;
//                c = sorted_index[argmax((sp / sum sp) / q_j)], q_j = row j of the exact torch Exp(1) draw table
//   heads 2..8 skipped (fixed code, no draw) when unvoiced; pitch/energy deltas -> absolute codes with clamps;
//   breath forced to 0 unless the token is a pause, not a breath, and not the last encoder token;
//   acc += E_k[a];  e_sum = E_0[a] + 0 + E_1[a] + ...  (Python sum() order)
// fp32 everywhere. Dot products and reductions are summed in a different order than cuBLAS/torch, so a code can
// differ from the reference only at a near-tie; the integer rules and the Philox draws are identical.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define D 384
#define HID 256
#define NHEAD 13
#define NMAX 256
#define RPB 4             // rows per block
#define THREADS 256

struct HeadsArgs {
  const float* acc_in;     // [B, D]
  const float* w1;         // [13, HID, D]
  const float* b1;         // [13, HID]
  const float* w2;         // packed [sum n_k, HID]
  const float* b2;         // packed [sum n_k]
  const float* emb;        // packed [sum c_k, D]
  const float* table;      // [rows, 256]
  int table_rows;
  int64_t* jrng;         // [B]
  bool* active;            // [B]
  int64_t* tok;          // [B]
  int64_t* encpos;       // [B]
  const int64_t* enc_len;// [B]
  int64_t* t;            // [B]
  int64_t* prev_p5;      // [B]
  int64_t* prev_e3;      // [B]
  float* prev_e;           // [B, D]
  const bool* pause;       // [256]
  const int64_t* enc_ids;// [B, emax+1]
  int64_t* codes;        // [B, tmax+1, 13]
  int64_t* dec_ids;      // [B, tmax+1]
  int64_t* dec_map;      // [B, tmax+1]
  int B, emax, tmax, breath_id;
  float inv_temp, top_p;
  int n[NHEAD], w2off[NHEAD], embc[NHEAD], emboff[NHEAD];
};

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

__global__ void __launch_bounds__(THREADS) depth_heads_kernel(HeadsArgs A) {
  __shared__ float acc[RPB][D];
  __shared__ float esum[RPB][D];
  __shared__ float hid[RPB][HID];
  __shared__ float z[RPB][NMAX];
  __shared__ float sp[NMAX];
  __shared__ int sidx[NMAX];
  __shared__ float red[THREADS / 32];
  __shared__ int redi[THREADS / 32];
  __shared__ int row_code[RPB][NHEAD];
  __shared__ int ctl[RPB][4];            // 0: voiced, 1: draws, 2: chosen class
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int r0 = blockIdx.x * RPB;
  for (int i = tid; i < RPB * D; i += THREADS) {
    int r = i / D, c = i % D, b = r0 + r;
    acc[r][c] = b < A.B ? A.acc_in[(size_t)b * D + c] : 0.f;
  }
  if (tid < RPB) { ctl[tid][0] = 0; ctl[tid][1] = 0; }
  __syncthreads();

  for (int k = 0; k < NHEAD; k++) {
    const int n = A.n[k];
    // ---- hidden = gelu(W1 acc + b1): warp w computes units w, w+8, ...; lanes split D ----
    const float* W1 = A.w1 + (size_t)k * HID * D;
    for (int u = warp; u < HID; u += THREADS / 32) {
      float s[RPB];
#pragma unroll
      for (int r = 0; r < RPB; r++) s[r] = 0.f;
      for (int i = lane; i < D; i += 32) {
        float w = W1[(size_t)u * D + i];
#pragma unroll
        for (int r = 0; r < RPB; r++) s[r] = fmaf(w, acc[r][i], s[r]);
      }
#pragma unroll
      for (int r = 0; r < RPB; r++) {
        float v = warp_sum(s[r]);
        if (lane == 0) {
          float x = v + A.b1[k * HID + u];
          hid[r][u] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        }
      }
    }
    __syncthreads();
    // ---- logits = W2 hid + b2 ----
    const float* W2 = A.w2 + (size_t)A.w2off[k] * HID;
    for (int u = warp; u < n; u += THREADS / 32) {
      float s[RPB];
#pragma unroll
      for (int r = 0; r < RPB; r++) s[r] = 0.f;
      for (int i = lane; i < HID; i += 32) {
        float w = W2[(size_t)u * HID + i];
#pragma unroll
        for (int r = 0; r < RPB; r++) s[r] = fmaf(w, hid[r][i], s[r]);
      }
#pragma unroll
      for (int r = 0; r < RPB; r++) {
        float v = warp_sum(s[r]);
        if (lane == 0) z[r][u] = v + A.b2[A.w2off[k] + u];
      }
    }
    __syncthreads();
    // ---- choose a class per row ----
    const bool argmax_head = (k >= 1 && k <= 3);
    for (int r = 0; r < RPB; r++) {
      const int b = r0 + r;
      if (b >= A.B) break;
      const bool skip = (k >= 2 && k <= 8 && ctl[r][0] == 0);
      if (skip) {                       // no head evaluation semantics needed: fixed code, no draw
        if (tid == 0) ctl[r][2] = -1;
        __syncthreads();
        continue;
      }
      if (argmax_head) {
        float best = -INFINITY; int bi = 0x7fffffff;
        for (int i = tid; i < n; i += THREADS) {
          float v = z[r][i];
          if (v > best || (v == best && i < bi)) { best = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
          float ov = __shfl_xor_sync(0xffffffff, best, o); int oi = __shfl_xor_sync(0xffffffff, bi, o);
          if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { red[warp] = best; redi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
          float bb = red[0]; int ib = redi[0];
          for (int w = 1; w < THREADS / 32; w++)
            if (red[w] > bb || (red[w] == bb && redi[w] < ib)) { bb = red[w]; ib = redi[w]; }
          ctl[r][2] = ib;
        }
        __syncthreads();
        continue;
      }
      // softmax(z * inv_temp)
      float x = tid < n ? z[r][tid] * A.inv_temp : -INFINITY;
      float m = x;
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
      if (lane == 0) red[warp] = m;
      __syncthreads();
      m = red[0];
      for (int w = 1; w < THREADS / 32; w++) m = fmaxf(m, red[w]);
      __syncthreads();
      float e = tid < n ? expf(x - m) : 0.f;
      float ssum = warp_sum(e);
      if (lane == 0) red[warp] = ssum;
      __syncthreads();
      ssum = 0.f;
      for (int w = 0; w < THREADS / 32; w++) ssum += red[w];
      float p = tid < n ? e / ssum : 0.f;
      // rank (descending, ties by index) -> scatter into sorted order
      if (tid < n) z[r][tid] = x;   // scaled logits; every thread recomputes p_j bit-identically from them
      __syncthreads();
      if (tid < n) {
        int rank = 0;
        for (int j = 0; j < n; j++) {
          float pj = expf(z[r][j] - m) / ssum;
          rank += (pj > p) || (pj == p && j < tid);
        }
        sp[rank] = p;
        sidx[rank] = tid;
      }
      __syncthreads();
      if (tid == 0) {
        // keep = cumsum - sp < top_p (sequential inclusive scan), then sum of kept
        float cs = 0.f, kept = 0.f;
        const float tp = (k == 12) ? 1.0f : A.top_p;
        for (int i = 0; i < n; i++) {
          cs += sp[i];
          if (!((cs - sp[i]) < tp)) sp[i] = 0.f;
        }
        for (int i = 0; i < n; i++) kept += sp[i];
        red[0] = kept;
        int64_t jr = A.jrng[b] + ctl[r][1];
        if (jr > A.table_rows - 1) jr = A.table_rows - 1;
        redi[0] = (int)jr;
      }
      __syncthreads();
      const float kept = red[0];
      const float* q = A.table + (size_t)redi[0] * 256;
      __syncthreads();
      float rv = -INFINITY; int ri = 0x7fffffff;
      if (tid < n) { rv = (sp[tid] / kept) / q[tid]; ri = tid; }
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, rv, o); int oi = __shfl_xor_sync(0xffffffff, ri, o);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      }
      if (lane == 0) { red[warp] = rv; redi[warp] = ri; }
      __syncthreads();
      if (tid == 0) {
        float bb = red[0]; int ib = redi[0];
        for (int w = 1; w < THREADS / 32; w++)
          if (red[w] > bb || (red[w] == bb && redi[w] < ib)) { bb = red[w]; ib = redi[w]; }
        ctl[r][2] = sidx[ib];
        ctl[r][1] += 1;                 // one draw consumed
      }
      __syncthreads();
    }
    // ---- integer code rules, acc / e_sum update ----
    if (tid < RPB && r0 + tid < A.B) {
      const int r = tid, b = r0 + r;
      int c = ctl[r][2], a;
      const bool skip = (k >= 2 && k <= 8 && ctl[r][0] == 0);
      if (skip) a = (k >= 4) ? 81 : 0;
      else if (k == 4) a = min(max((int)A.prev_p5[b] + c - 80, 0), 80);
      else if (k >= 5 && k <= 8) a = min(max(row_code[r][k - 1] + c - 80, 0), 80);
      else if (k == 9) a = min(max((int)A.prev_e3[b] + c - 64, 0), 64);
      else if (k >= 10 && k <= 11) a = min(max(row_code[r][k - 1] + c - 64, 0), 64);
      else a = c;
      if (k == 12) {
        int64_t tk = A.tok[b];
        bool allowed = A.pause[tk] && tk != A.breath_id && A.encpos[b] < A.enc_len[b] - 1;
        if (!allowed) a = 0;
      }
      if (k == 1) ctl[r][0] = a;
      row_code[r][k] = a;
    }
    __syncthreads();
    const float* E = A.emb + (size_t)A.emboff[k] * D;
    for (int i = tid; i < RPB * D; i += THREADS) {
      int r = i / D, cc = i % D;
      if (r0 + r >= A.B) continue;
      float ev = E[(size_t)row_code[r][k] * D + cc];
      acc[r][cc] = acc[r][cc] + ev;
      esum[r][cc] = (k == 0) ? (ev + 0.0f) : (esum[r][cc] + ev);
    }
    __syncthreads();
  }
  // ---- outputs and state (only active rows change) ----
  for (int i = tid; i < RPB * D; i += THREADS) {
    int r = i / D, cc = i % D, b = r0 + r;
    if (b < A.B && A.active[b]) A.prev_e[(size_t)b * D + cc] = esum[r][cc];
  }
  __syncthreads();
  if (tid < RPB && r0 + tid < A.B) {
    const int r = tid, b = r0 + r;
    if (A.active[b]) {
      int64_t tt = A.t[b], ep = A.encpos[b], tk = A.tok[b];
      size_t base = (size_t)b * (A.tmax + 1) + tt;
      for (int k = 0; k < NHEAD; k++) A.codes[base * NHEAD + k] = row_code[r][k];
      A.dec_ids[base] = tk;
      A.dec_map[base] = ep;
      if (row_code[r][1] == 1) A.prev_p5[b] = row_code[r][8];
      A.prev_e3[b] = row_code[r][11];
      bool breath = row_code[r][12] == 1;
      int64_t np = breath ? ep : ep + 1;
      int64_t gi = np < A.emax ? np : A.emax;
      int64_t nt = breath ? (int64_t)A.breath_id : A.enc_ids[(size_t)b * (A.emax + 1) + gi];
      A.encpos[b] = np;
      A.tok[b] = nt;
      A.t[b] = tt + 1;
      A.jrng[b] = A.jrng[b] + ctl[r][1];
      A.active[b] = (np < A.enc_len[b]) && (tt + 1 < A.tmax);
    }
  }
}

void depth_heads(torch::Tensor acc_in, torch::Tensor w1, torch::Tensor b1, torch::Tensor w2, torch::Tensor b2,
                 torch::Tensor emb, torch::Tensor table, torch::Tensor jrng, torch::Tensor active, torch::Tensor tok,
                 torch::Tensor encpos, torch::Tensor enc_len, torch::Tensor t, torch::Tensor prev_p5,
                 torch::Tensor prev_e3, torch::Tensor prev_e, torch::Tensor pause, torch::Tensor enc_ids,
                 torch::Tensor codes, torch::Tensor dec_ids, torch::Tensor dec_map, std::vector<int64_t> n,
                 std::vector<int64_t> w2off, std::vector<int64_t> embc, std::vector<int64_t> emboff, int64_t B,
                 int64_t emax, int64_t tmax, int64_t breath_id, double inv_temp, double top_p) {
  HeadsArgs A;
  A.acc_in = acc_in.data_ptr<float>(); A.w1 = w1.data_ptr<float>(); A.b1 = b1.data_ptr<float>();
  A.w2 = w2.data_ptr<float>(); A.b2 = b2.data_ptr<float>(); A.emb = emb.data_ptr<float>();
  A.table = table.data_ptr<float>(); A.table_rows = table.size(0);
  A.jrng = jrng.data_ptr<int64_t>(); A.active = active.data_ptr<bool>(); A.tok = tok.data_ptr<int64_t>();
  A.encpos = encpos.data_ptr<int64_t>(); A.enc_len = enc_len.data_ptr<int64_t>(); A.t = t.data_ptr<int64_t>();
  A.prev_p5 = prev_p5.data_ptr<int64_t>(); A.prev_e3 = prev_e3.data_ptr<int64_t>(); A.prev_e = prev_e.data_ptr<float>();
  A.pause = pause.data_ptr<bool>(); A.enc_ids = enc_ids.data_ptr<int64_t>(); A.codes = codes.data_ptr<int64_t>();
  A.dec_ids = dec_ids.data_ptr<int64_t>(); A.dec_map = dec_map.data_ptr<int64_t>();
  A.B = B; A.emax = emax; A.tmax = tmax; A.breath_id = breath_id;
  A.inv_temp = (float)inv_temp; A.top_p = (float)top_p;
  for (int k = 0; k < NHEAD; k++) { A.n[k] = n[k]; A.w2off[k] = w2off[k]; A.embc[k] = embc[k]; A.emboff[k] = emboff[k]; }
  dim3 grid((B + RPB - 1) / RPB);
  depth_heads_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(A);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("depth_heads", &depth_heads, "Mithi writer depth heads + sampler"); }
