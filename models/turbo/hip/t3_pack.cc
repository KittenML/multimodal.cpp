#include "t3_pack.h"

#include <algorithm>
#include <cstring>

#include "gpu_compat.h"
#include "pack.h"
#include "turbo_t3.h"

namespace tth {

namespace {
constexpr int kD = 1024, kVS = 6563, kVSPad = 6592, kNL = 24;
constexpr int64_t kPageBytes = (int64_t)kNL * 2 * 64 * kD * 4;

// GGUF Q8_0 rows [N][K/32] x {f16 d; int8 q[32]} -> k_gemm's Q8 tile layout (t3_kernels.cuh) for S K-splits:
// quants [tile*S + split][KPT/4][256 threads][16 bytes] (thread t = column group t&7, k group t>>3; byte 4*j + c = column
// 4*(t&7) + c of the tile at k = split*32*KPT + (t>>3)*KPT + j), then scales [tile*S + split][KPT blocks][32 columns].
// Rows >= rows_in (padding up to N) are zero blocks. Same bytes as Q8_0: N*K + N*K/16.
std::vector<uint8_t> tile_q8(const uint8_t* g, int rows_in, int N, int K, int S) {
  const int KPT = K / S / 32, nb = K / 32;
  const size_t qbytes = (size_t)N * K;
  std::vector<uint8_t> out(qbytes + qbytes / 16, 0);
  uint16_t* sc = reinterpret_cast<uint16_t*>(out.data() + qbytes);
  for (int tile = 0; tile < N / 32; ++tile)
    for (int split = 0; split < S; ++split) {
      const size_t ts = (size_t)tile * S + split;
      uint8_t* q = out.data() + ts * KPT * 1024;
      for (int t = 0; t < 256; ++t)
        for (int j = 0; j < KPT; ++j)
          for (int c = 0; c < 4; ++c) {
            const int n = tile * 32 + (t & 7) * 4 + c, k = split * 32 * KPT + (t >> 3) * KPT + j;
            if (n < rows_in) q[((size_t)(j / 4) * 256 + t) * 16 + (j % 4) * 4 + c] = g[((size_t)n * nb + k / 32) * 34 + 2 + k % 32];
          }
      for (int b = 0; b < KPT; ++b)
        for (int col = 0; col < 32; ++col) {
          const int n = tile * 32 + col, kb = split * KPT + b;
          if (n < rows_in) std::memcpy(&sc[(ts * KPT + b) * 32 + col], g + ((size_t)n * nb + kb) * 34, 2);
        }
    }
  return out;
}
}  // namespace

T3Device::~T3Device() {
  if (eng) t3_destroy(eng);
  for (void* d : allocs) hipFree(d);
}

bool t3_from_pack(Pack& pk, int max_slots, int max_suffix, int max_rows, double kv_mb, bool graphs, T3Device* out,
                  std::string* err) {
  std::vector<uint64_t> ptrs;
  // Two passes over the tensors: the first only sizes the Q8_0 uploads, the second copies them into one allocation
  // (WSL2's ROCm rounds every allocation over 1 MiB up to a 2 MiB multiple: ~130 MiB lost over 100 matrices).
  bool sizing = true;
  uint8_t* arena = nullptr;
  size_t arena_used = 0;
  auto up = [&](const std::string& name, std::vector<int64_t> shape) -> bool {
    const PackTensor* t = pk.get(name, shape);
    if (!t || t->dtype != 0) {
      *err = t ? name + " is not f32" : pk.error();
      return false;
    }
    if (sizing) {
      ptrs.push_back(0);
      return true;
    }
    void* d = nullptr;
    if (hipMalloc(&d, t->nbytes) != hipSuccess) {
      *err = "device alloc " + name;
      return false;
    }
    out->allocs.push_back(d);
    if (hipMemcpy(d, t->data, t->nbytes, hipMemcpyHostToDevice) != hipSuccess) {
      *err = "upload " + name;
      return false;
    }
    out->bytes += t->nbytes;
    ptrs.push_back((uint64_t)(uintptr_t)d);
    return true;
  };
  // GGUF packs keep Q8_0 tensors Q8_0 (dtype 3, pack_gguf.cc): upload those bytes (matrices retiled for k_gemm's Q8
  // mode) and give t3_create a null fp32 pointer in their place.
  auto upload = [&](const void* host, size_t bytes, const std::string& name) -> uint64_t {
    uint8_t* d = arena + arena_used;
    arena_used += (bytes + 255) & ~(size_t)255;
    if (sizing) return 1;  // placeholder: nothing is uploaded in the sizing pass
    if (hipMemcpy(d, host, bytes, hipMemcpyHostToDevice) != hipSuccess) {
      *err = "upload " + name;
      return 0;
    }
    out->bytes += bytes;
    return (uint64_t)(uintptr_t)d;
  };
  std::vector<uint64_t> q8(1 + 4 * kNL, 0);
  // Q8_0 weight [N][K] (torch [out][in]) -> retiled copy for S splits; rows padded to N_pad.
  auto upq = [&](const std::string& name, int N_pad, int K, int S, uint64_t* slot) -> bool {
    const PackTensor* t = pk.find(name);
    if (!t || t->dtype != 3 || t->dims.size() != 2 || t->dims[1] != K || t->dims[0] > N_pad) {
      *err = "bad Q8_0 tensor " + name;
      return false;
    }
    if (sizing) {
      *slot = upload(nullptr, (size_t)N_pad * K + (size_t)N_pad * K / 16, name);  // tile_q8's size
      ptrs.push_back(0);
      return true;
    }
    const std::vector<uint8_t> tiled = tile_q8((const uint8_t*)t->data, (int)t->dims[0], N_pad, K, S);
    *slot = upload(tiled.data(), tiled.size(), name);
    ptrs.push_back(0);
    return *slot != 0;
  };
  auto table = [&](const std::string& name, std::vector<int64_t> rows_shape, uint64_t* q8_out) -> bool {
    const PackTensor* t = pk.find(name + "_q8");
    if (t && t->dtype == 3 && t->dims.size() == 2 && t->dims[1] == kD) {
      *q8_out = upload(t->data, t->nbytes, name);
      ptrs.push_back(0);
      return *q8_out != 0;
    }
    const PackTensor* f = pk.find(name);
    if (!f) {
      *err = "pack has no " + name;
      return false;
    }
    return up(name, {rows_shape.empty() ? f->dims[0] : rows_shape[0], kD});
  };
  auto mat = [&](const std::string& name, int K, int N, int S, uint64_t* slot) -> bool {
    return pk.find(name + "_q8") ? upq(name + "_q8", N, K, S, slot) : up(name, {K, N});
  };
  uint64_t wpe_q = 0, temb_q = 0, semb_q = 0;
  auto load = [&]() -> bool {
    ptrs.clear();
    std::fill(q8.begin(), q8.end(), 0);
    // split counts as turbo_t3.cu: head 2, qkv 2, proj 4, fc 2, fcp 8
    bool ok = table("t3.wpe", {}, &wpe_q) && table("t3.text_emb", {}, &temb_q) && table("t3.speech_emb", {kVS}, &semb_q) &&
              up("t3.ln_f.w", {kD}) && up("t3.ln_f.b", {kD}) &&
              (pk.find("t3.head_q8") ? upq("t3.head_q8", kVSPad, kD, 2, &q8[0]) : up("t3.head_t", {kD, kVSPad})) &&
              up("t3.head_b", {kVSPad});
    for (int l = 0; ok && l < kNL; ++l) {
      const std::string p = "t3.h" + std::to_string(l) + ".";
      uint64_t* q = &q8[1 + 4 * l];
      ok = up(p + "ln1_w", {kD}) && up(p + "ln1_b", {kD}) && mat(p + "attn_w", kD, 3 * kD, 2, &q[0]) &&
           up(p + "attn_b", {3 * kD}) && mat(p + "proj_w", kD, kD, 4, &q[1]) && up(p + "proj_b", {kD}) &&
           up(p + "ln2_w", {kD}) && up(p + "ln2_b", {kD}) && mat(p + "fc_w", kD, 4 * kD, 2, &q[2]) &&
           up(p + "fc_b", {4 * kD}) && mat(p + "fcp_w", 4 * kD, kD, 8, &q[3]) && up(p + "fcp_b", {kD});
    }
    return ok;
  };
  if (!load()) return false;
  if (arena_used) {
    void* d = nullptr;
    if (hipMalloc(&d, arena_used) != hipSuccess) {
      *err = "device alloc t3 weights";
      return false;
    }
    out->allocs.push_back(d);
    arena = (uint8_t*)d;
  }
  sizing = false;
  arena_used = 0;
  if (!load()) return false;
  const int kv_pages = std::max(2, (int)((int64_t)(kv_mb * 1048576.0) / kPageBytes));
  out->eng = t3_create(ptrs.data(), (int)ptrs.size(), max_slots, max_suffix, max_rows, kv_pages);
  if (!out->eng) {
    *err = std::string("t3_create: ") + t3_last_error();
    return false;
  }
  out->bytes += (uint64_t)kv_pages * kPageBytes;
  if (t3_set_q8(out->eng, q8.data(), (int)q8.size()) < 0 ||
      t3_set_emb_q8(out->eng, (const void*)(uintptr_t)temb_q, (const void*)(uintptr_t)semb_q,
                    (const void*)(uintptr_t)wpe_q) < 0) {
    *err = std::string("t3 Q8_0: ") + t3_last_error();
    return false;
  }
  if (t3_weights_copied(out->eng)) {  // the engine streams its own tile-contiguous copies: drop the row-major ones
    std::vector<int> idx = {5};
    for (int l = 0; l < kNL; ++l)
      for (int o : {2, 4, 8, 10}) idx.push_back(7 + 12 * l + o);
    for (int i : idx) {
      void* d = (void*)(uintptr_t)ptrs[i];
      auto it = std::find(out->allocs.begin(), out->allocs.end(), d);
      if (it != out->allocs.end()) {
        hipFree(d);
        out->allocs.erase(it);
      }
    }
  }
  t3_set_graphs(out->eng, graphs ? 1 : 0);
  const PackTensor* pre = pk.find("t3.prefix");
  if (!pre || pre->dims.size() != 2 || pre->dims[1] != kD) {
    *err = "pack has no t3.prefix";
    return false;
  }
  if (t3_set_prefix(out->eng, (const float*)pre->data, (int)pre->dims[0]) < 0) {
    *err = std::string("t3_set_prefix: ") + t3_last_error();
    return false;
  }
  return true;
}

}  // namespace tth
