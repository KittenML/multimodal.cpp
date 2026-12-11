// kdep.h: C interface of the native HIP depformer frame program (kdep.hip).
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>

extern "C" {

struct KDepWeights {
  const void* qkv[11][4];    // [3*1024, 1024] bf16 per weight set / layer
  const void* o[11][4];      // [1024, 1024]
  const void* gu[11][4];     // [2*2048, 1024]
  const void* down[11][4];   // [1024, 2048]
  const void* n1[4];         // fp32 [1024]
  const void* n2[4];         // fp32 [1024]
  const void* hn[32];        // fp32 [1024] or null (Identity)
  const void* head[32];      // [2048, 1024]
  const void* emb[32];       // emb[k] for k >= 1: table [2049, 1024]; emb[0] unused
  int sched[32];
  float eps1[4], eps2[4], epsh[32];
};

size_t kdep_workspace_bytes(int B);
int kdep_frame(const KDepWeights* w, int B, const void* P, const void* E0, long long* out, void* ws,
               unsigned long long* ctr, unsigned long long seed, float temp, int topk, void* dbg_logits,
               hipStream_t st, int path);
void kdep_set_mode(int mode);
void kdep_set_attn_pbf16(int on);
int kdep_frame_rows(const KDepWeights* w, int B, const void* P, const void* E0, long long* out, void* ws,
                    unsigned long long* ctr, const unsigned long long* row_seed, const int* row_step, float temp,
                    int topk, void* dbg_logits, hipStream_t st);
}
