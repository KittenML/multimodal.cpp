// FlashAttention-2 v2.6.3 forward, hdim 64, fp16, non-causal, with 64-row query tiles (upstream's sm8x choice for
// hdim 64 is 128-row tiles). Opt-in (VCW_FA2_M64=1): at T = 1,500 and batch 1 the 128-row tiling leaves the last
// wave of thread blocks 30% full on 28 SMs; 64-row tiles halve the tail. Each query row's arithmetic is unchanged
// (same 128-key blocks, same per-warp 16-row MMA tiles, same online-softmax order), so the output is the same.
#include "flash_fwd_launch_template.h"

void vcw_fa2_run_m64(Flash_fwd_params& params, cudaStream_t stream) {
  run_flash_fwd<Flash_fwd_kernel_traits<64, 64, 128, 4, false, false, cutlass::half_t>, false, false>(params, stream);
}
