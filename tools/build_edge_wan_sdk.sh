#!/usr/bin/env bash
set -euo pipefail

prefix=${1:?usage: build_edge_wan_sdk.sh PREFIX [GPU_ARCH [CUDNN_ROOT]]}
gpu=${MM_EDGE_GPU:-cuda}
windows=0; [[ $(uname -s) == MINGW* || $(uname -s) == MSYS* ]] && windows=1  # Git Bash
case "$gpu" in
    cpu)
        blas=OpenBLAS; [[ $(uname -s) == Darwin ]] && blas=Apple  # Accelerate on macOS
        # GGML_LLAMAFILE: register-blocked tinyBLAS GEMM for F16/BF16/Q8_0 weights. Without it ggml's F16 matmul
        # converts both operands in every dot product and the Wan DiT runs at ~370 GFLOP/s on a Ryzen 9 3950X.
        gpu_flags=(-DED_GGML_CUDA=OFF -DED_GGML_HIP=OFF -DED_GGML_METAL=OFF
            -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=$blas)
        # Linux: llamafile, plus large-batch matmuls and attention as per-thread OpenBLAS SGEMMs (edge_ltx_cpu_sgemm.patch).
        # macOS uses Accelerate SGEMM instead (edge_wan_apple_cpu_*.patch).
        [[ $(uname -s) == Darwin ]] || gpu_flags+=(-DGGML_LLAMAFILE=ON -DGGML_CPU_SGEMM_BLAS=ON)
        # Windows needs only the OpenBLAS SGEMM. Clang: the kernels use vector extensions that cl does not have. OpenMP: ggml's
        # own threads spin, and with more threads than free cores they hardly get on.
        [[ $windows == 0 ]] || gpu_flags+=(-DGGML_BLAS=OFF -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)
        ;;
    cuda)
        # 90 -> 90a: the LTX denoiser's WGMMA attention needs sm_90a. Unlike 90, it does not run on newer cards: list those too.
        arch=$(sed -E 's/\b90\b/90a/g' <<<"${2:-89}")
        # No NCCL, as in the shared ggml: nothing here spans GPUs, and the library is 130 MiB of the download.
        gpu_flags=(-DED_GGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$arch" -DGGML_CUDA_NCCL=OFF)
        ;;
    rocm)
        arch=${2:-gfx1100}
        gpu_flags=(-DED_GGML_CUDA=OFF -DED_GGML_HIP=ON "-DAMDGPU_TARGETS=$arch" "-DCMAKE_HIP_ARCHITECTURES=$arch")
        ;;
    metal)
        if [[ $(uname -s) != Darwin ]]; then
            printf 'The Metal video SDK requires macOS.\n' >&2
            exit 2
        fi
        gpu_flags=(-DED_GGML_CUDA=OFF -DED_GGML_HIP=OFF -DED_GGML_METAL=ON
            -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_OSX_ARCHITECTURES=arm64)
        ;;
    ios)
        # Linux or macOS -> iOS arm64 cross build (IOS_TOOLCHAIN = CMake toolchain file for the iPhoneOS SDK).
        # Static libraries only: an iOS app links them; GGML embeds the Metal source, so no Xcode metal compiler.
        gpu_flags=(-DED_GGML_CUDA=OFF -DED_GGML_HIP=OFF -DED_GGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
            "-DCMAKE_TOOLCHAIN_FILE=${IOS_TOOLCHAIN:?set IOS_TOOLCHAIN to an iOS CMake toolchain file}"
            -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_ACCELERATE=ON
            -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 -DGGML_BACKEND_DL=OFF)
        ;;
    android)
        ndk=${ANDROID_NDK:?set ANDROID_NDK to the Android NDK root}
        gpu_flags=(-DED_GGML_CUDA=OFF -DED_GGML_HIP=OFF -DED_GGML_METAL=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF
            "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a
            -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static -DGGML_CPU_ARM_ARCH=${MM_ANDROID_ARM_ARCH:-armv8.2-a+dotprod+i8mm+fp16}
            # i8mm (2022+ flagship cores) runs the Q4_K/Q5_K repack GEMMs 1.3x faster than dotprod; phones without it
            # need MM_ANDROID_ARM_ARCH=armv8.2-a+dotprod+fp16
            -DGGML_LLAMAFILE=ON  # llamafile: register-tiled F16 GEMM (VAE convs); F32 accumulation, ED_LLAMAFILE_F16_ACC=1 for FP16
            # edge-dit writes weights in parts; ggml's repacking CPU buffer accepts only whole tensors
            # (repack.cpp: GGML_ASSERT(size == ggml_nbytes(tensor)), seen on a Galaxy S25 loading Wan 2.2 q4_k).
            -DGGML_CPU_REPACK=OFF)
        ;;
    *)
        printf 'Unsupported MM_EDGE_GPU %s. Use cpu, cuda, rocm, metal, ios or android.\n' "$gpu" >&2
        exit 2
        ;;
esac
cudnn_flags=(-DED_ENABLE_CUDNN_SDPA=OFF)
if [[ -n ${3:-} ]]; then
  if [[ $gpu != cuda ]]; then
    printf 'CUDNN_ROOT requires the CUDA build.\n' >&2
    exit 2
  fi
  cudnn_root=$(realpath -e "$3")
  test -f "$cudnn_root/include/cudnn.h"
  cudnn_flags=(-DED_ENABLE_CUDNN_SDPA=ON -DED_FETCH_CUDNN_FRONTEND=ON
    -DED_BENCHMARK_MARKERS=ON "-DCUDNN_ROOT=$cudnn_root"
    "-DCUDNN_RUNTIME_LIBRARY_DIRS=${CUDNN_RUNTIME_LIBRARY_DIRS:-$cudnn_root/lib}")
fi
mkdir -p -- "$prefix"
prefix=$(cd "$prefix" && pwd)
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
edge_revision=fb064ff05cab769707c11741e11fb69226635b39
ggml_revision=f270346d688c7bec7c56bae2ae73343aba6817ad
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT
if [[ $windows == 1 ]]; then  # paths that CMake and git understand
    prefix=$(cygpath -m "$prefix") tools=$(cygpath -m "$tools") source_dir=$(cygpath -m "$source_dir")
fi

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/THU-MIG/edge-dit.cpp.git "$edge_revision"
git -C "$source_dir" config core.autocrlf false
git -C "$source_dir" checkout -q --detach FETCH_HEAD
git -C "$source_dir" -c core.autocrlf=false submodule update --init --depth=1 third_party/ggml
test "$(git -C "$source_dir" rev-parse HEAD)" = "$edge_revision"
test "$(git -C "$source_dir/third_party/ggml" rev-parse HEAD)" = "$ggml_revision"
patches=(edge_wan_sdk.patch edge_ltx_sdk.patch edge_ltx_av_timestep_scale.patch edge_ltx_audio_stft_channels.patch edge_wan_cli.patch)
if [[ $gpu == android && ${MM_EDGE_ANDROID_SERVER:-0} != 1 ]]; then
    # Android ed-cli keeps the staging patch set its S25 timings were measured with. The multimodal runner
    # (MM_EDGE_ANDROID_SERVER=1) needs the desktop set below: the server sets mmap_weights.
    patches+=(edge_wan_android_stage_weights.patch edge_wan_android_loader_chunked.patch edge_wan_android_stage_vae.patch
        edge_wan_stage_all_bind.patch)
else
    # Wan stage_weights (server option / ED_WAN_STAGE_WEIGHTS=1): umT5, DiT and VAE each loaded for their phase only,
    # mmap_weights maps them in place (phones), and the next phase's files are prefetched into the page cache.
    patches+=(edge_wan_stage_weights.patch edge_loader_chunked.patch edge_wan_stage_vae.patch edge_wan_stage_all_bind.patch
        edge_wan_mmap_weights.patch edge_wan_stage_prefetch.patch)
fi
if [[ $gpu == ios ]]; then
    patches+=(edge_wan_ios_mmap_windows.patch edge_wan_apple_cpu_text.patch edge_wan_ios_cpu_vae.patch)
fi
patches+=(edge_loader_f16_pieces.patch)  # BF16 and quantized weights to F16 a few rows at a time, with ggml's SIMD conversion
patches+=(edge_umt5_real_prefix.patch)  # umT5 encodes only the real prompt tokens (padding is masked, then zeroed)
patches+=(edge_ltx_start_image.patch)  # LTX start and end images are resized like the publisher's (bilinear)
patches+=(edge_wan_prompt_clean.patch)  # Wan prompts cleaned like the publisher's (white space, curly quotes, full-width ASCII, HTML entities) and cut at 512 tokens
patches+=(edge_drop_unused_vocab.patch)  # no built-in word lists for models the runner does not run: 21 MB of the library
if [[ $gpu == cuda && ${MM_EDGE_LTX_COMPACT:-0} != 1 ]]; then
    # Not with MM_EDGE_LTX_COMPACT=1: the LTX residency patches rewrite the same ggml_extend.hpp code.
    # Offloaded umT5 on CUDA (measured RTX 4090, Wan2.2 TI2V-5B BF16): ED_T5_HOST_EMBED=1 gathers the token-embedding rows on
    # the host (the 4,006 MiB F32 table no longer crosses PCIe per encode); ED_WAN_TE_PHASE_PIN=1 stages the remaining umT5
    # weights once for the prompt and the negative prompt. Both are off by default. Text conditioning 1.46 s -> 0.38 s per clip,
    # output bit-identical.
    patches+=(edge_wan_t5_phase_pin.patch)
fi
if [[ $gpu == cuda ]]; then
    patches+=(edge_wan_i2v_mask_blend.patch)
fi
ltx_compact_default=0
[[ $gpu == metal ]] && ltx_compact_default=1  # Metal: LTX compact + mapped route by default (see the Metal block below)
ltx_compact=${MM_EDGE_LTX_COMPACT:-$ltx_compact_default}
if [[ $ltx_compact == 1 ]]; then
    patches+=(edge_ltx_residency_sdk.patch)
    [[ $gpu != metal ]] && patches+=(edge_ltx_one_token_prompt.patch)  # not run on a Mac yet
    patches+=(edge_ltx_compact_sdk.patch)
fi
ggml_patches=()
if [[ $gpu == cpu || $gpu == android ]]; then
    patches+=(edge_wan_cpu_attention.patch edge_ltx_modulation_strides.patch edge_wan_context_cut.patch)
    ggml_patches=(edge_ltx_cpu_im2col.patch)
    if [[ $gpu == android ]]; then
        # ED_UMT5_SPARSE_EMBED=1: staged umT5 reads only the embedding rows a prompt uses
        # ED_T5_EMBEDDING_Q6_K=1 keeps the umT5 Q6_K token table as Q6_K (else it is widened to F32: 821 MiB -> 4,006 MiB)
        # ED_CPU_REPACK=1: Wan DiT Q4_K/Q5_K matmul weights in ggml's CPU_REPACK buffer (8-row interleaved GEMM kernels)
        # Android defaults: staging, compact umT5 table, F16 conv kernels and CPU_REPACK on (each env var still overrides)
        # (The sparse umT5 embedding is written against the ed-cli staging set, so the runner build leaves it out.)
        [[ ${MM_EDGE_ANDROID_SERVER:-0} == 1 ]] || patches+=(edge_wan_umt5_sparse_embed.patch)
        patches+=(edge_wan_q6k_embedding.patch edge_cpu_repack_weights.patch edge_wan_android_defaults.patch)
        # ggml drops llamafile on i8mm builds; keep it (F16 GEMMs only) and sum its F16 tiles in F32
        ggml_patches+=(edge_ggml_llamafile_i8mm.patch)
    elif [[ $(uname -s) == Darwin ]]; then
        # F32 conv kernels and large matmuls -> Accelerate SGEMM (AMX/SME)
        patches+=(edge_wan_apple_cpu_conv.patch)
        ggml_patches+=(edge_wan_apple_cpu_conv_ggml.patch edge_wan_apple_cpu_matmul_ggml.patch)
    else
        patches+=(edge_wan_cpu_conv_f32.patch)  # F32 conv kernels: F32 GEMM, no BF16 widening or im2col pack
        # edge_ltx_cpu_memory: LTX weights stay in a read-only file mapping released per phase; Gemma pads prompts to a multiple of 64 tokens, not 1024; negative prompt reused.
        patches+=(edge_ltx_cpu_memory.patch)
        # A short Wan clip whose frame fits one tile_size_x x tile_size_y tile is decoded whole (the server sets it for large DiTs).
        patches+=(edge_wan_cpu_whole_frames.patch)
        # tinyBLAS F16 weights x F32 activations (AVX2): smaller matmuls the SGEMM route leaves to ggml.
        # Q8_0/BF16/F16 x F32 matmuls with N >= 64: per-thread dequantised weight slab + single-thread OpenBLAS SGEMM;
        # attention with >= 16 queries: per-head OpenBLAS SGEMMs (QK^T, softmax, PV) in F32.
        ggml_patches+=(edge_wan_cpu_f16f32_gemm.patch edge_ltx_cpu_sgemm.patch)
    fi
elif [[ $gpu == metal || $gpu == ios ]]; then
    patches+=(edge_wan_q6k_embedding.patch)
    # ggml_metal_on_demand_single: compile the Metal kernels a graph uses, not all of them at a first start.
    ggml_patches=(edge_wan_metal_ggml_graph_ops.patch ggml_metal_on_demand_single.patch)
    if [[ $gpu == ios && ${MM_EDGE_WAN_IOS_ACCELERATE_CPU:-0} == 1 ]]; then
        # The single-request iPhone sample can use Accelerate for its CPU phases.
        patches+=(edge_wan_apple_cpu_conv.patch)
        ggml_patches+=(edge_wan_apple_cpu_conv_ggml.patch edge_wan_apple_cpu_matmul_ggml.patch)
    fi
elif [[ $gpu == rocm ]]; then
    # ROCm (RX 7900 XTX): unpadded flash attention on head-permuted views (ED_FA_KV_PAD=1 / ED_ROCM_FA_CONT=1 restore),
    # WMMA flash attention for unmasked non-GQA attention (ED_HIP_FA_MMA=1), im2col_3d with 16 output columns per thread,
    # the channel RMS norm kernel built for ggml-hip (Wan VAE) and 32-bit index math in the generic copy kernel.
    # Wan turns on ED_HIP_FA_MMA and hipBLASLt (ROCBLAS_USE_HIPBLASLT) by default (edge_wan_rocm_defaults.patch; =0 opts out).
    # edge_ltx_hip_custom_ops: the LTX RoPE and attention-pack custom kernels built for ggml-hip.
    patches+=(edge_wan_hip_sdk.patch edge_ltx_modulation_strides.patch edge_ltx_hip_custom_ops.patch edge_ltx_rocm_fa_nopad.patch
        edge_ltx_rocm_fa_views.patch edge_wan_hip_norm.patch edge_wan_rocm_defaults.patch)
    # umT5's BF16 token table stays BF16 (ggml-hip get_rows reads BF16; the rows widen to F32 exactly) instead of being
    # widened to F32 at load: the offloaded table staged per request drops from 4,006 MiB to 2,003 MiB.
    patches+=(edge_umt5_bf16_embedding.patch)
    # conv_transpose_1d tap loop (upstream ggml kernel): LTX audio VAE decode 8.4 s -> 1.1 s on RX 7900 XTX.
    ggml_patches=(edge_wan_hip_ggml.patch edge_ggml_hip_fa_mma.patch edge_ggml_hip_im2col_3d.patch edge_ggml_hip_cpy_index32.patch
        edge_ggml_conv_transpose_1d_taps.patch)
elif [[ $gpu == cuda && $ltx_compact == 1 ]]; then
    # im2col_3d (video VAE) fills 16 neighbouring output columns per thread; same output bytes.
    ggml_patches=(edge_ltx_cuda_bounded_transpose.patch edge_ggml_cuda_im2col_3d.patch)
fi
# BF16 matmuls on 64-bit Arm CPUs (no effect on other CPUs).
[[ $gpu != cpu && $gpu != android && $gpu != metal && $gpu != ios ]] || ggml_patches+=(ggml_arm_bf16_runtime.patch)
# Softmax and group norm reduce twice through the same shared memory; without a barrier a slow warp reads the second
# reduction's value. As in ggml-org/llama.cpp#26385: when the ggml pin contains it, only group_norm_temporal_f32 still needs this.
[[ $gpu != cuda && $gpu != rocm ]] || ggml_patches+=(edge_ggml_cuda_reduce_race.patch)
# Flash attention adds V*softmax in FP16 on Turing and later: 13% off at 32k keys (long video) without this.
[[ $gpu != cuda ]] || ggml_patches+=(edge_ggml_cuda_flash_f32_sums.patch)
# LTX audio-to-video conditioning applies on top of every backend's patch set.
patches+=(edge_ltx_audio_conditioning.patch)
if [[ $gpu == metal ]]; then
    patches+=(edge_wan_apple_cpu_text.patch)
    if [[ $ltx_compact == 1 ]]; then
        # LTX on Apple unified memory (default; MM_EDGE_LTX_COMPACT=0 builds the previous Metal SDK). Without these the
        # Metal SDK has no mapped-weights or DiT-segment code, so a 16 GB Mac copies the Q4 DiT (14.6 GB) and Gemma into
        # anonymous memory at load. With the server options mapped_weights, dit_segment_mb and the *_offload options
        # (env ED_NO_UMA_SHORTCIRCUIT=1 ED_MAPPED_SCRATCH=0 ED_ASYNC_OFFLOAD=0) weights stay in read-only file mappings
        # and the DiT is staged per segment. Same patches as the CUDA compact route plus the split-RoPE backend gate
        # (generic RoPE where Metal rejects the fused node) and the modulation-stride fix.
        patches+=(edge_ltx_cuda_host_perf.patch edge_ltx_mapped_weights.patch edge_ltx_frame_timesteps.patch
                  edge_ltx_low_vram.patch edge_ltx_hidden_rope_backend_gate.patch edge_ltx_modulation_strides.patch)
        # Gemma's token table keeps its file type (Q4_K/BF16) in the GGUF mapping and the prompt's rows are widened to
        # F32 on the host, instead of a 3,840 MiB F32 copy of the table made at load and staged into a Metal buffer per
        # prompt (ED_LTX_GEMMA_HOST_EMBED=0 restores that path). Measured on a 16 GB M6 with the Q4 pack: footprint at
        # ready 8,144 -> 3,899 MiB, 128x128x9 peak 11,239 -> 7,639 MiB, output MP4 byte-identical.
        patches+=(edge_ltx_gemma_host_embed.patch)
    fi
fi
# LTX host-side speedups, measured on CUDA: step-graph reuse across denoising passes, prompt-conditioning
# cache, exact CPU post-processing (text hidden states, output frames). Output is bit-identical.
if [[ $gpu == cuda && $ltx_compact == 1 ]]; then
    patches+=(edge_ltx_cuda_host_perf.patch)
    # MM_EDGE_LTX_BF16_STREAM=1 builds the BF16-denoiser streaming route exactly as it was verified (on the step-graph
    # patch only); its patch does not stack with the Q8 page-cache, per-frame timestep and low-VRAM patches below.
    if [[ ${MM_EDGE_LTX_BF16_STREAM:-0} == 1 ]]; then
        # LTX DiT larger than the device (BF16 on 24 GB): pin part of the transformer for the sampling phase and stream
        # the rest through the async prefetch ring (ED_LTX_STREAM_RESIDENT=1 with ED_ASYNC_OFFLOAD=3). Graph inputs are
        # uploaded once per forward (RoPE tables once per request), and per-token (I2V) timestep MLPs run on the
        # distinct timesteps only.
        patches+=(edge_ltx_stream_resident.patch)
        # MM_EDGE_LTX_STREAM_MAPPED=1 (hosts with less than ~70 GiB of RAM): with the server option "mapped_weights",
        # offloaded weights stay in read-only GGUF mappings and the resident share is staged through the pinned
        # uploader ring, so host RSS stays near 6 GB instead of ~68 GB of host copies. Measured on an RTX 4090 with a
        # 42.5 GiB memory limit; without the variable this route keeps its pinned host copies.
        if [[ ${MM_EDGE_LTX_STREAM_MAPPED:-0} == 1 ]]; then
            # Share each streamed weight upload across the two guidance passes.
            patches+=(edge_ltx_stream_mapped.patch edge_ltx_stream_cfg_pair.patch)
            # Keep the padded Gemma forward pass and retain only real tokens in the saved hidden states.
            patches+=(edge_ltx_gemma_trim_hidden.patch edge_ltx_gemma_allocation_failure.patch)
        fi
    else
        # Optional low-memory weight streaming (ED_MAPPED_WEIGHTS=1, server option "mapped_weights"): offloaded
        # weights stay in the model files' page cache instead of pinned host copies. Off by default.
        patches+=(edge_ltx_mapped_weights.patch)
        # I2V: one timestep per latent frame instead of per token (skips per-token AdaLN work, ~5 s per clip).
        # ED_LTX_FRAME_TIMESTEPS=0 restores per-token timesteps.
        patches+=(edge_ltx_frame_timesteps.patch)
        # Optional low GPU memory (server option "dit_segment_mb"): DiT streamed in segments through a 3-slot
        # ring, cond and uncond in one pass, step-wide prelude outputs computed once per pass. Off by default.
        patches+=(edge_ltx_low_vram.patch)
        # The async segment ring swaps weights into their slot before execute_graph; re-derive the views built over
        # them there too, so no kernel reads a host or mapped-file address (illegal memory access with mapped weights).
        patches+=(edge_ltx_async_view_refresh.patch)
        # Read back only the prompt's real tokens from the text encoder, not its padding to 1,024: less host memory.
        patches+=(edge_ltx_gemma_trim_hidden.patch)
        # Decode the video in one piece instead of overlapping tiles when that fits in the memory that is free then.
        patches+=(edge_ltx_vae_one_piece.patch)
        # A text encoder that runs out of GPU memory fails its request, not the server.
        patches+=(edge_ltx_gemma_allocation_failure.patch)
        # Keep the DiT on the GPU between steps in more cases: size the I2V residency check from the per-frame graph that
        # runs and, when the weights still miss the budget, release what earlier clips left allocated.
        patches+=(edge_ltx_residency_fit.patch)
        # On a miss also release the text encoder's retained graph-cut chunks (16 GB cards, Q4_K).
        patches+=(edge_ltx_release_encoder_pool.patch)
        # Plan the DiT's streamed segments from the memory that is free now, not when the model was opened: memory that another
        # program took in between made every later streamed clip fail until a restart.
        patches+=(edge_ltx_replan_segments.patch)
        # A streamed clip uses 600 MB segments, the async ring and one compute buffer per pass (ED_GRAPH_CUT_KEEP_COMPUTE=0: one
        # per segment) unless dit_segment_mb or ED_ASYNC_OFFLOAD is set.
        patches+=(edge_ltx_graph_cut_keep_compute.patch edge_ltx_ring_when_streamed.patch)
        # On that route the weights outside the transformer blocks stay on the device for the whole clip (no compute runs before
        # the first segment to hide their upload), and every streamed clip first releases what earlier phases left there.
        patches+=(edge_ltx_ring_keep_outside_blocks.patch)
        # Under WSL2 and Windows another program can keep displacing the DiT from GPU memory. Time each pass in slices of four
        # blocks and stream the rest of the clip once the time lost exceeds what streaming costs.
        patches+=(edge_ltx_paging_check.patch)
        # Use the ring only when its weights and the compute buffer fit in the memory that is free at the start of the clip. On a
        # nearly full card plain streaming needs less memory and is faster than a ring whose buffers are refused.
        patches+=(edge_ltx_ring_if_it_fits.patch)
        # Use the ring with the server's "offload" option and after a refused upload of the whole DiT too, and free its buffers
        # when a pass fails.
        patches+=(edge_ltx_ring_failures.patch)
        # Keep Gemma's token table in its file type in host memory and send only the prompt's rows to the GPU, as Metal does
        # (3,840 MiB F32 for the Q4_K pack), and leave it out of the staged weights.
        patches+=(edge_ltx_gemma_host_embed_cuda.patch)
    fi
    # Prompt cache keyed per prompt: an unchanged negative prompt is not encoded again when the prompt changes.
    patches+=(edge_ltx_prompt_cache.patch)
    # ED_LTX_FUSED_DIT=1: run Q8_0, BF16 and Q4_K LTX-2.5 requests on our own denoiser (models/media/ltx25_cuda, copied in
    # below); auto (set by the catalog): the same (WSL2: see edge_ltx_fused_wsl). Off when unset. Requests it does not support, or that
    # do not fit in memory, stay on the route above. The patch does not apply on the route that streams BF16 weights.
    if [[ ${MM_EDGE_LTX_BF16_STREAM:-0} != 1 ]]; then
        patches+=(edge_ltx_fused_dit.patch)
        # The distilled LTX-2.5 model's recipe: 8 fixed ancestral steps, then 3 at full size after the x2 latent upscaler.
        patches+=(edge_ltx_distilled.patch edge_ltx_two_pass.patch)
        # Read the weights in 2 MB pieces with four threads (RTX 4090 on PCIe 3.0: 9.4 instead of 5.7 GB/s, same bytes).
        patches+=(edge_ltx_upload_pieces.patch)
        # Tell the caller when the frames are ready, so that it can encode them while the sound is decoded.
        patches+=(edge_ltx_frames_ready.patch)
        # The ring uploads the DiT once per step, not once per guidance pass, when the activations of both passes fit.
        patches+=(edge_ltx_ring_cfg_pair.patch)
    fi
fi
# CUDA Wan2.2 (measured on RTX 4090 and RTX 5090, 768x448x49, 20 steps, CFG). A layer or tensor type that a kernel below
# does not take keeps ggml's operators.
if [[ $gpu == cuda && $ltx_compact == 1 && ${MM_EDGE_LTX_BF16_STREAM:-0} != 1 ]]; then
    # VAE: each 3x3x3 causal convolution is one node (Winograd F(4x4,3x3) in W and H, cuBLAS batched GEMM, F32 sums) with
    # its padding, feature cache, nearest upscale and bias, in place of im2col_3d + mul_mat + copies. ED_CUDA_CONV3D=0
    # restores im2col_3d.
    patches+=(edge_wan_cuda_conv3d.patch)
    ggml_patches+=(edge_wan_cuda_conv3d_ggml.patch)
    # DiT: norm + modulation, Q/K norm + RoPE + head split, GELU and gated residual run as one kernel each and hand the
    # 16-bit matmuls their inputs directly. With the attention kernel below, sampling 16.2 -> 11.0 s on the 4090 and 13.3 ->
    # 9.8 s on the 5090. F16 and BF16 weights; ED_CUDA_WAN_FUSED=0 restores the ggml graph.
    patches+=(edge_wan_cuda_fused_block.patch)
    ggml_patches+=(edge_wan_cuda_fused_block_ggml.patch)
    # umT5: token rows are read on the host from the mapped model file, and an encoder that does not stay on the GPU is
    # uploaded once per request, in parts of at most 3 GiB, for both prompts. Its layers keep their copy in host memory: the
    # system's file cache drops pages, and then every request would read them from disk. Output byte-identical.
    patches+=(edge_wan_cuda_text_parts.patch)
    # VAE decode: feature caches are copied early and norm + SiLU + shortcut run inside the convolution, so whole frames
    # fit beside the DiT (5 GB at 768x448x49). Tiles, which overlap, are used only when whole frames do not fit. With the
    # convolution node, decode 6.4 -> 2.4 s on the 4090 and 4.6 -> 1.45 s on the 5090; PSNR against the publisher's FP32
    # decoder 37.5-58.8 -> 65.2-84.9 dB (no blended borders).
    patches+=(edge_wan_cuda_whole_frames.patch)
    # DiT attention: F16 products with F32 sums and an F32 online softmax for unmasked heads of width 128. One
    # self-attention 1.59 -> 1.18 ms on the 5090, 1.83 -> 1.75 ms on the 4090.
    patches+=(edge_wan_cuda_attention.patch)
    # Full card: the scratch memory of a graph's operators is reserved before the graph runs, so a request that does not fit
    # returns an error where ggml would end the process. An encoder part that does not fit is uploaded layer by layer.
    patches+=(edge_wan_cuda_full_card.patch)
    ggml_patches+=(edge_wan_cuda_full_card_ggml.patch)
    # LTX vocoders: upsampling, snake activation and downsampling of a residual block run as one F32 kernel, in place of
    # a chain of ggml nodes that rounds to F16.
    patches+=(edge_ltx_cuda_sound.patch)
    ggml_patches+=(edge_ltx_cuda_sound_ggml.patch)
    # LTX video decoder: its 3x3x3 convolutions use the node above. 121 frames at 768x448 then decode in one piece beside
    # the denoiser on an 80 GB card, so its weights stay loaded. ED_CUDA_CONV3D has no effect on it.
    patches+=(edge_ltx_cuda_vae_node.patch)
    # The same node also does the norm, SiLU and shortcut of a residual block, the repeated end frames and the depth-to-space
    # after an upsampling convolution, so their copies in memory go.
    patches+=(edge_ltx_cuda_vae_fused.patch)
    # The GPU turns the decoded pictures into RGB bytes, rounded as on the CPU: a quarter of the memory to copy, same bytes.
    patches+=(edge_ltx_cuda_rgb.patch)
    # The convolution's working buffer in ggml's pool (0.9 GB at 768x448) counts when the decoder chooses between one piece and
    # tiles, is reserved before the graph runs, so that a full card gets tiles and not the end of the process, and goes back
    # after the clip, because the next one needs the memory on a 24 GB card.
    patches+=(edge_ltx_cuda_release_scratch.patch)
    ggml_patches+=(edge_ltx_cuda_release_scratch_ggml.patch)
    # Wan's tiles look at the free memory too: first the denoiser's working memory goes back to the card, and when the usual
    # tiles still do not fit, the largest that do are used (edge_wan_tiles.hpp). Memory that the driver hands out and then
    # cannot give (Windows, full card) fails the request, not the process.
    cp "$tools/edge_wan_tiles.hpp" "$source_dir/src/dit_models/components/autoencoders/wan_tiles.hpp"
    patches+=(edge_wan_cuda_tile_fit.patch)
    ggml_patches+=(edge_wan_cuda_tile_fit_ggml.patch)
    # Less host work per clip: noise without an allocation per number, the plan of the last clip size, threads for the frames.
    patches+=(edge_ltx_host_work.patch)
    # When every part fits, the text encoder and the VAEs come from the mapped files with the first clip, through the
    # threaded uploader, and stay. Start to first clip 18.1 -> 15.3 s on an H100, and no second copy in host memory.
    patches+=(edge_ltx_staged_start.patch)
    # The catalog's memory limit for q8_0 (23.3 GiB) is meant for 24 GB cards. With ED_LTX_KEEP_LOADED=1 it no longer holds on
    # a card that can hold every part, 0 never keeps every part loaded.
    patches+=(edge_ltx_large_card.patch)
    # WSL2: a step of our denoiser can get stuck beside another program that uses the card. `multimodal serve` and `run`
    # repeat the clip then (ED_LTX_STUCK_EXIT, ED_LTX_FUSED_DIT=next), so auto turns it on there for Q8_0.
    patches+=(edge_ltx_fused_wsl.patch)
fi
# ROCm LTX (measured on RX 7900 XTX, 768x448x49, 20 steps): the same host-side speedups; one timestep per latent frame;
# unpadded flash attention (no K/V padding to 256 keys and -inf mask) on head-permuted views (no F32 copies of Q/K/V);
# fused modulate / gated residual HIP kernels; audio VAE compute buffer released after decode; async weight upload stream
# built for HIP (mapped-weights pinned-ring uploader); im2col_3d with 16 output columns per thread (video VAE); bias ADD folded
# into the MMQ write-back (ED_MMQ_BIAS_FUSION=0 keeps it separate); video VAE PixelNorm on tiled transposes
# (ED_LTX_PIXELNORM_PERMUTE=1 restores the 4-D permutes).
# Opt-in: ED_MAPPED_WEIGHTS=1 (page-cache weights, low host RSS), ED_LTX_GEMMA_VALID_ONLY=1 (Gemma on real tokens only),
# ED_HIP_FA_MMA=1 (WMMA flash attention for unmasked non-GQA attention, see ggml patch). Low GPU memory (max_vram_gb 8 +
# ED_LTX_DIT_SEGMENT_MB=1200 ED_ASYNC_OFFLOAD=3 ED_ASYNC_OFFLOAD_SLOTS=3 ED_LTX_CFG_PAIR=1 ED_GRAPH_CUT_KEEP_COMPUTE=1):
# the DiT streams through a prefetch ring; segmented runs cut contiguous block outputs (a cut on the per-frame I2V view
# recomputed every earlier block) and keep one compute buffer per pass.
if [[ $gpu == rocm && $ltx_compact == 1 ]]; then
    patches+=(edge_ltx_cuda_host_perf.patch edge_ltx_mapped_weights.patch edge_ltx_frame_timesteps.patch
              edge_ltx_low_vram.patch edge_ltx_rocm_phase_memory.patch edge_ltx_gemma_valid_tokens.patch
              edge_ltx_hip_fused_modulation.patch
              edge_ltx_hip_async_offload.patch edge_ltx_vae_pixelnorm_transpose.patch
              edge_ltx_low_vram_view_cuts.patch)
    # dit_segment_mb and streamed budgets turn the async ring on: a slot that cannot be allocated must not count as uploaded.
    patches+=(edge_ltx_hip_ring_slot_failure.patch edge_ltx_graph_cut_keep_compute.patch)
    # Under WSL a slot of several GB hangs the driver: keep each segment within the block size limit set below.
    patches+=(edge_ltx_ring_block_size.patch)
    # The runner also serves Wan: keep its output, the fused modulation kernels are for LTX only on HIP.
    patches+=(edge_ltx_hip_wan_modulation.patch)
    # A text encoder that runs out of GPU memory fails its request, not the server.
    patches+=(edge_ltx_rocm_gemma_allocation_failure.patch)
    ggml_patches+=(edge_ggml_hip_mmq_bias.patch)  # FA MMA and im2col_3d are in the ROCm base list
    # The compact route keeps 13 GB and more on the card. Under WSL, load the weights in blocks of 512 MiB at most: on one of
    # five RX 9070 XT PCs the driver hung on larger ones. Native Linux keeps one block per buffer.
    ggml_patches+=(edge_ggml_hip_wsl_block_size.patch)
fi
# CPU: run the prompt connectors once per request (residency patch route, on by default on CPU) and build only
# the AdaLN coefficients each call uses, without repeat copies (I2V per-token timesteps).
# The compact patch rewrites the same modulation code, so MM_EDGE_LTX_COMPACT=1 keeps its own version.
if [[ $gpu == cpu && $(uname -s) != Darwin && $ltx_compact != 1 ]]; then
    patches+=(edge_ltx_residency_sdk.patch edge_ltx_one_token_prompt.patch edge_ltx_cpu_dit.patch)
fi
if [[ $gpu == rocm ]]; then
    # Opt-in precision and GEMM switches for the BF16 Wan/LTX DiTs (all off unless set; measured on MI350X and RX 7900 XTX):
    #   ED_BF16_ACT_ROUND=1     round BF16-Linear outputs, Q/K after their RMSNorm and the residual stream to BF16, as PyTorch
    #                           stores them (the precision-matched benchmark arm; costs speed: extra cast passes).
    #   ED_BF16_GEMM_F32_OUT=1  BF16 GEMMs write F32 straight from the FP32 accumulator instead of a BF16 result that a
    #                           second kernel widens (one fewer pass over every Linear output, one fewer rounding).
    #   ED_HIP_BLASLT=1         with ED_BF16_GEMM_F32_OUT=1: call hipBLASLt directly with a 64 MiB workspace (rocBLAS's
    #                           hipBLASLt route allows none, so stream-K GEMMs cannot split K across the CUs). Built only
    #                           when CMake finds hipBLASLt; otherwise ignored.
    #   F32_OUT and HIP_BLASLT are faster on MI350X (gfx950) but BF16-in/F32-out GEMMs are ~2.5x slower on RX 7900 XTX
    #   (gfx1100), so both stay off by default. edge_ggml_bf16_round_fusion (always on, bit-identical; opt out with
    #   ED_DISABLE_BF16_ROUND_FUSION=1) runs each F32->BF16->F32 cast pair as one rounding kernel.
    #   edge_ggml_hip_bf16_vec (always on, bit-identical) gives HIP the four-wide F32->BF16 conversion of GEMM inputs that
    #   CUDA already had (ED_DISABLE_CUDA_BF16_VEC_CONVERT=1 turns it off) and a four-wide rounding kernel.
    #   edge_ggml_hip_bf16_batched_cvt (always on, bit-identical): batched BF16 GEMMs on HIP convert a contiguous F32
    #   input with that four-wide kernel instead of the generic strided one (the attention probabilities below).
    #   edge_ggml_hip_blaslt_bias_fusion: with ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1, a BF16 Linear and its bias add run as
    #   one hipBLASLt call with the bias in the FP32 epilogue (bit-identical, one fewer pass over the output). ggml's F32
    #   bias kernels are built for HIP too, so a GEMM that hipBLASLt does not take falls back instead of aborting.
    #   With either switch off (the default, and the documented setting on Radeon RX 7000), nothing fuses and the patch
    #   changes nothing. The fused route and its fallback are verified on MI350X (gfx950) only; not run on gfx1100.
    #   ED_ATTN_BF16_GEMM=1     attention as two BF16 GEMMs with F32 accumulation (BF16 Q/K/V/P, F32 scores and softmax),
    #                           the arithmetic of a BF16 PyTorch attention kernel, instead of the F16 flash kernel. Slower
    #                           than flash attention (MI350X, LTX-2.5: 16.6 s vs 13.5 s per clip). Grouped-query K/V heads
    #                           are expanded so both GEMMs stay on the strided-batched BLAS route.
    if [[ $ltx_compact == 1 ]]; then
        patches+=(edge_bf16_act_round_ltx.patch)
        # Keep Gemma's token table in its file type in host memory and send only the prompt's rows to the GPU, as Metal does
        # (3,840 MiB F32 for the Q4_K pack); the second patch leaves the table out of the staged weights.
        patches+=(edge_ltx_gemma_host_embed.patch edge_ltx_gemma_host_embed_stage.patch)
        # Size the I2V residency check from the per-frame graph that runs, so the DiT stays on the GPU on 16 GB cards.
        patches+=(edge_ltx_residency_fit.patch)
    else
        patches+=(edge_bf16_act_round.patch)
    fi
    patches+=(edge_attn_bf16_gemm.patch)
    # The fused denoiser (above) for the Q8_0 and Q4_K files, on the matrix units of Radeon RX 7000 and 9000.
    [[ $ltx_compact == 1 ]] && patches+=(edge_ltx_fused_dit.patch)
    ggml_patches+=(edge_ggml_bf16_gemm_f32_out.patch edge_ggml_hip_bf16_blaslt.patch edge_ggml_bf16_round_fusion.patch
                   edge_ggml_hip_bf16_vec.patch edge_ggml_hip_bf16_batched_cvt.patch
                   edge_ggml_hip_blaslt_bias_fusion.patch)
    # Wan on Radeon RX 7000 (cooperative matrices), used when the GPU supports the nodes; other GPUs keep the portable graph.
    # VAE: a 3D convolution kernel without an im2col buffer that also reads the feature cache, upsamples and adds the
    # shortcut. The whole clip is decoded at once when that fits in memory, else in tiles.
    patches+=(edge_wan_hip_vae_fused.patch)
    ggml_patches+=(edge_ggml_hip_conv3d_wmma.patch)
    # Transformer: linear layers that also apply GELU or the gate and shortcut, layer norm, rotary embedding with key/value
    # packing, and attention, with activations kept in the 16-bit type of the weights. Padding rows of the text count once.
    patches+=(edge_wan_hip_dit_fused.patch)
    ggml_patches+=(edge_ggml_hip_wan_dit_wmma.patch)
    # Full card: a text encoder that does not fit gives an error instead of ending the process, and a failed run frees its
    # memory for the next request.
    patches+=(edge_wan_hip_full_card.patch)
fi
patches+=(edge_ltx_tokenizer_thread.patch)  # LTX's text tokenizer is built on its own thread while the weights load
if [[ ($gpu == cuda || $gpu == rocm) && $ltx_compact == 1 ]]; then
    cp -R "$tools/../models/media/ltx25_cuda" "$source_dir/src/dit_models/"
fi
# Wan runs the publisher's solver, UniPC (Euler stays a choice): tools/edge_wan_unipc.hpp, wired in by the patch.
cp "$tools/edge_wan_unipc.hpp" "$source_dir/src/dit_models/components/scheduler/wan_unipc.hpp"
cp "$tools/edge_wan_prompt_clean.hpp" "$source_dir/src/dit_models/components/text_encoders/wan_prompt_clean.hpp"  # for its patch
patches+=(edge_wan_unipc.patch)
patches+=(edge_wan_preview.patch)
# A transformer that fits the card only while nothing else is on it (Wan2.2 TI2V-5B on 12 GB) is uploaded once for the
# sampling passes, not streamed in segments on every pass. ED_WAN_KEEP_DIT=0 streams it. Linux only: not built or measured on Windows.
[[ $gpu != cuda || $windows == 1 ]] || patches+=(edge_wan_sampling_resident.patch)
if [[ $windows == 1 ]]; then  # file mappings, reads and setenv: src/utils/windows_files.h
    patches+=(edge_windows.patch "edge_windows_$gpu.patch")
    [[ $gpu != cpu ]] || ggml_patches+=(edge_windows_cpu_ggml.patch ggml_windows_stack_align.patch)
fi
# LTX end images with two passes, and keyframes on the fused denoiser on CUDA. Written against the rest.
patches+=(edge_ltx_keyframe_two_pass.patch)
[[ $gpu == cuda && " ${patches[*]} " == *" edge_ltx_fused_dit.patch "* ]] && patches+=(edge_ltx_fused_keyframes.patch)
# Retake is written against the keyframe and distilled-audio patches; apply it after both below.
# A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
[[ $gpu != cuda && $gpu != rocm ]] || ggml_patches+=(ggml_cuda_report_failure.patch)
# Batched matmuls without hipBLAS's pointer-array GEMM, which allocates host memory on every call. This ggml's
# version of the shared ggml's ggml_hip_broadcast_mul_mat.patch.
[[ $gpu != rocm ]] || ggml_patches+=(edge_ggml_hip_broadcast_mul_mat.patch)
for patch in "${patches[@]}"; do
    git -C "$source_dir" apply --check "$tools/$patch"
    git -C "$source_dir" apply "$tools/$patch"
done
for patch in ${ggml_patches[@]+"${ggml_patches[@]}"}; do
    git -C "$source_dir/third_party/ggml" apply --check "$tools/$patch"
    git -C "$source_dir/third_party/ggml" apply "$tools/$patch"
done
# The distilled LTX-2.5 recipe (8 ancestral steps, then 3 at full size). The CUDA build applies it above, on top of its own
# patches; here the same patch applies with less context. CUDA's two-pass patch is left out, so the fused denoiser refuses
# these requests on ROCm and edge-dit.cpp's runs them.
if [[ $gpu == cpu || $gpu == rocm ]]; then
    git -C "$source_dir" apply -C1 "$tools/edge_ltx_distilled.patch"
fi
if [[ $gpu == metal || $gpu == ios ]]; then
    # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
    git -C "$source_dir/third_party/ggml" apply -C2 "$tools/ggml_metal_report_failure.patch"
fi

git -C "$source_dir" apply "$tools/edge_ltx_preview.patch"

# LTX audio input with the distilled recipe, in the builds that have that recipe.
if grep -q ED_SAMPLER_EULER_A "$source_dir/src/dit_models/pipelines/ltx2_pipeline.cpp"; then
    git -C "$source_dir" apply -C1 "$tools/edge_ltx_audio_two_pass.patch"
    git -C "$source_dir" apply "$tools/edge_ltx_distilled_preview.patch"
fi

# Retake: one-pass source video editing, Linux compact CUDA only (the existing fused WSL gate).
if [[ $windows != 1 && " ${patches[*]} " == *" edge_ltx_fused_wsl.patch "* ]]; then
    git -C "$source_dir" apply --check "$tools/edge_ltx_retake.patch"
    git -C "$source_dir" apply "$tools/edge_ltx_retake.patch"
fi

# Tells reading the prompt from the first step.
git -C "$source_dir" apply "$tools/edge_first_step.patch"

# A cancelled video ends inside a step where the backend can stop (CPU), else before the next graph or weight load.
git -C "$source_dir" apply "$tools/edge_cancel.patch"
# Its prompt is then not read to the end. The Linux and Windows CUDA and the ROCm patches above expect that already. The LTX line's
# neighbours differ from build to build.
if grep -q 'GGML_ASSERT(!hidden.empty())' "$source_dir/src/dit_models/components/text_encoders/conditioner.hpp"; then
    git -C "$source_dir" apply --unidiff-zero "$tools/edge_cancel_text.patch"
fi

build="$source_dir/build"
if [[ $gpu == ios ]]; then
    cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release "${gpu_flags[@]}" \
      -DED_BUILD_SHARED_LIBS=OFF -DBUILD_SHARED_LIBS=OFF -DED_BUILD_EXAMPLES=OFF
    cmake --build "$build" --target edgedit --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    mkdir -p "$prefix/include" "$prefix/lib" "$prefix/share/licenses/edge-dit" "$prefix/share/licenses/ggml"
    install -m 0644 "$source_dir/include/edge-dit.h" "$prefix/include/edge-dit.h"
    find "$build" -name '*.a' -exec install -m 0644 {} "$prefix/lib/" \;
    install -m 0644 "$source_dir/LICENSE" "$source_dir/THIRD_PARTY_NOTICES.md" "$prefix/share/licenses/edge-dit/"
    install -m 0644 "$source_dir/third_party/ggml/LICENSE" "$prefix/share/licenses/ggml/LICENSE"
    printf 'edge_dit %s\nggml %s\n' "$edge_revision" "$ggml_revision" >"$prefix/share/licenses/edge-dit/revisions.txt"
    exit 0
fi
if [[ $windows == 1 ]]; then
    if [[ $gpu == cpu ]]; then
        openblas=0.3.34
        curl -fsSL --retry 3 -o "$source_dir/openblas.zip" \
          "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$openblas/OpenBLAS-$openblas-x64.zip"
        sha256sum -c - <<<"e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b *$source_dir/openblas.zip"
        mkdir "$source_dir/openblas"
        (cd "$source_dir/openblas" && cmake -E tar xf ../openblas.zip)
        llvm=$(cygpath -m "$(dirname "$(command -v clang)")/..")
        # Name LLVM's libomp: CMake finds Visual Studio's first, whose DLL is only on build machines.
        generator=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DOpenMP_libomp_LIBRARY=$llvm/lib/libomp.lib"
            "-DBLAS_LIBRARIES=$source_dir/openblas/lib/libopenblas.lib" "-DGGML_CPU_CBLAS_INCLUDE=$source_dir/openblas/include")
    else
        generator=(-G "Visual Studio 17 2022" -A x64)
    fi
    cmake -S "$source_dir" -B "$build" "${generator[@]}" "${gpu_flags[@]}" -DED_BUILD_SHARED_LIBS=ON -DBUILD_SHARED_LIBS=OFF \
      -DED_BUILD_EXAMPLES=OFF "${cudnn_flags[@]}" ${MM_EDGE_EXTRA_CMAKE:-}
    cmake --build "$build" --config Release --target edgedit --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    mkdir -p "$prefix/include" "$prefix/lib" "$prefix/bin" "$prefix/share/licenses/edge-dit" "$prefix/share/licenses/ggml"
    cp "$source_dir/include/edge-dit.h" "$prefix/include/"
    find "$build/bin" -name edgedit.dll -exec cp {} "$prefix/bin/" \;
    find "$build/lib" -name edgedit.lib -exec cp {} "$prefix/lib/" \;
    test -f "$prefix/bin/edgedit.dll" -a -f "$prefix/lib/edgedit.lib"
    cp "$source_dir/LICENSE" "$source_dir/NOTICE" "$source_dir/THIRD_PARTY_NOTICES.md" "$prefix/share/licenses/edge-dit/"
    cp "$source_dir/third_party/ggml/LICENSE" "$prefix/share/licenses/ggml/LICENSE"
    if [[ $gpu == cpu ]]; then
        # Exact audited OpenBLAS build; the helper participates in the existing SDK fingerprint.
        python "$tools/build_openblas_tailtrim.py" "$source_dir/openblas/bin/libopenblas.dll" "$prefix/bin/libopenblas.dll"
        cp "$llvm/bin/libomp.dll" "$prefix/bin/"
        grep -q 'libomp\.dll' "$prefix/bin/edgedit.dll"
        # libopenblas.dll holds LAPACK, GCC 9.3's Fortran runtime with libquadmath, and mingw-w64's runtime.
        notice() {  # notice COMPONENT/FILE REPOSITORY/TAG/PATH
            curl -fsSL --retry 3 --create-dirs -o "$prefix/share/licenses/$1" "https://raw.githubusercontent.com/$2"
        }
        notice openblas/LICENSE "OpenMathLib/OpenBLAS/v$openblas/LICENSE"
        notice openblas/LICENSE-LAPACK "OpenMathLib/OpenBLAS/v$openblas/lapack-netlib/LICENSE"
        notice openblas/COPYING3-GCC gcc-mirror/gcc/releases/gcc-9.3.0/COPYING3
        notice openblas/COPYING.RUNTIME-GCC gcc-mirror/gcc/releases/gcc-9.3.0/COPYING.RUNTIME
        notice openblas/COPYING.LIB-libquadmath gcc-mirror/gcc/releases/gcc-9.3.0/libquadmath/COPYING.LIB
        notice openblas/COPYING-mingw-w64 mingw-w64/mingw-w64/v8.0.0/COPYING.MinGW-w64-runtime/COPYING.MinGW-w64-runtime.txt
        notice openblas/COPYING-winpthreads mingw-w64/mingw-w64/v8.0.0/mingw-w64-libraries/winpthreads/COPYING
        printf '%s\n' "https://github.com/OpenMathLib/OpenBLAS/tree/v$openblas" \
          https://github.com/gcc-mirror/gcc/tree/releases/gcc-9.3.0 https://github.com/mingw-w64/mingw-w64/tree/v8.0.0 \
          >"$prefix/share/licenses/openblas/source.txt"
        notice llvm-openmp/LICENSE "llvm/llvm-project/llvmorg-$(clang -dumpversion)/openmp/LICENSE.TXT"
    fi
    printf 'edge_dit %s\nggml %s\n' "$edge_revision" "$ggml_revision" >"$prefix/share/licenses/edge-dit/revisions.txt"
    exit 0
fi
case "$(uname -s)" in
    Darwin)
        dependency_tool=(otool -L)
        sdk="$build/bin/libedgedit.dylib"
        linker_flags=("-DCMAKE_BUILD_RPATH=@loader_path/../lib")
        ;;
    *)
        dependency_tool=(readelf -d)
        sdk="$build/bin/libedgedit.so"
        linker_flags=(-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--exclude-libs,ALL '-DCMAKE_BUILD_RPATH=$ORIGIN/../lib')
        ;;
esac
# MM_EDGE_EXTRA_CMAKE: extra cmake flags, e.g. -DGGML_NATIVE=OFF for an SDK built on one host and run on others.
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "${gpu_flags[@]}" -DED_BUILD_SHARED_LIBS=ON \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  ${linker_flags[@]+"${linker_flags[@]}"} \
  -DED_BUILD_EXAMPLES=ON "${cudnn_flags[@]}" ${MM_EDGE_EXTRA_CMAKE:-}
# ed-convert turns the publisher safetensors into the GGUF pack (tools/get_model.py wan); ed-cli runs devices without the server.
cmake --build "$build" --target edgedit ed-convert ed-cli --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

mkdir -p "$prefix/include" "$prefix/share/licenses/edge-dit" "$prefix/share/licenses/ggml" "$prefix/lib" "$prefix/bin"
install -m 0644 "$source_dir/include/edge-dit.h" "$prefix/include/edge-dit.h"
install -m 0644 "$source_dir/LICENSE" "$source_dir/THIRD_PARTY_NOTICES.md" "$prefix/share/licenses/edge-dit/"
if [[ -f "$source_dir/NOTICE" ]]; then
  install -m644 "$source_dir/NOTICE" "$prefix/share/licenses/edge-dit/NOTICE"
fi
install -m 0644 "$source_dir/third_party/ggml/LICENSE" "$prefix/share/licenses/ggml/LICENSE"
if "${dependency_tool[@]}" "$sdk" | grep -E 'libggml[^[:space:]]*\.(so|dylib)' >"$build/ggml-dependencies.txt"; then
  cat "$build/ggml-dependencies.txt" >&2
  exit 1
fi
cp -a "$sdk" "$prefix/lib/"
install -m 0755 "$build/bin/ed-convert" "$build/bin/ed-cli" "$prefix/bin/"
printf 'edge_dit %s\nggml %s\n' "$edge_revision" "$ggml_revision" >"$prefix/share/licenses/edge-dit/revisions.txt"
if [[ $ltx_compact == 1 ]]; then
    printf 'ltx_connector_residency enabled\nltx_compact_modulation enabled\n' >>"$prefix/share/licenses/edge-dit/revisions.txt"
fi
if [[ $gpu == rocm && $ltx_compact == 1 ]]; then
    printf 'ltx_rocm_perf enabled\n' >>"$prefix/share/licenses/edge-dit/revisions.txt"
fi
if [[ $gpu == cpu && $(uname -s) != Darwin ]]; then
    printf 'ltx_cpu_sgemm enabled\nltx_cpu_blas_attention enabled\n' >>"$prefix/share/licenses/edge-dit/revisions.txt"
    [[ $ltx_compact == 1 ]] || printf 'ltx_cpu_prepared_context enabled\nltx_cpu_modulation enabled\n' >>"$prefix/share/licenses/edge-dit/revisions.txt"
fi
for patch in ${ggml_patches[@]+"${ggml_patches[@]}"}; do
    case $patch in
        edge_ltx_cuda_bounded_transpose.patch) printf 'ltx_bounded_cuda_transpose enabled\n' ;;
        edge_ggml_conv_transpose_1d_taps.patch) printf 'ggml_conv_transpose_1d_taps enabled\n' ;;
        edge_ggml_hip_fa_mma.patch) printf 'hip_fa_mma available (ED_HIP_FA_MMA=1)\n' ;;
        edge_ggml_hip_im2col_3d.patch) printf 'hip_im2col_3d_columns enabled\n' ;;
        edge_ggml_cuda_im2col_3d.patch) printf 'cuda_im2col_3d_columns enabled\n' ;;
        edge_ggml_hip_mmq_bias.patch) printf 'hip_mmq_bias_fusion enabled\n' ;;
        edge_ggml_hip_cpy_index32.patch) printf 'hip_cpy_index32 enabled\n' ;;
        edge_ggml_hip_conv3d_wmma.patch) printf 'hip_conv3d_wmma enabled\n' ;;
        edge_ggml_hip_wan_dit_wmma.patch) printf 'hip_wan_dit_wmma enabled\n' ;;
        *) continue ;;
    esac >>"$prefix/share/licenses/edge-dit/revisions.txt"
done
