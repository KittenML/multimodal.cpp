// C interface of the LTX-2.5 CUDA and HIP denoiser. Not thread-safe; one request at a time.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ltx25_dit ltx25_dit;
typedef struct {
    int width, height, frames;  // video latent size; tokens = width * height * frames
    int audio_length;           // audio latent frames
    int context_tokens;         // tokens of cond and uncond: [tokens][4096 video + 2048 audio], connector output
    int steps;
    float fps;
    const float* sigmas;         // [steps]
    const float *cond, *uncond;  // uncond null: no guidance, one pass per step instead of two
    const float* token_scale;    // [tokens] timestep factor of each video token (image conditioning), or null for 1
    int whole;                   // 1: return 2 if not every block fits, instead of reading some again in every step
    size_t other_phase;          // bytes that the clip has on the card in another phase anyway: BF16 blocks that do not
                                 // all fit may use as much
    const float* positions;      // [tokens][time, height, width][start, end] in seconds and pixels, for a clip with
                                 // appended keyframe latents; null for the plain grid
    const float* audio_scale;    // [audio_length] timestep factor of each audio latent (retake), or null for 1
    int video_kept, audio_kept;  // 1: that part is clean conditioning (all its factors 0): the other part and its own
                                 // text see sigma 0 for it
} ltx25_request;
// All return 0 on success, 1 on error (see ltx25_dit_message), 2 when this request is not supported or does not fit:
// use another engine. 3 is like 2, WSL2 only: a program that computes holds the memory, so do not load all weights.
// WSL2: while another program keeps the card busy and its memory is full, a step can stop making progress for as long as
// that program goes on. If the environment variable ED_LTX_STUCK_EXIT is set, the process then ends with that exit code.
// memory_limit: most device memory the weights and buffers may use, 0 for no limit.
ltx25_dit* ltx25_dit_open(const char* gguf, int device, size_t memory_limit, char* error, size_t error_size);
// CUDA without WSL2: when all blocks fit, begin only reserves their memory, and the first ltx25_dit_velocity reads them
// from the file. That call returns 1 if the file cannot be read.
int ltx25_dit_begin(ltx25_dit*, const ltx25_request*);
int ltx25_dit_for_small_cards(const ltx25_dit*);  // 1: it can leave part of the weights in host memory
int ltx25_dit_weights(const ltx25_dit*);  // ggml_type of the blocks' matrices
// x and velocity: [128][tokens] video, then [8][audio_length][16] audio, as F32. velocity = uncond + guidance * (cond -
// uncond), or cond without uncond.
int ltx25_dit_velocity(ltx25_dit*, int step, const float* x, float guidance, float* velocity);
// Call one of these after the last step. Both free the clip's device memory. make_room keeps the weights for the next
// ltx25_dit_begin if `others` more bytes fit beside them, in free memory and under memory_limit; release always frees
// them.
void ltx25_dit_make_room(ltx25_dit*, size_t others);
void ltx25_dit_release(ltx25_dit*);
const char* ltx25_dit_message(const ltx25_dit*);  // why the last call failed, or what begin loaded or reserved
void ltx25_dit_close(ltx25_dit*);
#ifdef __cplusplus
}
#endif
