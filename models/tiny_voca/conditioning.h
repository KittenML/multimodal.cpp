#pragma once

struct ggml_context;
struct ggml_tensor;

namespace mm_tiny_voca {

class Pack;

// Tokens and stress are I32 vectors with the same length. Voice is one I32
// index. Optional keep is [1, tokens] with one F32 value per token.
ggml_tensor* build_text_conditioning(ggml_context* graph, const Pack& pack,
                                      ggml_tensor* tokens, ggml_tensor* stress,
                                      ggml_tensor* voice, ggml_tensor* keep = nullptr);

struct WaveformHeads {
  ggml_tensor* harmonic;
  ggml_tensor* noise;
};

// The input is [192, acoustic frames]. Returned F32 head rows are in the
// source-filter layout and can be read directly after graph execution.
WaveformHeads build_waveform_heads(ggml_context* graph, const Pack& pack, ggml_tensor* acoustic);

}  // namespace mm_tiny_voca
