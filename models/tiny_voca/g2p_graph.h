#pragma once

#include <cstdint>
#include <span>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace mm_tiny_voca {

class Pack;

// Dizione letter embedding and residual convolution stack. Letter IDs are I32
// [letters], indexed from 1 according to the publisher inventory. The output
// is F32 [channels, letters * slots] in letter-major, then slot-major order.
// conv_layers comes from the pinned g2p.json; slot count comes from the pack.
ggml_tensor* build_g2p_features(ggml_context* graph, const Pack& pack,
                                ggml_tensor* letter_ids, int conv_layers);

// F32 [channels, steps] features to raw F32 [labels, steps]. A caller should
// size its ggml context and graph for the unrolled recurrent steps.
ggml_tensor* build_g2p_logits(ggml_context* graph, const Pack& pack,
                              ggml_tensor* features, int recurrent_layers);

// Greedy CTC labels, with blank 0 removed. The publisher's symbol table is
// indexed by label - 1. Ties use the first output class, as in NumPy argmax.
std::vector<int32_t> collapse_g2p_ctc(std::span<const float> logits, int64_t labels);

}  // namespace mm_tiny_voca
