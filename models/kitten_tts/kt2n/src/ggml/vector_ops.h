// Activations of the decoder that ggml's CPU backend runs with scalar maths, two of them on one thread: here vectorised and
// spread over all threads. Other devices use the equivalent ggml operations.
#pragma once

#include <ggml.h>

namespace kt2n::gg {

ggml_tensor* mish(ggml_context* c, ggml_tensor* x, bool cpu);                      // x * tanh(softplus(x))
ggml_tensor* gelu(ggml_context* c, ggml_tensor* x, bool cpu);                      // x * (1 + erf(x / sqrt(2))) / 2
ggml_tensor* snake(ggml_context* c, ggml_tensor* x, ggml_tensor* alpha, bool cpu);  // x + sin(alpha x)^2 / alpha

}  // namespace kt2n::gg
