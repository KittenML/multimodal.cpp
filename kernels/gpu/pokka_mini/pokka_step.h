#pragma once

#include <cstddef>
#include <span>
#include <vector>

// The decode frame and the Vocos of Pokka Mini as its own GPU kernels: CUDA (pokka_step.cu) and Metal
// (pokka_step.mm). Weight pointers are the model's ggml tensor data.
namespace mm_pokka::gpu {

enum WeightType : int { kF32, kF16, kQ8 };

struct Matrix {
  const char* data = nullptr;
  std::size_t stride = 0;  // bytes from one row to the next
  int in = 0;
  int out = 0;             // for the swiglu projection, half the rows
  int type = kF32;
};

struct Linear {
  Matrix w;
  const float* bias = nullptr;
};

// A ggml buffer the pointers below point into (Metal binds buffers, not pointers).
struct Region {
  const void* data = nullptr;
  std::size_t size = 0;
};

struct StepWeights {
  std::vector<Region> regions;
  struct Block {
    Matrix qgkv, out, up, down;
    const float *norm1, *norm1_post, *norm2, *norm2_post, *q_norm, *k_norm;
  };
  struct Flow {
    Linear mods, in, out;
    const float *norm, *norm_bias;
  };
  Matrix input, eos;
  const float *eos_bias, *out_norm, *time;
  Block blocks[12];
  Flow flow[6];
  Linear flow_input, flow_cond, final_mods, final_linear;
  float mix[24] = {};  // host values: the value-residual gate of each layer's two key-value heads
};

// Device pointers to [128, capacity] float32 key and value rows per layer.
struct Cache {
  float* keys[12];
  float* values[12];
  Region region;  // the buffer the rows are in
};

class Step {
 public:
  Step(int device, const StepWeights& weights);
  ~Step();
  Step(const Step&) = delete;
  Step& operator=(const Step&) = delete;

  // The longest cache, in rows, that the attention kernel's threadgroup memory takes.
  int limit() const;
  // Readies the frame for this cache.
  void prepare(const Cache& cache, int capacity);
  // The frame at cache row `position`: writes the row, returns the end logit and the next normalized latent.
  float run(int position, const float* previous, const float* noise, float* latent);

 private:
  struct Data;
  Data* data_;
};

struct VocosWeights {
  std::vector<Region> regions;
  struct Block {
    const float *kernel, *bias, *gamma, *norm, *norm_bias;
    Linear up, down;
  };
  Linear pre, up, head;
  const float *pre_norm, *pre_norm_bias, *up_norm, *up_norm_bias, *final_norm, *final_norm_bias;
  Block blocks[10];
};

// The Vocos stream: one object per utterance stream at a time, reset between utterances.
class Vocoder {
 public:
  Vocoder(int device, const VocosWeights& weights);
  ~Vocoder();
  Vocoder(const Vocoder&) = delete;
  Vocoder& operator=(const Vocoder&) = delete;

  void reset();
  // Spectral rows (962 values each), none while the stages fill; `flush` ends the stream and returns all that is
  // left. After the first rows, a call returns the rows of the call before it while its own still run.
  std::vector<float> push(std::span<const float> latents, bool flush);

 private:
  struct Data;
  Data* data_;
};

}  // namespace mm_pokka::gpu
