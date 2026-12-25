// The sizes of GigaAM's encoders: the Conformer of v3 and of the speech detector, and the Zapformer of v4 and Multilingual v2.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mm_gigaam {

struct Shape {
  int layers, width, heads, expansion;
  int kernel, subsample_kernel;
  float rope_base;
  int head() const { return width / heads; }
};
constexpr Shape kRecognizer{16, 768, 16, 4, 5, 5, 5000.f};
constexpr Shape kDetector{5, 128, 4, 2, 15, 3, 10000.f};

// A Zapformer's stacks of layers work at their own widths, and on `factor` neighbouring frames as one.
struct ZapformerShape {
  struct Stack {
    int factor, width, layers, heads, head, expansion;
    int kernel;  // of the convolution, or 0 where a stack's layers have neither that nor a second feed-forward module
  };
  int channels[3];  // of the convolutions in front
  std::vector<Stack> stacks;
  bool silu = false;  // SiLU activations, else the publisher's two variants of Swish
  int film = 0;       // every how many layers the language scales and shifts the values, 0: a model without languages
  int width() const { return stacks[0].width; }
};
constexpr float kZapformerRope = 10000.f;
constexpr int kLanguage = 128;       // width of a language's embedding
constexpr int kLanguageHidden = 2048;  // of the layer that mixes it into the encoder's frames

// What the encoder's frames go through at the end: the joint network's projection, a CTC layer whose best label is kept,
// or the detector's probability of speech.
struct Head {
  enum class Kind { kJoint, kLabels, kSpeech } kind;
  std::string name;
  int outputs;  // of a joint network a multiple of 16
};

// One recording: kMels values for each of its mel frames, and for a model with languages the embedding of its own.
struct Stream;
struct Features {
  const float* mel;
  int frames;
  const float* language = nullptr;
  int chunk = 0;  // encoder frames that see each other and kLeft before, for a model that can listen live; 0: they see all
  Stream* stream = nullptr;  // of a recording that goes on: what the encoder keeps of the part before
};
// Of every layer the last kLeft frames of its keys, values and the convolution's input, at the layer's own frame rate.
struct Stream {
  int64_t position = 0;  // encoder frames before
  int place = -1;        // on a GPU, which has them in its own memory
  struct Layer {
    std::vector<float> keys, values, series;
  };
  std::vector<Layer> layers;
};
constexpr int kLeft = 32;     // encoder frames before its own that a frame of such a chunk sees
constexpr int kEarlier = 16;  // mel frames before a later part's first one that have to be in memory in front of it

// The most mel frames of a batch's recordings: 30 seconds, and the detector's windows of 10.
constexpr int kLongestMel = 3000, kDetectorMel = 1000;

// Encoder frames of a recording of n mel frames: two convolutions of stride two.
inline int encoder_frames(int mel) { return (mel + 3) / 4; }

}  // namespace mm_gigaam
