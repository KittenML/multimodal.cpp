// The AST front end: torchaudio's sinc resampler and Kaldi log-mel filter bank, as the publisher's
// ASTFeatureExtractor runs them, returned already cut into the 16x16 patches the model reads.
#pragma once

#include <vector>

namespace mm_ast {

constexpr int kSampleRate = 16000;
constexpr int kMels = 128;
constexpr int kFrames = 1024;       // 10.24 s; longer audio is cut here, as the publisher does
constexpr int kPatch = 16;
constexpr int kStride = 10;
constexpr int kFreqPatches = (kMels - kPatch) / kStride + 1;     // 12
constexpr int kTimePatches = (kFrames - kPatch) / kStride + 1;   // 101
constexpr int kPatches = kFreqPatches * kTimePatches;            // 1212

std::vector<float> resample_16k(const std::vector<float>& pcm, int rate);

// Fills out[kPatches * kPatch * kPatch] from 16 kHz mono PCM.
void patches(const std::vector<float>& pcm, float mean, float std, float* out);

}  // namespace mm_ast
