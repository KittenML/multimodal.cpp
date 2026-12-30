// The umT5 tokenizer of models/media/wan_text.cc on a made-up vocabulary: the most probable split of each word, one
// unknown piece for a run of unknown characters, cleaning and NFC before it, and the cut at 512 tokens.
#include "wan_parts.h"

#include <ggml-backend.h>
#include <gguf.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

// Saves a GGUF with these one-value tensors and, when given, the vocabulary.
bool write(const char* path, const std::vector<std::string>& tensors, const std::vector<std::pair<const char*, float>>& pieces) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({64 * ggml_tensor_overhead() + 4096, nullptr, false}), &ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
  for (const auto& name : tensors) {
    auto* tensor = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 1);
    ggml_set_name(tensor, name.c_str());
    *static_cast<float*>(tensor->data) = 0;
    gguf_add_tensor(file.get(), tensor);
  }
  if (!pieces.empty()) {
    std::vector<const char*> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    for (size_t i = 0; i < pieces.size(); ++i) {
      tokens.push_back(pieces[i].first);
      scores.push_back(pieces[i].second);
      types.push_back(i == 2 ? 2 : i < 2 ? 3 : 1);  // <pad> and </s> are control pieces, <unk> unknown, the rest words
    }
    gguf_set_arr_str(file.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(file.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(file.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
  }
  return gguf_write_to_file(file.get(), path, false);
}

}  // namespace

int main() {
#define SPACE "\xE2\x96\x81"
  const char* vocabulary = "wan_text_tokenizer.gguf";
  const char* encoder = "wan_text_encoder.gguf";
  std::vector<std::string> tensors{"token_embd.weight", "enc.output_norm.weight"};
  for (const char* name : {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_rel_b", "attn_o", "ffn_norm", "ffn_gate",
                           "ffn_up", "ffn_down"})
    tensors.push_back(std::string("enc.blk.0.") + name + ".weight");
  if (!write(vocabulary, {}, {{"<pad>", 0}, {"</s>", 0}, {"<unk>", 0},
                              {SPACE, -5},             // 3
                              {SPACE "cat", -4},       // 4
                              {SPACE "ca", -1},        // 5
                              {"t", -1},               // 6
                              {"s", -2},               // 7
                              {SPACE "caf\xC3\xA9", -3},  // 8
                              {SPACE "\"", -2}}) ||    // 9
      !write(encoder, tensors, {}))
    return std::puts("FAIL: could not write the test files"), 1;
  ggml_backend_load_all();
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
      ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr), &ggml_backend_free);
  const vc::media::Umt5 text(encoder, vocabulary, cpu.get());

  int failed = 0;
  const auto expect = [&](const char* what, const std::string& prompt, const std::vector<int>& want) {
    const auto got = text.tokenize(prompt);
    if (got == want) return;
    ++failed;
    std::printf("FAIL: %s:", what);
    for (const int id : got) std::printf(" %d", id);
    std::printf("\n");
  };
  expect("empty prompt", "", {1});
  expect("two pieces that score higher than one", "cat", {5, 6, 1});
  expect("words are split on their own", "cats  cats", {5, 6, 7, 5, 6, 7, 1});
  expect("one unknown piece for a run", "catzzzs", {5, 6, 2, 7, 1});
  expect("a word with no piece at its start", "zz", {3, 2, 1});
  expect("decomposed accent", "cafe\xCC\x81", {8, 1});  // NFC, as the publisher's cleaning
  expect("curly quote and line break", "\xE2\x80\x9C\ncat", {9, 5, 6, 1});
  std::string long_prompt;
  for (int i = 0; i < 600; ++i) long_prompt += "s ";
  std::vector<int> cut;
  for (int i = 0; cut.size() < 511; ++i) cut.push_back(i % 2 ? 7 : 3);
  cut.push_back(1);
  expect("512 tokens with the end token", long_prompt, cut);
  return failed != 0;
}
