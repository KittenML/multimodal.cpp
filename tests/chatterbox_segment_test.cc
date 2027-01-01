// Chatterbox's Chinese word segmenter on a model small enough to read: the character, number and dictionary-word
// features, the Viterbi pass and the merge of listed words. With a pkuseg-zh.gguf as its argument it instead splits
// each line of its input, to compare with the publisher's segmenter.
#include <ggml.h>
#include <gguf.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../models/chatterbox/segment.h"
#include "../models/chatterbox/unicode.h"

namespace {

using mm_chatterbox::decode_utf8;
using mm_chatterbox::encode_utf8;
using mm_chatterbox::Segmenter;

// whitespace-separated pieces, each split into words, as pkuseg's cut() does for a line
std::string split(const Segmenter& segmenter, const std::string& line) {
  std::istringstream pieces(line);
  std::string piece, out;
  while (pieces >> piece)
    for (const auto& word : segmenter.cut(decode_utf8(piece))) out += (out.empty() ? "" : " ") + encode_utf8(word);
  return out;
}

void write(const std::filesystem::path& path) {
  constexpr int kTags = 5;
  enum { B, Single, I, End, First };
  // a feature and the tag it speaks for
  const std::vector<std::pair<std::string, int>> features = {
      {"$$", -1},     {"c.甲", B},     {"c.乙", End},      {"c.丙", Single},   {"c.丁", Single}, {"c.**Num", I},
      {"c.戊", Single}, {"c.己", Single}, {"w1.庚辛", B}, {"w-1.庚辛", End}, {"c.&", Single}};
  std::string names, unigram = "庚辛", dictionary = "丙丁\n戊己\n戊\n己";
  std::vector<double> weights(kTags * (features.size() + kTags), 0.0f);
  for (size_t i = 0; i < features.size(); ++i) {
    names += (i ? "\n" : "") + features[i].first;
    if (features[i].second >= 0) weights[i * kTags + features[i].second] = 5;
  }

  gguf_context* gguf = gguf_init_empty();
  ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
  const auto bytes = [&](const char* name, const std::string& text) {
    ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(text.size()));
    ggml_set_name(t, name);
    std::memcpy(t->data, text.data(), text.size());
    gguf_add_tensor(gguf, t);
  };
  const char* tags[] = {"B", "B_single", "I", "I_end", "I_first"};
  gguf_set_arr_str(gguf, "pkuseg.tags", tags, kTags);
  bytes("features", names);
  bytes("unigram", unigram);
  bytes("dictionary", dictionary);
  ggml_tensor* w = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, static_cast<int64_t>(weights.size()));
  ggml_set_name(w, "weights");
  std::memcpy(w->data, weights.data(), weights.size() * sizeof(double));
  gguf_add_tensor(gguf, w);
  const auto name = path.u8string();
  gguf_write_to_file(gguf, reinterpret_cast<const char*>(name.c_str()), false);
  gguf_free(gguf);
  ggml_free(ctx);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    const auto start = std::chrono::steady_clock::now();
    const Segmenter segmenter(argv[1]);
    std::fprintf(stderr, "loaded in %.0f ms\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    for (std::string line; std::getline(std::cin, line);) std::cout << split(segmenter, line) << '\n';
    return 0;
  }
  const auto path = std::filesystem::temp_directory_path() /
                    ("mm_chatterbox_segment_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
  write(path);
  int failed = 0;
  {
    const Segmenter segmenter(path);
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"甲乙丙", "甲乙 丙"},        // characters alone
        {"甲12", "甲12"},             // digits are one class, and continue a word
        {"庚辛丙", "庚辛 丙"},        // a word of the model's list
        {"甲乙丙丁", "甲乙 丙丁"},    // two words that a listed word joins
        {"甲乙戊己", "甲乙 戊 己"},   // but not when each is listed by itself
        {"丙,丙", "丙 , 丙"},         // punctuation is one class
        {"甲乙 丙", "甲乙 丙"},       // pieces between spaces are split apart
    };
    for (const auto& [text, expected] : cases) {
      const std::string got = split(segmenter, text);
      if (got != expected) ++failed, std::printf("%s: got '%s', expected '%s'\n", text.c_str(), got.c_str(), expected.c_str());
    }
    if (!segmenter.cut(U"").empty()) ++failed, std::printf("empty text gave words\n");
  }
  std::filesystem::remove(path);
  std::printf("%d failed\n", failed);
  return failed != 0;
}
