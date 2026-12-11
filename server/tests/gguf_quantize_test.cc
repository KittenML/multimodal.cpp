// vc-gguf-quantize rule: 2-D F32/F16/BF16 matrices whose rows fit the block become the target type with exactly
// ggml_quantize_chunk's bytes (any thread count); 1-D tensors, kept names, short rows and metadata stay bit for bit.
#include "gguf_quantize.h"

#include <ggml.h>
#include <gguf.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unistd.h>
#include <random>
#include <string>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
}  // namespace

int main() {
  const auto folder = std::filesystem::temp_directory_path() / ("vc-gguf-quantize-" + std::to_string(::getpid()));
  std::filesystem::create_directories(folder);
  const auto in = folder / "in.gguf", out = folder / "out.gguf", out1 = folder / "out1.gguf";
  ggml_context* ctx = ggml_init({size_t(4) << 20, nullptr, false});
  struct Spec { const char* name; ggml_type type; int64_t ne0, ne1; };
  const Spec specs[] = {{"layers.0.mlp.up_proj.weight", GGML_TYPE_BF16, 512, 3}, {"layers.0.norm.weight", GGML_TYPE_F32, 512, 1},
                        {"embed_tokens.weight", GGML_TYPE_BF16, 256, 4}, {"emb_in.weight", GGML_TYPE_F32, 128, 4},
                        {"layers.0.o_proj.weight", GGML_TYPE_F16, 256, 2}};
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 0.05f);
  gguf_context* source = gguf_init_empty();
  gguf_set_val_str(source, "tokenizer.huggingface.json", "{\"model\":1}");
  std::vector<ggml_tensor*> tensors;
  for (const auto& spec : specs) {
    auto* t = spec.ne1 == 1 ? ggml_new_tensor_1d(ctx, spec.type, spec.ne0) : ggml_new_tensor_2d(ctx, spec.type, spec.ne0, spec.ne1);
    ggml_set_name(t, spec.name);
    std::vector<float> values(size_t(ggml_nelements(t)));
    for (auto& v : values) v = normal(rng);
    if (spec.type == GGML_TYPE_F32) std::memcpy(t->data, values.data(), ggml_nbytes(t));
    else if (spec.type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(values.data(), static_cast<ggml_fp16_t*>(t->data), ggml_nelements(t));
    else ggml_fp32_to_bf16_row(values.data(), static_cast<ggml_bf16_t*>(t->data), ggml_nelements(t));
    gguf_add_tensor(source, t);
    tensors.push_back(t);
  }
  gguf_write_to_file(source, in.string().c_str(), false);
  gguf_free(source);

  const auto summary = vc::media::quantize_gguf(in, out, GGML_TYPE_Q4_K, {"embed_tokens"}, 3);
  vc::media::quantize_gguf(in, out1, GGML_TYPE_Q4_K, {"embed_tokens"}, 1);
  expect(summary.quantized == 2 && summary.kept == 3, "two matrices quantized, three tensors kept");
  ggml_context* read = nullptr;
  gguf_context* result = gguf_init_from_file(out.string().c_str(), {false, &read});
  expect(result && read, "output GGUF reads back");
  if (!result || !read) return 1;
  const auto key = gguf_find_key(result, "tokenizer.huggingface.json");
  expect(key >= 0 && std::string(gguf_get_val_str(result, key)) == "{\"model\":1}", "metadata copied");
  for (auto* t : tensors) {
    const auto* got = ggml_get_tensor(read, t->name);
    const bool quantize = std::string(t->name) == "layers.0.mlp.up_proj.weight" || std::string(t->name) == "layers.0.o_proj.weight";
    expect(got && got->type == (quantize ? GGML_TYPE_Q4_K : t->type), t->name);
    if (!got) continue;
    if (!quantize) {
      expect(ggml_nbytes(got) == ggml_nbytes(t) && std::memcmp(got->data, t->data, ggml_nbytes(t)) == 0, "kept tensor is bit for bit");
      continue;
    }
    std::vector<float> floats(size_t(ggml_nelements(t)));
    if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(t->data), floats.data(), ggml_nelements(t));
    else ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(t->data), floats.data(), ggml_nelements(t));
    std::vector<uint8_t> expected(ggml_row_size(GGML_TYPE_Q4_K, t->ne[0]) * size_t(t->ne[1]));
    ggml_quantize_chunk(GGML_TYPE_Q4_K, floats.data(), expected.data(), 0, t->ne[1], t->ne[0], nullptr);
    expect(ggml_nbytes(got) == expected.size() && std::memcmp(got->data, expected.data(), expected.size()) == 0,
           "quantized bytes equal ggml_quantize_chunk");
  }
  gguf_free(result);
  ggml_free(read);
  std::ifstream a(out, std::ios::binary), b(out1, std::ios::binary);
  const std::string bytes_a((std::istreambuf_iterator<char>(a)), {}), bytes_b((std::istreambuf_iterator<char>(b)), {});
  expect(bytes_a == bytes_b, "three threads and one thread write the same file");
  ggml_free(ctx);
  std::filesystem::remove_all(folder);
  if (failures) return 1;
  std::puts("gguf_quantize: ok");
  return 0;
}
