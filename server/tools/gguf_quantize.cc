#include "gguf_quantize.h"

#include <gguf.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

namespace vc::media {
namespace {

using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

bool eligible(const ggml_tensor* tensor, ggml_type type, const std::vector<std::string>& keep) {
  if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16) return false;
  if (ggml_n_dims(tensor) != 2 || tensor->ne[1] < 2 || tensor->ne[0] % ggml_blck_size(type) != 0) return false;
  const std::string name = ggml_get_name(tensor);
  return std::none_of(keep.begin(), keep.end(), [&](const std::string& part) { return name.find(part) != std::string::npos; });
}

void widen(ggml_type type, const void* source, float* destination, int64_t count) {
  if (type == GGML_TYPE_F32) std::memcpy(destination, source, size_t(count) * sizeof(float));
  else if (type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(source), destination, count);
  else ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(source), destination, count);
}

void pad(std::ofstream& output, size_t bytes, size_t alignment) {
  static const std::vector<char> zeros(4096);
  for (size_t left = (alignment - bytes % alignment) % alignment; left;) {
    const auto n = std::min(left, zeros.size());
    output.write(zeros.data(), std::streamsize(n));
    left -= n;
  }
}

}  // namespace

GgufQuantizeSummary quantize_gguf(const std::filesystem::path& input_path, const std::filesystem::path& output_path,
                                  ggml_type type, const std::vector<std::string>& keep, int threads) {
  if (!ggml_is_quantized(type)) throw std::invalid_argument("gguf_quantize: target type must be block-quantized");
  if (ggml_quantize_requires_imatrix(type)) throw std::invalid_argument("gguf_quantize: target type needs an importance matrix");
  threads = std::max(1, threads);
  ggml_quantize_init(type);  // once, before the worker threads use its tables
  ggml_context* raw = nullptr;
  Gguf source(gguf_init_from_file(input_path.string().c_str(), {true, &raw}), &gguf_free);
  Context tensors(raw, &ggml_free);
  if (!source || !tensors) throw std::runtime_error("gguf_quantize: could not read " + input_path.string());
  const int64_t count = gguf_get_n_tensors(source.get());
  const size_t data_offset = gguf_get_data_offset(source.get());
  const size_t alignment = gguf_get_alignment(source.get());

  Gguf target(gguf_init_empty(), &gguf_free);
  gguf_set_kv(target.get(), source.get());
  gguf_set_val_str(target.get(), "vc.quantize.type", ggml_type_name(type));
  std::string kept_names;
  for (const auto& part : keep) kept_names += (kept_names.empty() ? "" : ",") + part;
  gguf_set_val_str(target.get(), "vc.quantize.keep", kept_names.c_str());
  if (gguf_get_alignment(target.get()) != alignment) throw std::runtime_error("gguf_quantize: alignment was not preserved");

  Context meta(ggml_init({size_t(count + 1) * ggml_tensor_overhead(), nullptr, true}), &ggml_free);
  std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> plan;
  GgufQuantizeSummary summary;
  for (int64_t i = 0; i < count; ++i) {
    const auto* stored = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(source.get(), i));
    const bool convert = eligible(stored, type, keep);
    auto* written = ggml_new_tensor(meta.get(), convert ? type : stored->type, GGML_MAX_DIMS, stored->ne);
    ggml_set_name(written, stored->name);
    gguf_add_tensor(target.get(), written);
    plan.emplace_back(stored, written);
    (convert ? summary.quantized : summary.kept) += 1;
  }

  std::ifstream input(input_path, std::ios::binary);
  const auto partial = output_path.string() + ".part";
  std::ofstream output(partial, std::ios::binary | std::ios::trunc);
  if (!input || !output) throw std::runtime_error("gguf_quantize: could not open the input or output file");
  const size_t meta_size = gguf_get_meta_size(target.get());
  std::vector<char> header(meta_size);
  output.write(header.data(), std::streamsize(meta_size));  // placeholder; the real header is written last

  std::vector<uint8_t> bytes, packed;
  std::vector<float> floats;
  for (int64_t i = 0; i < count; ++i) {
    const auto [stored, written] = plan[size_t(i)];
    const size_t stored_bytes = ggml_nbytes(stored);
    bytes.resize(stored_bytes);
    input.seekg(std::streamoff(data_offset + gguf_get_tensor_offset(source.get(), i)));
    if (!input.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(stored_bytes)))
      throw std::runtime_error(std::string("gguf_quantize: truncated tensor ") + stored->name);
    summary.bytes_in += stored_bytes;
    if (written->type == stored->type) {
      output.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(stored_bytes));
      pad(output, stored_bytes, alignment);
      summary.bytes_out += stored_bytes;
      continue;
    }
    const int64_t width = stored->ne[0], rows = ggml_nrows(stored);
    const size_t row_bytes = ggml_row_size(type, width);
    floats.resize(size_t(width * rows));
    packed.resize(row_bytes * size_t(rows));
    widen(stored->type, bytes.data(), floats.data(), width * rows);
    // Rows are quantized independently, so splitting them across threads gives the same bytes as one thread.
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
      const int64_t first = rows * t / threads, last = rows * (t + 1) / threads;
      if (first == last) continue;
      workers.emplace_back([&, first, last] {
        ggml_quantize_chunk(type, floats.data(), packed.data(), first * width, last - first, width, nullptr);
      });
    }
    for (auto& worker : workers) worker.join();
    if (packed.size() != ggml_nbytes(written)) throw std::runtime_error("gguf_quantize: unexpected quantized size");
    output.write(reinterpret_cast<const char*>(packed.data()), std::streamsize(packed.size()));
    pad(output, packed.size(), alignment);
    summary.bytes_out += packed.size();
  }
  gguf_get_meta_data(target.get(), header.data());
  output.seekp(0);
  output.write(header.data(), std::streamsize(meta_size));
  output.close();
  if (!output) throw std::runtime_error("gguf_quantize: write failed for " + partial);
  std::filesystem::rename(partial, output_path);
  return summary;
}

}  // namespace vc::media
