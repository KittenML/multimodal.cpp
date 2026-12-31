// Check that the weight loader copies only the selected tensors into the given buffer type, byte for byte, and leaves the
// others in the mapped file; that a narrowing copy holds an F32 tensor as BF16, or refuses a value BF16 cannot hold; and that
// packed BF16 matrices give the FP16 value of every number, in page-locked memory and in parts from the file.
#include "minimax_h3_weights.h"
#include "packed_weights.h"

#include <ggml-backend.h>
#include <gguf.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Writes an F32 matrix that spans several narrowed parts, a BF16 matrix and an F32 matrix that stays in the file.
// inexact: one value of the first matrix needs more than BF16's 8 bits of mantissa.
bool write_narrow(const char* path, int64_t values, bool inexact) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({3 * ggml_tensor_overhead() + size_t(values) * sizeof(float) + 4096, nullptr, false}), &ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
  auto* narrow = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 1024, values / 1024);
  auto* half = ggml_new_tensor_2d(context.get(), GGML_TYPE_BF16, 16, 4);
  auto* stays = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 16, 4);
  ggml_set_name(narrow, "block.narrow");
  ggml_set_name(half, "block.half");
  ggml_set_name(stays, "other.stays");
  // Quarters below 64 are exact in BF16.
  for (int64_t i = 0; i < values; ++i) static_cast<float*>(narrow->data)[i] = float(i % 251) / 4.0f - 31.0f;
  if (inexact) static_cast<float*>(narrow->data)[values - 1] = 1.0f + 1.0f / 1048576.0f;
  for (int i = 0; i < 64; ++i) static_cast<ggml_bf16_t*>(half->data)[i] = ggml_fp32_to_bf16(float(i));
  for (int i = 0; i < 64; ++i) static_cast<float*>(stays->data)[i] = 0.1f * float(i);
  for (auto* tensor : {narrow, half, stays}) gguf_add_tensor(file.get(), tensor);
  return gguf_write_to_file(file.get(), path, false);
}

int narrowing(const std::string& path) {
  constexpr int64_t kValues = 1024 * 3000;  // 12 MB: two 8 MiB parts
  const auto selected = [](std::string_view name) { return name.starts_with("block."); };
  if (!write_narrow(path.c_str(), kValues, false)) return std::puts("FAIL: could not write the narrowing test file"), 1;
  {
    vc::media::MiniMaxH3Weights weights(path);
    weights.pin(ggml_backend_cpu_buffer_type(), selected, false, true);
    const auto &narrow = weights.at("block.narrow"), &half = weights.at("block.half"), &stays = weights.at("other.stays");
    if (narrow.type != GGML_TYPE_BF16 || narrow.bytes != size_t(kValues) * sizeof(ggml_bf16_t))
      return std::puts("FAIL: the F32 matrix was not narrowed"), 1;
    for (int64_t i = 0; i < kValues; ++i) {
      ggml_bf16_t value;
      std::memcpy(&value, narrow.data + i * sizeof(value), sizeof(value));
      if (ggml_bf16_to_fp32(value) != float(i % 251) / 4.0f - 31.0f)
        return std::printf("FAIL: narrowed element %lld\n", (long long)i), 1;
    }
    if (half.type != GGML_TYPE_BF16 || half.bytes != 64 * sizeof(ggml_bf16_t)) return std::puts("FAIL: BF16 matrix changed"), 1;
    for (int i = 0; i < 64; ++i) {
      ggml_bf16_t value;
      std::memcpy(&value, half.data + i * sizeof(value), sizeof(value));
      if (ggml_bf16_to_fp32(value) != float(i)) return std::printf("FAIL: BF16 element %d\n", i), 1;
    }
    if (stays.type != GGML_TYPE_F32 || stays.bytes != 64 * sizeof(float) || !weights.mapped(stays))
      return std::puts("FAIL: a tensor that was not selected changed"), 1;
  }
  if (!write_narrow(path.c_str(), kValues, true)) return std::puts("FAIL: could not write the inexact test file"), 1;
  vc::media::MiniMaxH3Weights weights(path);
  try {
    weights.pin(ggml_backend_cpu_buffer_type(), selected, false, true);
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("block.narrow") != std::string::npos) return 0;
    return std::printf("FAIL: unexpected error: %s\n", error.what()), 1;
  }
  return std::puts("FAIL: an inexact F32 value was narrowed"), 1;
}

// GGML cannot write a tensor name of 64 bytes or more, so this GGUF is written by hand.
int long_names(const std::string& path) {
  const std::string name = "text_encoders.t5xxl.transformer.encoder.block.23.layer.1.DenseReluDense.wi_1.weight";
  std::string file = "GGUF";
  const auto put = [&file](uint64_t value, int bytes) { file.append(reinterpret_cast<const char*>(&value), size_t(bytes)); };
  put(3, 4), put(1, 8), put(0, 8);  // version, tensors, metadata
  put(name.size(), 8);
  file += name;
  put(2, 4), put(4, 8), put(2, 8), put(GGML_TYPE_F32, 4), put(0, 8);
  file.resize((file.size() + 31) / 32 * 32);
  const float values[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  file.append(reinterpret_cast<const char*>(values), sizeof(values));
  std::ofstream(path, std::ios::binary).write(file.data(), std::streamsize(file.size()));
  const auto records = vc::media::read_gguf_records(path);
  const auto found = records.find(name);
  if (found == records.end() || found->second.type != GGML_TYPE_F32 || found->second.dimensions != 2 ||
      found->second.shape[0] != 4 || found->second.shape[1] != 2 || found->second.bytes != sizeof(values) ||
      found->second.offset != file.size() - sizeof(values))
    return std::puts("FAIL: a long tensor name was not read"), 1;
  vc::media::MiniMaxH3Weights weights(path);
  return std::memcmp(weights.at(name).data, values, sizeof(values)) ? (std::puts("FAIL: long-named data"), 1) : 0;
}

// The FP16 values of 256 packed numbers, unpacked as the kernels do it.
std::vector<ggml_fp16_t> unpacked(const uint8_t* packed) {
  std::vector<ggml_fp16_t> result;
  for (size_t part = 0; part < 8; ++part) {
    uint32_t words[16];
    std::memcpy(words, packed + 48 * part + (part < 2 ? 0 : 32), 48);
    std::memcpy(words + 12, packed + 96 + 16 * (part % 2) + 4 * (part / 2), 4);
    for (size_t n = 0; n < 3; ++n) {
      words[13 + n] = words[12] << (15 - n) & 0x80008000;
      for (size_t i = 0; i < 4; ++i) words[13 + n] |= (words[4 * n + i] & 0x00070007) << (3 + 3 * i);
    }
    for (const auto word : words)
      for (const auto half : {word & 0xfff8, word >> 16 & 0xfff8}) result.push_back(ggml_fp32_to_fp16(ggml_fp16_to_fp32(ggml_fp16_t(half)) / 8));
  }
  return result;
}

int packing(const std::string& path) {
  // All BF16 numbers below 8192, then 24 MB of others: several parts of 8 MiB.
  constexpr int64_t kWidth = 1024, kRows = 12000;
  std::vector<ggml_bf16_t> values;
  for (uint32_t bits = 0; bits < 65536; ++bits)
    if (std::fabs(ggml_bf16_to_fp32({uint16_t(bits)})) < 8192) values.push_back({uint16_t(bits)});
  const size_t all = values.size();
  while (values.size() < size_t(kWidth * kRows)) values.push_back(values[values.size() * 7919 % all]);
  for (const bool large : {false, true}) {
    if (large) values.back() = ggml_fp32_to_bf16(8192.0f);
    {
      const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
          ggml_init({2 * ggml_tensor_overhead() + values.size() * sizeof(ggml_bf16_t) + 4096, nullptr, false}), &ggml_free);
      const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
      auto* matrix = ggml_new_tensor_2d(context.get(), GGML_TYPE_BF16, kWidth, kRows);
      auto* plain = ggml_new_tensor_1d(context.get(), GGML_TYPE_BF16, kWidth);
      ggml_set_name(matrix, "block.matrix");
      ggml_set_name(plain, "block.plain");
      std::memcpy(matrix->data, values.data(), ggml_nbytes(matrix));
      std::memcpy(plain->data, values.data(), ggml_nbytes(plain));
      for (auto* tensor : {matrix, plain}) gguf_add_tensor(file.get(), tensor);
      if (!gguf_write_to_file(file.get(), path.c_str(), false)) return std::puts("FAIL: could not write the packing test file"), 1;
    }
    const vc::media::MiniMaxH3Weights mapped(path);
    vc::media::MiniMaxH3Weights pinned(path);
    const auto every = [](std::string_view) { return true; };
    const std::vector sources{&mapped.at("block.matrix"), &mapped.at("block.plain")};
    const auto form = vc::media::MiniMaxH3Weights::packed(*sources[0]);
    if (form.type != GGML_TYPE_I8 || form.bytes != sources[0]->bytes / 16 * 13 || vc::media::MiniMaxH3Weights::packed(*sources[1]).type != GGML_TYPE_BF16)
      return std::puts("FAIL: the packed form"), 1;
    // Parts of a size that divides nothing, as a ring may ask for.
    std::vector<uint8_t> parts(form.bytes);
    std::atomic<vc::media::Packing> result{vc::media::Packing::done};
    const auto packer = mapped.packer(sources, result);
    for (size_t at = 0; at < parts.size(); at += 1000003) packer(parts.data() + at, sources[0]->data + at, std::min(parts.size() - at, size_t(1000003)));
    if (result != (large ? vc::media::Packing::too_large : vc::media::Packing::done)) return std::puts("FAIL: a value that cannot be packed was not noticed, or another one was refused"), 1;
    try {
      pinned.pin(ggml_backend_cpu_buffer_type(), every, false, false, every);
    } catch (const vc::media::CannotPack&) {
      if (!large) return std::puts("FAIL: the matrix was not packed"), 1;
      // The same weights load as they are then.
      pinned.unpin();
      pinned.pin(ggml_backend_cpu_buffer_type(), every, false);
      const auto& matrix = pinned.at("block.matrix");
      if (matrix.type != GGML_TYPE_BF16 || std::memcmp(matrix.data, values.data(), matrix.bytes) != 0)
        return std::puts("FAIL: the matrix differs after it could not be packed"), 1;
      continue;
    }
    if (large) return std::puts("FAIL: a value of 8192 was packed"), 1;
    const auto &matrix = pinned.at("block.matrix"), &plain = pinned.at("block.plain");
    if (matrix.type != GGML_TYPE_I8 || matrix.bytes != form.bytes || std::memcmp(matrix.data, parts.data(), form.bytes) != 0 ||
        plain.type != GGML_TYPE_BF16 || std::memcmp(plain.data, values.data(), plain.bytes) != 0)
      return std::puts("FAIL: the packed copies differ"), 1;
    for (size_t at = 0; at < values.size(); at += vc::media::kPackedValues) {
      const auto got = unpacked(parts.data() + at / vc::media::kPackedValues * vc::media::kPackedBytes);
      for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != ggml_fp32_to_fp16(ggml_bf16_to_fp32(values[at + i]))) return std::printf("FAIL: packed value %zu\n", at + i), 1;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::puts("usage: mm_minimax_h3_weights_test FILE.gguf"), 2;
  const std::vector<std::pair<std::string, int64_t>> shapes{{"block.0.kept", 4099}, {"block.0.mapped", 513}, {"block.1.kept", 7}, {"last.kept", 65537}};
  size_t bytes = ggml_tensor_overhead() * shapes.size();
  for (const auto& [name, count] : shapes) bytes += GGML_PAD(count * sizeof(float), 64);
  {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({bytes, nullptr, false}), &ggml_free);
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
    for (size_t index = 0; index < shapes.size(); ++index) {
      auto* tensor = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, shapes[index].second);
      ggml_set_name(tensor, shapes[index].first.c_str());
      for (int64_t i = 0; i < shapes[index].second; ++i) static_cast<float*>(tensor->data)[i] = float(index * 100000 + i);
      gguf_add_tensor(file.get(), tensor);
    }
    if (!gguf_write_to_file(file.get(), argv[1], false)) return std::puts("FAIL: could not write the test file"), 1;
  }

  const auto selected = [](std::string_view name) { return name.find("mapped") == std::string_view::npos; };
  const vc::media::MiniMaxH3Weights mapped(argv[1]);
  const vc::media::MiniMaxH3Weights pinned(argv[1], false, ggml_backend_cpu_buffer_type(), selected);
  const auto distance = [](const vc::media::MiniMaxH3Weights& weights, const std::string& name) {
    return weights.at(name).data - weights.at("block.0.mapped").data;
  };
  for (size_t index = 0; index < shapes.size(); ++index) {
    const auto& [name, count] = shapes[index];
    const auto &before = mapped.at(name), &after = pinned.at(name);
    if (after.bytes != count * sizeof(float) || std::memcmp(before.data, after.data, after.bytes) != 0)
      return std::printf("FAIL: %s differs\n", name.c_str()), 1;
    for (int64_t i = 0; i < count; ++i) {
      float value;
      std::memcpy(&value, after.data + i * sizeof(float), sizeof(float));
      if (value != float(index * 100000 + i)) return std::printf("FAIL: %s element %lld\n", name.c_str(), (long long)i), 1;
    }
    // Tensors that stay in the file keep their distance to each other; copied ones leave it.
    if (selected(name) == (distance(mapped, name) == distance(pinned, name)))
      return std::printf("FAIL: %s is in the wrong memory\n", name.c_str()), 1;
  }
#if defined(__linux__)
  // Asked for, the file is mapped shared: a page lock on a private mapping copies the file on newer kernels.
  const auto perms = [](const uint8_t* data) {
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
      unsigned long long begin = 0, end = 0;
      char flags[5] = {};
      if (std::sscanf(line.c_str(), "%llx-%llx %4s", &begin, &end, flags) == 3 && uintptr_t(data) >= begin && uintptr_t(data) < end)
        return std::string(flags);
    }
    return std::string();
  };
  const vc::media::MiniMaxH3Weights shared(argv[1], false, nullptr, {}, true);
  if (!shared.shared() || mapped.shared() || perms(shared.at("block.0.mapped").data) != "r--s" ||
      perms(mapped.at("block.0.mapped").data) != "r--p")
    return std::puts("FAIL: the file's mapping is not what was asked for"), 1;
#endif
  // Over the limit nothing is locked, and every tensor still comes from the file.
  vc::media::MiniMaxH3Weights limited(argv[1]);
  try {
    limited.pin(ggml_backend_cpu_buffer_type(), selected, false, false, {}, 1);
    return std::puts("FAIL: more than the limit was locked"), 1;
  } catch (const vc::media::CannotPageLock&) {
  }
  if (!limited.mapped(limited.at("last.kept"))) return std::puts("FAIL: a tensor moved although the limit refused"), 1;
  if (narrowing(std::string(argv[1]) + ".narrow.gguf") || packing(std::string(argv[1]) + ".packed.gguf") ||
      long_names(std::string(argv[1]) + ".long.gguf"))
    return 1;
  return std::puts("PASS"), 0;
}
