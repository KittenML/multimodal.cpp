#include "minimax_h3_weights.h"

#include "json_lite.h"

#include <ggml-backend.h>
#include <gguf.h>

#if defined(_WIN32)
#include "vc/windows_process.h"
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace vc::media {
namespace {

// Runs work(offset, count) over [0, total) in chunks on every CPU this process may use.
template <class Work>
void parallel_chunks(size_t total, size_t chunk, const Work& work) {
  static const size_t cpus = [] {
#if defined(__linux__)
    cpu_set_t set;
    return sched_getaffinity(0, sizeof(set), &set) == 0 ? size_t(std::max(1, CPU_COUNT(&set))) : size_t(1);
#else
    return size_t(std::max(1u, std::thread::hardware_concurrency()));
#endif
  }();
  const size_t chunks = (total + chunk - 1) / chunk;
  std::atomic<size_t> next{0};
  const auto run = [&] {
    for (size_t index; (index = next++) < chunks;) work(index * chunk, std::min(chunk, total - index * chunk));
  };
  std::vector<std::thread> threads;
  for (size_t i = 1; i < std::min(cpus, chunks); ++i) threads.emplace_back(run);
  run();
  for (auto& thread : threads) thread.join();
}

size_t integer(const json::Value& value, size_t limit, const std::string& key) {
  if (!value.is_number() || value.num < 0 || value.num >= double(limit) || std::trunc(value.num) != value.num)
    throw std::runtime_error("invalid MiniMax-H3 safetensors integer for " + key);
  return size_t(value.num);
}

json::Value object(std::string_view contents, const std::filesystem::path& path) {
  json::Value result;
  std::string error;
  if (!json::parse(contents, &result, &error) || !result.is_object())
    throw std::runtime_error("invalid MiniMax-H3 safetensors JSON in " + path.string() + " " + error);
  return result;
}

struct Shard {
  Shard(const std::filesystem::path& path, ggml_backend_buffer_type_t pinned_host) {
#if defined(_WIN32)
    vc::win::Handle file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr));
    LARGE_INTEGER bytes;
    if (!file || !GetFileSizeEx(file.get(), &bytes) || bytes.QuadPart < 8)
      throw std::runtime_error("could not open MiniMax-H3 shard " + path.string());
    size = size_t(bytes.QuadPart);
#else
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("could not open MiniMax-H3 shard " + path.string());
    struct stat info{};
    if (fstat(fd, &info) != 0 || info.st_size < 8 || !S_ISREG(info.st_mode)) {
      close(fd);
      throw std::runtime_error("invalid MiniMax-H3 shard size " + path.string());
    }
    size = size_t(info.st_size);
#endif
    if (pinned_host) {
      pinned.reset(ggml_backend_buft_alloc_buffer(pinned_host, size));
      if (!pinned || ggml_backend_buffer_get_type(pinned.get()) != pinned_host) {
#ifndef _WIN32
        close(fd);
#endif
        throw std::runtime_error("could not pin MiniMax-H3 weight shard " + path.string());
      }
      // pread, not mmap + memcpy: mapped source pages would count in RSS alongside the pinned copy (a 66 GB GGUF doubled peak RSS).
      auto* destination = static_cast<uint8_t*>(ggml_backend_buffer_get_base(pinned.get()));
      for (size_t done = 0; done < size;) {
#if defined(_WIN32)
        const DWORD count = static_cast<DWORD>(std::min(size - done, size_t(1) << 30));
        DWORD got = 0;
        if (!ReadFile(file.get(), destination + done, count, &got, nullptr) || got == 0)
          throw std::runtime_error("could not read MiniMax-H3 weight shard " + path.string());
#else
        const ssize_t got = pread(fd, destination + done, std::min<size_t>(size - done, size_t(1) << 30), off_t(done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
          close(fd);
          throw std::runtime_error("could not read MiniMax-H3 weight shard " + path.string());
        }
#endif
        done += size_t(got);
      }
#ifndef _WIN32
      close(fd);
#endif
      data = destination;
      return;
    }
#if defined(_WIN32)
    const vc::win::Handle map(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
    const void* mapped = map ? MapViewOfFile(map.get(), FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!mapped) throw std::runtime_error("could not map MiniMax-H3 shard " + path.string());
#else
    const void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("could not map MiniMax-H3 shard " + path.string());
#endif
    data = static_cast<const uint8_t*>(mapped);
  }

  ~Shard() {
    if (pinned) return;
#if defined(_WIN32)
    UnmapViewOfFile(data);
#else
    munmap(const_cast<uint8_t*>(data), size);
#endif
  }
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;

  const uint8_t* data = nullptr;
  size_t size = 0;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> pinned{nullptr, ggml_backend_buffer_free};
};

}  // namespace

std::map<std::string, GgufRecord, std::less<>> read_gguf_records(const std::filesystem::path& path) {
  ggml_context* metadata = nullptr;
  const auto filename = path.u8string();
  std::unique_ptr<gguf_context, decltype(&gguf_free)> index(
      gguf_init_from_file(reinterpret_cast<const char*>(filename.c_str()), {true, &metadata}), &gguf_free);
  std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(metadata, &ggml_free);
  if (!index || !tensors) throw std::runtime_error("could not read GGUF " + path.string());
  const auto file_size = std::filesystem::file_size(path);
  const auto data_start = gguf_get_data_offset(index.get());
  std::map<std::string, GgufRecord, std::less<>> records;
  for (int64_t i = 0; i < gguf_get_n_tensors(index.get()); ++i) {
    const char* name = gguf_get_tensor_name(index.get(), i);
    const auto* tensor = ggml_get_tensor(tensors.get(), name);
    if (!tensor) throw std::runtime_error("GGUF tensor table is inconsistent in " + path.string());
    GgufRecord record{tensor->type, ggml_n_dims(tensor), {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]},
                      data_start + gguf_get_tensor_offset(index.get(), i), ggml_nbytes(tensor)};
    if (record.offset > file_size || record.bytes > file_size - record.offset || !records.emplace(name, record).second)
      throw std::runtime_error("GGUF tensor exceeds the file or repeats: " + std::string(name));
  }
  return records;
}

class MiniMaxH3Weights::Mapping {
 public:
  explicit Mapping(ggml_backend_buffer_type_t pinned_host) : pinned_host_(pinned_host) {}

  void read(const std::filesystem::path& path) {
    if (path.extension() == ".gguf") {
      const auto records = read_gguf_records(path);
      auto shard = std::make_unique<Shard>(path, pinned_host_);
      for (const auto& [name, record] : records)
        tensors.emplace(name, MiniMaxH3Weight{record.type, record.dimensions, record.shape, shard->data + record.offset, record.bytes});
      shards_.push_back(std::move(shard));
      return;
    }
    if (path.extension() == ".safetensors") {
      add_shard(path);
      return;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    constexpr size_t kMaxIndex = 16 << 20;
    const auto length = file.tellg();
    if (length <= 0 || length > kMaxIndex) throw std::runtime_error("invalid MiniMax-H3 index size " + path.string());
    file.seekg(0);
    std::string contents(size_t(length), '\0');
    if (!file.read(contents.data(), length)) throw std::runtime_error("could not read MiniMax-H3 index " + path.string());
    auto index = object(contents, path);
    const auto* weights = index.get("weight_map");
    if (!weights || !weights->is_object() || weights->obj.empty())
      throw std::runtime_error("MiniMax-H3 index has no weight map " + path.string());
    std::set<std::string> files;
    for (const auto& entry : weights->obj) {
      const auto& filename = entry.second.str;
      const std::filesystem::path relative(filename);
      if (!entry.second.is_string() || relative.filename() != relative || relative.extension() != ".safetensors")
        throw std::runtime_error("invalid MiniMax-H3 shard name " + filename);
      files.insert(filename);
    }
    for (const auto& filename : files) add_shard(path.parent_path() / filename);
    for (const auto& entry : weights->obj) {
      if (!tensors.contains(entry.first)) throw std::runtime_error("MiniMax-H3 index is missing tensor " + entry.first);
    }
  }

  std::map<std::string, MiniMaxH3Weight, std::less<>> tensors;

 private:
  void add_shard(const std::filesystem::path& path) {
    auto shard = std::make_unique<Shard>(path, pinned_host_);
    uint64_t header_size = 0;
    for (int i = 0; i < 8; ++i) header_size |= uint64_t(shard->data[i]) << (8 * i);
    constexpr size_t kMaxHeader = 16 << 20;
    if (header_size < 2 || header_size > kMaxHeader || header_size > shard->size - 8)
      throw std::runtime_error("invalid MiniMax-H3 shard header size " + path.string());
    const auto header = object({reinterpret_cast<const char*>(shard->data + 8), size_t(header_size)}, path);
    const size_t payload_size = shard->size - 8 - header_size;
    for (const auto& entry : header.obj) {
      const auto& name = entry.first;
      if (name == "__metadata__") continue;
      const auto& spec = entry.second;
      const auto dtype = spec.string_or("dtype", "");
      if (dtype != "BF16" && dtype != "F32") continue;
      const auto* shape = spec.get("shape");
      const auto* range = spec.get("data_offsets");
      if (!shape || !shape->is_array() || shape->arr.empty() || !range || !range->is_array() || range->arr.size() != 2)
        throw std::runtime_error("invalid MiniMax-H3 tensor shape or range for " + name);
      auto start = integer(range->arr[0], payload_size + 1, name);
      auto end = integer(range->arr[1], payload_size + 1, name);
      MiniMaxH3Weight weight{dtype == "BF16" ? GGML_TYPE_BF16 : GGML_TYPE_F32,
                             int(std::min(shape->arr.size(), size_t(GGML_MAX_DIMS))),
                             {1, 1, 1, 1}, shard->data + 8 + header_size + start, end - start};
      if (start >= end) throw std::runtime_error("invalid MiniMax-H3 tensor range for " + name);
      size_t bytes = ggml_type_size(weight.type);
      for (size_t dim = 0; dim < shape->arr.size(); ++dim) {
        const auto extent = integer(shape->arr[shape->arr.size() - 1 - dim], std::numeric_limits<int32_t>::max(), name);
        if (!extent || bytes > weight.bytes / extent)
          throw std::runtime_error("invalid MiniMax-H3 tensor extent for " + name);
        bytes *= extent;
        // Fold leading dimensions of convolution tensors when they exceed GGML's four-axis limit.
        weight.shape[std::min(dim, size_t(GGML_MAX_DIMS - 1))] *= extent;
      }
      if (bytes != weight.bytes || !tensors.emplace(name, weight).second)
        throw std::runtime_error("invalid or duplicate MiniMax-H3 tensor " + name);
    }
    shards_.push_back(std::move(shard));
  }

  std::vector<std::unique_ptr<Shard>> shards_;
  ggml_backend_buffer_type_t pinned_host_;
};

namespace {

#if defined(__linux__)
constexpr int kPreferredNode = 1;  // MPOL_PREFERRED from <linux/mempolicy.h>, without a libnuma dependency
#endif

}  // namespace

MiniMaxH3Weights::MiniMaxH3Weights(const std::filesystem::path& path, bool release_pages, ggml_backend_buffer_type_t pinned_host)
    : mapping_(std::make_unique<Mapping>(pinned_host)), release_pages_(release_pages), mapped_(!pinned_host) {
  mapping_->read(path);
}
MiniMaxH3Weights::~MiniMaxH3Weights() = default;

const MiniMaxH3Weight& MiniMaxH3Weights::at(std::string_view name) const {
  auto found = mapping_->tensors.find(name);
  if (found == mapping_->tensors.end()) throw std::runtime_error("missing MiniMax-H3 tensor " + std::string(name));
  return found->second;
}

ggml_tensor* MiniMaxH3Weights::tensor(ggml_context* context, const std::string& name, ggml_type type) const {
  const auto& source = at(name);
  auto* tensor = ggml_new_tensor(context, type, source.dimensions, source.shape.data());
  ggml_set_name(tensor, name.c_str());
  return tensor;
}

void MiniMaxH3Weights::discard(const MiniMaxH3Weight& source) const {
#if defined(_WIN32)
  (void)source;  // The Windows memory manager handles reclaiming file-backed pages.
#else
  // Drop complete pages of this tensor from the mapping (the page cache keeps them for the next read).
  static const auto system_page_size = sysconf(_SC_PAGESIZE);
  if (system_page_size <= 0) throw std::runtime_error("could not query the Safetensors mapping page size");
  const auto page_size = size_t(system_page_size);
  const auto first = reinterpret_cast<uintptr_t>(source.data);
  const auto start = (first + page_size - 1) / page_size * page_size;
  const auto end = (first + source.bytes) / page_size * page_size;
  if (end > start && madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED) != 0)
    throw std::runtime_error("could not release uploaded Safetensors mapping pages");
#endif
}

void MiniMaxH3Weights::discard_piece(const uint8_t* data, size_t bytes) noexcept {
#if defined(_WIN32)
  (void)data, (void)bytes;
#else
  // Both ends round down, so a page that two pieces share is released with the second one. A reader that still needs it
  // faults it back from the page cache.
  static const auto page_size = uintptr_t(sysconf(_SC_PAGESIZE));
  const auto first = reinterpret_cast<uintptr_t>(data);
  const auto start = first / page_size * page_size, end = (first + bytes) / page_size * page_size;
  if (end > start) (void)madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
#endif
}

void MiniMaxH3Weights::upload(ggml_tensor* target, const MiniMaxH3Weight& source, bool discard_converted_pages) const {
  for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
    if (source.shape[dim] != target->ne[dim]) throw std::runtime_error("MiniMax-H3 shape mismatch for " + std::string(target->name));
  }
  if (source.type == target->type) {
    ggml_backend_tensor_set(target, source.data, 0, source.bytes);
    if (release_pages_) discard(source);
    return;
  }
  constexpr size_t kChunk = 1 << 18;
  const size_t count = ggml_nelements(target);
  if (source.type == GGML_TYPE_F32 && target->type == GGML_TYPE_BF16) {
    std::vector<ggml_bf16_t> scratch(kChunk);
    for (size_t offset = 0; offset < count; offset += kChunk) {
      size_t used = std::min(kChunk, count - offset);
      ggml_fp32_to_bf16_row(reinterpret_cast<const float*>(source.data) + offset, scratch.data(), used);
      ggml_backend_tensor_set(target, scratch.data(), offset * sizeof(scratch[0]), used * sizeof(scratch[0]));
    }
  } else if (source.type == GGML_TYPE_BF16 && target->type == GGML_TYPE_F32 && target->buffer &&
             ggml_backend_buffer_is_host(target->buffer)) {
    // Host target: convert in place on all cores. Per-request text streaming on the CPU spent ~6 s here single-threaded.
    const auto* from = reinterpret_cast<const ggml_bf16_t*>(source.data);
    auto* to = static_cast<float*>(target->data);
    parallel_chunks(count, kChunk, [&](size_t offset, size_t used) { ggml_bf16_to_fp32_row(from + offset, to + offset, used); });
  } else if (source.type == GGML_TYPE_BF16 && target->type == GGML_TYPE_F32) {
    std::vector<float> scratch(kChunk);
    for (size_t offset = 0; offset < count; offset += kChunk) {
      size_t used = std::min(kChunk, count - offset);
      ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(source.data) + offset, scratch.data(), used);
      ggml_backend_tensor_set(target, scratch.data(), offset * sizeof(scratch[0]), used * sizeof(scratch[0]));
    }
  } else if (source.type == GGML_TYPE_BF16 && ggml_is_quantized(target->type)) {
    const int64_t width = target->ne[0], rows = ggml_nrows(target), batch = 64;
    const size_t row_bytes = ggml_row_size(target->type, width);
    std::vector<float> floats(batch * width);
    std::vector<uint8_t> packed(batch * row_bytes);
    for (int64_t row = 0; row < rows; row += batch) {
      const int64_t used = std::min(batch, rows - row);
      ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(source.data) + row * width, floats.data(), used * width);
      ggml_quantize_chunk(target->type, floats.data(), packed.data(), 0, used, width, nullptr);
      ggml_backend_tensor_set(target, packed.data(), row * row_bytes, used * row_bytes);
    }
  } else if (target->type == GGML_TYPE_F32 && ggml_get_type_traits(source.type) && ggml_get_type_traits(source.type)->to_float) {
    // F16 and block-quantised packs (Q8_0, Q4_K, ...): the GGML graph computes in F32, so widen block by block.
    // kChunk is a multiple of every block size, so each chunk starts on a block.
    const auto* traits = ggml_get_type_traits(source.type);
    const size_t block = ggml_blck_size(source.type), unit = ggml_type_size(source.type);
    std::vector<float> scratch(kChunk);
    for (size_t offset = 0; offset < count; offset += kChunk) {
      size_t used = std::min(kChunk, count - offset);
      traits->to_float(static_cast<const uint8_t*>(source.data) + offset / block * unit, scratch.data(), used);
      ggml_backend_tensor_set(target, scratch.data(), offset * sizeof(float), used * sizeof(float));
    }
  } else {
    throw std::runtime_error("unsupported MiniMax-H3 dtype conversion " + std::string(target->name));
  }
  if (discard_converted_pages) discard(source);
}

void MiniMaxH3Weights::Free::operator()(uint8_t* data) const {
#if defined(_WIN32)
  _aligned_free(data);
#else
  std::free(data);
#endif
}

const uint8_t* MiniMaxH3Weights::local(const MiniMaxH3Weight& source) const {
#if defined(_WIN32)
  // File-backed weights let the Windows memory manager reclaim pages between layers.
  if (mapped_ && reinterpret_cast<uintptr_t>(source.data) % alignof(float) == 0) return source.data;
#endif
  auto& copy = local_[source.data];
  if (!copy) {
    constexpr size_t kHugePage = size_t(2) << 20;
    const size_t alignment = source.bytes >= kHugePage ? kHugePage : 64;
    const size_t bytes = (source.bytes + alignment - 1) / alignment * alignment;
#if defined(_WIN32)
    copy.reset(static_cast<uint8_t*>(_aligned_malloc(bytes, alignment)));
#else
    copy.reset(static_cast<uint8_t*>(std::aligned_alloc(alignment, bytes)));
#endif
    if (!copy) throw std::runtime_error("could not allocate MiniMax-H3 host weights");
#if defined(__linux__) && !defined(__ANDROID__)  // Bionic has no getcpu(); phones have one memory node
    unsigned cpu = 0, node = 0;
    if (alignment == kHugePage && getcpu(&cpu, &node) == 0 && node < 64) {
      // Best effort, before first touch: huge pages cut TLB misses on the weight stream, and an explicit preferred
      // node pins placement and opts the range out of automatic NUMA balancing (it only scans default-policy memory).
      madvise(copy.get(), bytes, MADV_HUGEPAGE);
      const unsigned long mask = 1UL << node;
      syscall(SYS_mbind, copy.get(), bytes, kPreferredNode, &mask, sizeof(mask) * 8, 0);
    }
#endif
    std::memcpy(copy.get(), source.data, source.bytes);
    if (mapped_) discard(source);  // RSS keeps one copy of the tensor, not the file pages too
  }
  return copy.get();
}

}  // namespace vc::media
