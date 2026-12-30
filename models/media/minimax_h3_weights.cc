#include "minimax_h3_weights.h"

#include "json_lite.h"
#include "nvml_memory.h"
#include "packed_weights.h"
#include "registered_memory.h"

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
#include <sys/sysinfo.h>
#include <sys/uio.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace vc::media {
namespace {

constexpr size_t kPackedSource = kPackedValues * sizeof(uint16_t);  // bytes that become kPackedBytes

// Runs work(offset, count) over [0, total) in chunks on every CPU this process may use, or on at most `limit` of them.
template <class Work>
void parallel_chunks(size_t total, size_t chunk, const Work& work, size_t limit = std::numeric_limits<size_t>::max()) {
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
  try {
    for (size_t i = 1; i < std::min({cpus, chunks, limit}); ++i) threads.emplace_back(run);
  } catch (const std::system_error&) {  // no more threads: the ones that run do the rest
  }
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

// A mapped weight file that stays open, so parts of it can also be read into other memory.
struct Shard {
  explicit Shard(const std::filesystem::path& file_path, bool share = false) : path(file_path) {
#if defined(_WIN32)
    (void)share;  // nothing page-locks this mapping on Windows
    file = vc::win::Handle(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL, nullptr));
    LARGE_INTEGER bytes;
    if (!file || !GetFileSizeEx(file.get(), &bytes) || bytes.QuadPart < 8)
      throw std::runtime_error("could not open MiniMax-H3 shard " + path.string());
    size = size_t(bytes.QuadPart);
    const vc::win::Handle map(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
    const void* mapped = map ? MapViewOfFile(map.get(), FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!mapped) throw std::runtime_error("could not map MiniMax-H3 shard " + path.string());
#else
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("could not open MiniMax-H3 shard " + path.string());
    struct stat info{};
    if (fstat(fd, &info) != 0 || info.st_size < 8 || !S_ISREG(info.st_mode)) {
      close(fd);
      throw std::runtime_error("invalid MiniMax-H3 shard size " + path.string());
    }
    size = size_t(info.st_size);
    void* mapped = share ? mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    shared = mapped != MAP_FAILED;
    if (!shared) mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
      close(fd);
      throw std::runtime_error("could not map MiniMax-H3 shard " + path.string());
    }
#endif
    data = static_cast<const uint8_t*>(mapped);
  }

  ~Shard() {
#if defined(_WIN32)
    UnmapViewOfFile(data);
#else
    munmap(const_cast<uint8_t*>(data), size);
    close(fd);
#endif
  }
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;

  // A read, not a copy from the mapping: mapped source pages would count in RSS beside the copy. Any thread may call it.
  bool read(size_t offset, uint8_t* destination, size_t bytes) const {
    while (bytes) {
#if defined(_WIN32)
      OVERLAPPED position{};
      position.Offset = static_cast<DWORD>(offset);
      position.OffsetHigh = static_cast<DWORD>(uint64_t(offset) >> 32);
      DWORD got = 0;
      if (!ReadFile(file.get(), destination, static_cast<DWORD>(std::min(bytes, size_t(1) << 30)), &got, &position) || got == 0)
        return false;
#else
      const ssize_t got = pread(fd, destination, std::min(bytes, size_t(1) << 30), off_t(offset));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) return false;
#endif
      offset += size_t(got), destination += got, bytes -= size_t(got);
    }
    return true;
  }

  // Whether a byte of the file is in the page cache. True where the system does not say.
  bool cached(size_t offset) const {
#if defined(__linux__) && !defined(__ANDROID__)  // Bionic has preadv2 only from Android 13 on
    char byte;
    const iovec part{&byte, 1};
    return preadv2(fd, &part, 1, off_t(offset), RWF_NOWAIT) >= 0 || errno != EAGAIN;
#else
    (void)offset;
    return true;
#endif
  }

  std::filesystem::path path;
  const uint8_t* data = nullptr;
  size_t size = 0;
  bool shared = false;
#if defined(_WIN32)
  vc::win::Handle file{nullptr};
#else
  int fd = -1;
#endif
};

}  // namespace

namespace {

// The records of a GGUF with tensor names GGML cannot hold (GGML_MAX_NAME bytes or more: transformers' umT5 names in the
// Wan2.2 FP32 and BF16 encoder files). Empty for every other file, which gguf_init_from_file reads.
std::map<std::string, GgufRecord, std::less<>> long_named_records(const std::filesystem::path& path) {
  std::map<std::string, GgufRecord, std::less<>> records;
  std::ifstream in(path, std::ios::binary);
  std::error_code error;
  const uint64_t size = std::filesystem::file_size(path, error);
  if (!in || error) return {};
  const auto fail = [&] { in.setstate(std::ios::failbit); };
  const auto number = [&](int bytes) {  // little-endian, as GGUF is
    uint64_t value = 0;
    in.read(reinterpret_cast<char*>(&value), bytes);
    return value;
  };
  const auto name = [&] {
    const auto length = number(8);
    if (!in || length > 65535) return fail(), std::string();
    std::string text(size_t(length), '\0');
    in.read(text.data(), std::streamsize(length));
    return text;
  };
  const auto skip = [&](uint64_t bytes) {
    if (bytes > size) return fail();
    in.seekg(std::streamoff(bytes), std::ios::cur);
  };
  constexpr uint64_t kWidth[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types; 8 string, 9 array
  const auto skip_value = [&](uint64_t type) {
    if (type == 8) return skip(number(8));
    if (type < 13 && kWidth[type]) return skip(kWidth[type]);
    const auto item = number(4), count = number(8);
    if (type != 9 || count > size) return fail();
    if (item < 13 && kWidth[item]) return skip(count * kWidth[item]);
    if (item != 8) return fail();
    for (uint64_t i = 0; i < count && in; ++i) skip(number(8));
  };
  char magic[4] = {};
  in.read(magic, 4);
  const auto version = number(4), tensors = number(8), keys = number(8);
  if (!in || std::memcmp(magic, "GGUF", 4) || version < 2 || version > 3 || tensors > size || keys > size) return {};
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < keys && in; ++i) {
    const auto key = name();
    const auto type = number(4);
    if (key == "general.alignment" && type == 4) alignment = number(4);
    else skip_value(type);
  }
  bool long_name = false;
  for (uint64_t i = 0; i < tensors && in; ++i) {
    const auto tensor = name();
    const auto dimensions = number(4);
    if (dimensions < 1 || dimensions > GGML_MAX_DIMS) return {};
    GgufRecord record{};
    record.shape.fill(1);
    uint64_t elements = 1;
    for (uint64_t d = 0; d < dimensions; ++d) {
      const auto extent = number(8);
      if (!extent || elements > size * 64 / extent) return {};
      elements *= extent;
      record.shape[d] = int64_t(extent);
      if (extent > 1) record.dimensions = int(d) + 1;
    }
    record.dimensions = std::max(record.dimensions, 1);
    const auto type = number(4);
    if (type >= GGML_TYPE_COUNT) return {};
    record.type = ggml_type(type);
    if (!ggml_type_size(record.type) || record.shape[0] % ggml_blck_size(record.type)) return {};
    record.bytes = ggml_row_size(record.type, record.shape[0]) * size_t(elements / uint64_t(record.shape[0]));
    record.offset = number(8);
    long_name |= tensor.size() >= GGML_MAX_NAME;
    if (!records.emplace(tensor, record).second) return {};
  }
  if (!in || !long_name || !alignment) return {};
  const uint64_t start = (uint64_t(in.tellg()) + alignment - 1) / alignment * alignment;
  for (auto& [tensor, record] : records) {
    if (start > size || record.offset > size - start || record.bytes > size - start - record.offset)
      throw std::runtime_error("GGUF tensor exceeds the file: " + tensor);
    record.offset += start;
  }
  return records;
}

}  // namespace

std::map<std::string, GgufRecord, std::less<>> read_gguf_records(const std::filesystem::path& path) {
  if (auto records = long_named_records(path); !records.empty()) return records;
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
  bool share = false;  // set before read()
  bool shared() const {
    return std::all_of(shards_.begin(), shards_.end(), [](const auto& shard) { return shard->shared; });
  }

  void read(const std::filesystem::path& path) {
    if (path.extension() == ".gguf") {
      const auto records = read_gguf_records(path);
      auto shard = std::make_unique<Shard>(path, share);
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

  // Moves the selected tensors into page-locked memory. Several threads read, because one cannot keep up with a fast disk
  // or the page cache.
  void pin(ggml_backend_buffer_type_t type, const std::function<bool(std::string_view)>& selected, bool huge_pages = true,
           bool narrow = false, const std::function<bool(std::string_view)>& pack = {}, size_t limit = SIZE_MAX) {
    struct Part {
      const Shard* shard;
      size_t offset, target, bytes;
      bool narrow, pack;
      const std::string* name;
    };
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    struct Place {
      MiniMaxH3Weight* weight;
      MiniMaxH3Weight form;  // its data does not count
      size_t offset;
    };
    std::vector<Place> places;
    std::vector<Part> parts;
    size_t total = 0;
    for (auto& [name, weight] : tensors) {
      if (selected && !selected(name)) continue;
      const auto* shard = shard_of(weight.data);
      const size_t offset = size_t(weight.data - shard->data);
      const bool halve = narrow && weight.type == GGML_TYPE_F32;
      const auto form = pack && pack(name) ? packed(weight) : weight;
      const bool packs = form.type != weight.type;
      const size_t part = size_t(halve || packs ? 8 : 64) << 20;  // a changed part passes through a buffer of its own
      for (size_t done = 0; done < weight.bytes; done += part)
        parts.push_back({shard, offset + done, total + (packs ? done / kPackedSource * kPackedBytes : done / (halve ? 2 : 1)),
                         std::min(part, weight.bytes - done), halve, packs, &name});
      places.push_back({&weight, form, total});
      total += GGML_PAD(form.bytes / (halve ? 2 : 1), alignment);
    }
    if (places.empty()) return;
    if (total > limit) throw CannotPageLock("out of memory: page-locking " + std::to_string(total >> 20) + " MiB would leave too little main memory");
    const auto fill = [&](void* base) {
      std::atomic<bool> good{true};
      std::atomic<const std::string*> inexact{nullptr}, large{nullptr};
      parallel_chunks(parts.size(), 1, [&](size_t index, size_t) {
        const auto& part = parts[index];
        auto* target = static_cast<uint8_t*>(base) + part.target;
        if (!good || inexact || large) return;
        if (part.pack) {
          const auto result = read_packed(*part.shard, part.offset, target, 0, part.bytes / kPackedSource * kPackedBytes);
          if (result == Packing::unread) good = false;
          if (result == Packing::too_large) large = part.name;
          return;
        }
        if (!part.narrow) {
          if (!part.shard->read(part.offset, target, part.bytes)) good = false;
          return;
        }
        std::vector<uint32_t> bits(part.bytes / sizeof(uint32_t));
        if (!part.shard->read(part.offset, reinterpret_cast<uint8_t*>(bits.data()), part.bytes)) {
          good = false;
          return;
        }
        auto* to = reinterpret_cast<uint16_t*>(target);
        uint32_t low = 0;
        for (size_t i = 0; i < bits.size(); ++i) low |= bits[i], to[i] = uint16_t(bits[i] >> 16);
        if (low & 0xffffu) inexact = part.name;
      }, 8);
      if (!good) throw std::runtime_error("could not read MiniMax-H3 weights of " + shards_.front()->path.string());
      if (const auto* name = large.load()) throw CannotPack(*name + " has a value of 8192 or more");
      if (const auto* name = inexact.load())
        throw std::runtime_error("streamed F32 weight " + *name + " of " + shards_.front()->path.string() +
                                 " is not exactly representable in BF16; use a BF16 transformer GGUF or a device that "
                                 "holds the whole transformer");
    };
    // NVIDIA's allocator of page-locked memory clears it on one thread first. Locking memory that has its contents is faster.
    arena_.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto* arena = ggml_new_tensor_1d(arena_.get(), GGML_TYPE_I8, int64_t(total));
    registered_ = RegisteredMemory::create(arena_.get(), ggml_backend_buft_get_device(type));
    if (registered_) {
#if defined(__linux__)
      // It asks for huge pages. With most of the memory holding file pages the kernel would have to clear room for each of
      // them, at a tenth of the speed.
      struct sysinfo memory{};
      if (!huge_pages || (sysinfo(&memory) == 0 && uint64_t(memory.freeram) * memory.mem_unit < total + total / 4))
        madvise(arena->data, total, MADV_NOHUGEPAGE);
#endif
      fill(arena->data);
      if (!registered_->lock()) registered_.reset();
    }
    auto* base = static_cast<uint8_t*>(arena->data);
    if (!registered_) {
      pinned_.reset(ggml_backend_buft_alloc_buffer(type, total));
      if (!pinned_ || ggml_backend_buffer_get_type(pinned_.get()) != type) {
        // CUDA cannot start on an almost full GPU, so page-locking fails too and only the driver's library knows what is free.
        ggml_backend_dev_props gpu;
        ggml_backend_dev_get_props(ggml_backend_buft_get_device(type), &gpu);
        const size_t free = std::min(gpu.memory_total ? gpu.memory_free : SIZE_MAX, nvml_free_memory(gpu.device_id));
        throw CannotPageLock("out of memory: could not page-lock " + std::to_string(total >> 20) + " MiB of main memory" +
                             (free == SIZE_MAX ? "" : std::string("; ") + gpu.description + " has " + std::to_string(free >> 20) + " MiB free"));
      }
      base = static_cast<uint8_t*>(ggml_backend_buffer_get_base(pinned_.get()));
      fill(base);
    }
    unpinned_.clear();
    for (const auto& [weight, form, offset] : places) {
      unpinned_.emplace_back(weight, *weight);
      *weight = form;
      weight->data = base + offset;
      if (narrow && weight->type == GGML_TYPE_F32) weight->type = GGML_TYPE_BF16, weight->bytes /= 2;
    }
  }

  void unpin() {
    for (const auto& [weight, original] : unpinned_) *weight = original;
    unpinned_.clear();
    registered_.reset();
    pinned_.reset();
  }

  bool mapped(const MiniMaxH3Weight& weight) const { return shard_of(weight.data) != nullptr; }

  // Bytes `begin` and on of the packed form of the BF16 values at `offset` of the file.
  static Packing read_packed(const Shard& shard, size_t offset, uint8_t* to, size_t begin, size_t bytes) {
    constexpr size_t kGroups = 128;  // 64 KiB, which stay in the CPU's cache
    std::array<uint16_t, kGroups * kPackedValues> values;
    std::array<uint8_t, kPackedBytes> part;
    while (bytes) {
      const size_t group = begin / kPackedBytes, skip = begin % kPackedBytes;
      const size_t groups = std::min(kGroups, (skip + bytes + kPackedBytes - 1) / kPackedBytes);
      if (!shard.read(offset + group * kPackedSource, reinterpret_cast<uint8_t*>(values.data()), groups * kPackedSource)) return Packing::unread;
      for (size_t i = 0; i < groups; ++i) {
        const std::span<const uint16_t, kPackedValues> from(values.data() + i * kPackedValues, kPackedValues);
        const size_t first = i ? 0 : skip, count = std::min(kPackedBytes - first, bytes);
        const bool whole = count == kPackedBytes;
        if (!pack_bf16(from, std::span<uint8_t, kPackedBytes>(whole ? to : part.data(), kPackedBytes))) return Packing::too_large;
        if (!whole) std::memcpy(to, part.data() + first, count);
        to += count, begin += count, bytes -= count;
      }
    }
    return Packing::done;
  }

  Packing read_packed(const MiniMaxH3Weight& weight, uint8_t* to, size_t begin, size_t bytes) const {
    const auto* shard = shard_of(weight.data);
    return shard ? read_packed(*shard, size_t(weight.data - shard->data), to, begin, bytes) : Packing::unread;
  }

  void read_piece(const uint8_t* source, uint8_t* to, size_t bytes) const {
    const auto* shard = shard_of(source);
    if (!shard || !shard->read(size_t(source - shard->data), to, bytes)) std::memcpy(to, source, bytes);
  }

  // Whether a tensor is in the page cache, judged by three of its bytes. True where the system does not say.
  bool cached(const MiniMaxH3Weight& weight) const {
    const auto* shard = shard_of(weight.data);
    if (!shard) return true;  // page-locked
    const size_t offset = size_t(weight.data - shard->data);
    return shard->cached(offset) && shard->cached(offset + weight.bytes / 2) && shard->cached(offset + weight.bytes - 1);
  }

  // Brings a mapped tensor into the page cache with large reads. Faults of the mapping read 4 KiB at a time once the kernel
  // has given up reading ahead, which happens when the memory is too small for the whole model.
  void read_ahead(const MiniMaxH3Weight& weight) const {
    if (cached(weight)) return;
    const auto* shard = shard_of(weight.data);
    const size_t offset = size_t(weight.data - shard->data);
    constexpr size_t kPart = size_t(16) << 20, kReaders = 4;
    const std::unique_ptr<uint8_t[]> unused(new uint8_t[std::min(kReaders * kPart, weight.bytes)]);
    parallel_chunks(kReaders, 1, [&](size_t reader, size_t) {
      for (size_t begin = reader * kPart; begin < weight.bytes; begin += kReaders * kPart)
        shard->read(offset + begin, unused.get() + reader * kPart, std::min(kPart, weight.bytes - begin));
    });  // an error shows when the tensor is used
  }

  std::map<std::string, MiniMaxH3Weight, std::less<>> tensors;

 private:
  const Shard* shard_of(const uint8_t* data) const {
    for (const auto& shard : shards_)
      if (data >= shard->data && data < shard->data + shard->size) return shard.get();
    return nullptr;
  }

  void add_shard(const std::filesystem::path& path) {
    auto shard = std::make_unique<Shard>(path, share);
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
  std::vector<std::pair<MiniMaxH3Weight*, MiniMaxH3Weight>> unpinned_;  // what pin() changed, as it was
  // Page-locked weights: registered_, or pinned_ where the system cannot lock existing memory.
  std::unique_ptr<ggml_context, decltype(&ggml_free)> arena_{nullptr, ggml_free};
  std::unique_ptr<RegisteredMemory> registered_;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> pinned_{nullptr, ggml_backend_buffer_free};
};

namespace {

#if defined(__linux__)
constexpr int kPreferredNode = 1;  // MPOL_PREFERRED from <linux/mempolicy.h>, without a libnuma dependency
#endif

}  // namespace

MiniMaxH3Weights::MiniMaxH3Weights(const std::filesystem::path& path, bool release_pages, ggml_backend_buffer_type_t pinned_host,
                                 const std::function<bool(std::string_view)>& pinned, bool shared)
    : mapping_(std::make_unique<Mapping>()), release_pages_(release_pages), mapped_(!pinned_host) {
  mapping_->share = shared;
  mapping_->read(path);
  if (pinned_host) mapping_->pin(pinned_host, pinned);
}
void MiniMaxH3Weights::pin(ggml_backend_buffer_type_t pinned_host, const std::function<bool(std::string_view)>& selected,
                           bool huge_pages, bool narrow, const std::function<bool(std::string_view)>& pack, size_t limit) {
  mapping_->pin(pinned_host, selected, huge_pages, narrow, pack, limit);
}
void MiniMaxH3Weights::unpin() { mapping_->unpin(); }
bool MiniMaxH3Weights::shared() const { return mapping_->shared(); }
MiniMaxH3Weight MiniMaxH3Weights::packed(const MiniMaxH3Weight& source) {
  auto result = source;
  if (source.type != GGML_TYPE_BF16 || source.dimensions != 2 || source.shape[1] < 2 || source.shape[0] % kPackedValues) return result;
  result.type = GGML_TYPE_I8;
  result.shape[0] = source.shape[0] / kPackedValues * kPackedBytes;
  result.bytes = source.bytes / kPackedSource * kPackedBytes;
  return result;
}
std::function<void(uint8_t*, const uint8_t*, size_t)> MiniMaxH3Weights::packer(std::span<const MiniMaxH3Weight* const> sources,
                                                                              std::atomic<Packing>& result) const {
  return [this, sources = std::vector(sources.begin(), sources.end()), &result](uint8_t* to, const uint8_t* source, size_t bytes) {
    for (const auto* weight : sources) {
      if (source < weight->data || source >= weight->data + weight->bytes) continue;
      if (packed(*weight).type == weight->type) mapping_->read_piece(source, to, bytes);
      else if (const auto part = mapping_->read_packed(*weight, to, size_t(source - weight->data), bytes); part != Packing::done) result = part;
      return;
    }
    result = Packing::unread;
  };
}
bool MiniMaxH3Weights::mapped(const MiniMaxH3Weight& source) const { return mapping_->mapped(source); }
MiniMaxH3Weights::~MiniMaxH3Weights() = default;

bool MiniMaxH3Weights::contains(std::string_view name) const { return mapping_->tensors.count(name) != 0; }

const MiniMaxH3Weight& MiniMaxH3Weights::at(std::string_view name) const {
  auto found = mapping_->tensors.find(name);
  if (found == mapping_->tensors.end()) throw std::runtime_error("missing MiniMax-H3 tensor " + std::string(name));
  return found->second;
}

ggml_backend_buffer_t MiniMaxH3Weights::place(std::span<const std::pair<std::string, ggml_tensor*>> tensors) const {
  if (tensors.empty()) return nullptr;
  std::vector<const MiniMaxH3Weight*> sources;
  for (const auto& [name, tensor] : tensors) {
    sources.push_back(&at(name));
    if (tensor->type != sources.back()->type || ggml_nbytes(tensor) != sources.back()->bytes)
      throw std::runtime_error("MiniMax-H3 tensor differs from its file: " + name);
  }
  const uint8_t* first = sources.front()->data;
  const uint8_t* last = first;
  for (const auto* source : sources) first = std::min(first, source->data), last = std::max(last, source->data + source->bytes);
  auto* buffer = ggml_backend_cpu_buffer_from_ptr(const_cast<uint8_t*>(first), size_t(last - first));
  if (!buffer) throw std::runtime_error("could not address mapped MiniMax-H3 weights");
  ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (size_t i = 0; i < sources.size(); ++i)
    ggml_backend_tensor_alloc(buffer, tensors[i].second, const_cast<uint8_t*>(sources[i]->data));
  parallel_chunks(sources.size(), 1, [&](size_t index, size_t) { populate(*sources[index]); }, 8);
  return buffer;
}

ggml_tensor* MiniMaxH3Weights::tensor(ggml_context* context, const std::string& name, ggml_type type) const {
  const auto& source = at(name);
  auto* tensor = ggml_new_tensor(context, type, source.dimensions, source.shape.data());
  ggml_set_name(tensor, name.c_str());
  return tensor;
}

void MiniMaxH3Weights::populate(const MiniMaxH3Weight& source) const noexcept {
  // One read in each page. Not MADV_POPULATE_READ: it holds the address space's lock across its range, and the first
  // request, which allocates meanwhile, took 3 s longer. A fault holds it for a microsecond.
  const volatile uint8_t* bytes = source.data;
  for (size_t at = 0; at < source.bytes; at += 4096) (void)bytes[at];
  if (source.bytes) (void)bytes[source.bytes - 1];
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

std::function<void(uint8_t*, const uint8_t*, size_t)> MiniMaxH3Weights::reader(std::span<const MiniMaxH3Weight* const> sources) const {
  if (!std::ranges::all_of(sources, [&](const auto* source) { return mapping_->cached(*source); })) return {};
  return [this](uint8_t* to, const uint8_t* source, size_t bytes) { mapping_->read_piece(source, to, bytes); };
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

void MiniMaxH3Weights::read_ahead(const MiniMaxH3Weight& source) const { mapping_->read_ahead(source); }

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
