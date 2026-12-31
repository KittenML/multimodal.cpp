#include "pack_file.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mm_cohere_asr {
namespace {

// One read call moves at most 1 GiB; macOS rejects larger pread counts.
constexpr size_t kReadLimit = size_t{1} << 30;
// The upload streams the file through kSlots pinned host slots of kSlotBytes that kReaders threads fill: storage and
// the page cache both serve several reads at once faster than one, and the device copies each slot while the
// readers fill the next ones.
constexpr int kReaders = 8;
constexpr int kSlots = 8;
constexpr size_t kSlotBytes = size_t{4} << 20;
// The mapped file is prefetched by kReaders threads in pieces of this size, a whole number of pages on every system.
constexpr size_t kPrefetchBytes = size_t{1} << 20;

using BufferPtr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

[[noreturn]] void fail(const char* message) { throw std::runtime_error(message); }

// Sends the part of each tensor that lies in the file range [at, at + bytes), whose bytes are at data, and returns
// the index of the first tensor not yet complete.
template <typename Send>
size_t send_range(std::span<const PackTensor> tensors, size_t first, uint64_t at, size_t bytes, const uint8_t* data,
                  Send&& send) {
  for (size_t i = first; i < tensors.size() && tensors[i].offset < at + bytes; ++i) {
    const auto& [tensor, offset] = tensors[i];
    const uint64_t end = offset + ggml_nbytes(tensor);
    const uint64_t from = std::max(at, offset);
    const uint64_t to = std::min(at + bytes, end);
    if (from < to) send(tensor, data + (from - at), static_cast<size_t>(from - offset), static_cast<size_t>(to - from));
    // Tensors are sorted and disjoint, so once one ends in this range every earlier one has too.
    if (end <= at + bytes) first = i + 1;
  }
  return first;
}

// Reads the file range [begin, end) in kSlotBytes chunks on kReaders threads, chunk i into slot i % kSlots. The
// caller releases chunks in order once their slots are free and waits for them in the same order.
class SlotReaders {
 public:
  SlotReaders(const PackFile& pack, uint8_t* slots, uint64_t begin, uint64_t end)
      : pack_(pack), slots_(slots), begin_(begin), end_(end), state_((end - begin + kSlotBytes - 1) / kSlotBytes) {
    try {
      for (int i = 0; i < kReaders; ++i) threads_.emplace_back([this] { run(); });
    } catch (...) {
      stop();  // a thread failed to start: join the ones that did before giving up
      throw;
    }
  }
  ~SlotReaders() { stop(); }
  SlotReaders(const SlotReaders&) = delete;
  SlotReaders& operator=(const SlotReaders&) = delete;

  size_t count() const { return state_.size(); }
  uint64_t offset(size_t chunk) const { return begin_ + chunk * kSlotBytes; }
  size_t bytes(size_t chunk) const { return static_cast<size_t>(std::min<uint64_t>(kSlotBytes, end_ - offset(chunk))); }
  uint8_t* slot(size_t chunk) const { return slots_ + chunk % kSlots * kSlotBytes; }

  void release(size_t chunk) {
    {
      std::lock_guard lock(mutex_);
      queue_.push_back(chunk);
    }
    wake_readers_.notify_one();
  }
  // Waits for the chunk and returns whether the file held all of it.
  bool wait(size_t chunk) {
    std::unique_lock lock(mutex_);
    read_.wait(lock, [&] { return state_[chunk] != State::kPending; });
    return state_[chunk] == State::kRead;
  }

 private:
  enum class State : uint8_t { kPending, kRead, kShort };

  void stop() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_readers_.notify_all();
    for (auto& thread : threads_) thread.join();
  }

  void run() {
    for (;;) {
      size_t chunk = 0;
      {
        std::unique_lock lock(mutex_);
        wake_readers_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        chunk = queue_.front();
        queue_.pop_front();
      }
      const bool whole = pack_.read(offset(chunk), slot(chunk), bytes(chunk)) == bytes(chunk);
      {
        std::lock_guard lock(mutex_);
        state_[chunk] = whole ? State::kRead : State::kShort;
      }
      read_.notify_all();
    }
  }

  const PackFile& pack_;
  uint8_t* slots_;
  uint64_t begin_, end_;
  std::mutex mutex_;
  std::condition_variable wake_readers_, read_;
  std::deque<size_t> queue_;
  std::vector<State> state_;
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

// Runs work on kReaders threads, this one included, and returns when all have finished. A thread that cannot start
// is left out and the others take its share, so work must take its pieces from a shared counter.
template <typename Work>
void run_parallel(Work&& work) {
  std::vector<std::thread> threads;
  struct JoinAll {
    std::vector<std::thread>& threads;
    ~JoinAll() {
      for (auto& thread : threads) thread.join();
    }
  } join_all{threads};
  try {
    for (int i = 1; i < kReaders; ++i) threads.emplace_back(work);
  } catch (const std::system_error&) {
  }
  work();
}

// Copies each tensor's bytes from the pack into the memory it already has. Host memory is filled by kReaders threads
// that read pieces of up to kSlotBytes straight from the file. Other memory is set one piece after another from a host
// slot. Both read the file, not the mapping, so the copied bytes do not also stay resident as mapped pages.
void copy_tensors(const PackFile& pack, std::span<const PackTensor> tensors) {
  struct Piece {
    const PackTensor* entry;
    size_t from, bytes;
  };
  std::vector<Piece> pieces;
  std::vector<uint8_t> slot;
  for (const auto& entry : tensors) {
    const size_t size = ggml_nbytes(entry.tensor);
    const bool host = ggml_backend_buffer_is_host(entry.tensor->buffer);
    for (size_t from = 0; from < size; from += kSlotBytes) {
      const size_t bytes = std::min(kSlotBytes, size - from);
      if (host) {
        pieces.push_back({&entry, from, bytes});
        continue;
      }
      slot.resize(kSlotBytes);
      if (pack.read(entry.offset + from, slot.data(), bytes) != bytes) fail("Cohere GGUF payload is truncated");
      ggml_backend_tensor_set(entry.tensor, slot.data(), from, bytes);
    }
  }
  std::atomic<size_t> next{0};
  std::atomic<bool> truncated{false};
  run_parallel([&] {
    for (size_t i = next++; i < pieces.size() && !truncated; i = next++) {
      const auto& [entry, from, bytes] = pieces[i];
      if (pack.read(entry->offset + from, static_cast<uint8_t*>(entry->tensor->data) + from, bytes) != bytes) {
        truncated = true;
      }
    }
  });
  if (truncated) fail("Cohere GGUF payload is truncated");
}

void stream_to_device(const PackFile& pack, std::span<const PackTensor> tensors, ggml_backend_t backend,
                      const ggml_backend_dev_props& props) {
  const uint64_t begin = tensors.front().offset;
  const uint64_t end = tensors.back().offset + ggml_nbytes(tensors.back().tensor);
  auto* device = ggml_backend_get_device(backend);
  auto* pinned = props.caps.host_buffer ? ggml_backend_dev_host_buffer_type(device) : nullptr;
  std::array<ggml_backend_event_t, kSlots> events{};
  struct FreeEvents {
    std::array<ggml_backend_event_t, kSlots>& events;
    ~FreeEvents() {
      for (auto* event : events) {
        if (event) ggml_backend_event_free(event);
      }
    }
  } free_events{events};
  BufferPtr slots(nullptr, ggml_backend_buffer_free);
  if (pinned && props.caps.async && props.caps.events) {
    slots.reset(ggml_backend_buft_alloc_buffer(pinned, kSlots * kSlotBytes));
    for (auto& event : events) {
      event = slots ? ggml_backend_event_new(device) : nullptr;
      if (!event) slots.reset();
    }
  }
  size_t first = 0;
  if (!slots) {
    // No pinned memory or events: one pageable slot and blocking copies.
    std::vector<uint8_t> slot(kSlotBytes);
    for (uint64_t at = begin; at < end; at += kSlotBytes) {
      const auto bytes = static_cast<size_t>(std::min<uint64_t>(kSlotBytes, end - at));
      if (pack.read(at, slot.data(), bytes) != bytes) fail("Cohere GGUF payload is truncated");
      first = send_range(tensors, first, at, bytes, slot.data(), [](ggml_tensor* tensor, const uint8_t* data,
                                                                     size_t offset, size_t size) {
        ggml_backend_tensor_set(tensor, data, offset, size);
      });
    }
    return;
  }
  SlotReaders readers(pack, static_cast<uint8_t*>(ggml_backend_buffer_get_base(slots.get())), begin, end);
  size_t released = 0;
  for (size_t chunk = 0; chunk < readers.count(); ++chunk) {
    // A slot is refilled only after the copy that last read it has finished.
    for (; released < readers.count() && released < chunk + kSlots; ++released) {
      if (released >= kSlots) ggml_backend_event_synchronize(events[released % kSlots]);
      readers.release(released);
    }
    if (!readers.wait(chunk)) {
      ggml_backend_synchronize(backend);
      fail("Cohere GGUF payload is truncated");
    }
    first = send_range(tensors, first, readers.offset(chunk), readers.bytes(chunk), readers.slot(chunk),
                       [&](ggml_tensor* tensor, const uint8_t* source, size_t offset, size_t size) {
                         ggml_backend_tensor_set_async(backend, tensor, source, offset, size);
                       });
    ggml_backend_event_record(events[chunk % kSlots], backend);
  }
  ggml_backend_synchronize(backend);
}

}  // namespace

PackFile::PackFile(const std::filesystem::path& path, bool map) {
#ifdef _WIN32
  const HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  LARGE_INTEGER length{};
  if (handle == INVALID_HANDLE_VALUE) fail("cannot open Cohere GGUF");
  file_ = reinterpret_cast<intptr_t>(handle);
  if (!GetFileSizeEx(handle, &length) || length.QuadPart <= 0) {
    CloseHandle(handle);
    fail("cannot open Cohere GGUF");
  }
  size_ = static_cast<uint64_t>(length.QuadPart);
  (void)map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat status {};
  if (fd < 0) fail("cannot open Cohere GGUF");
  file_ = fd;
  if (::fstat(fd, &status) != 0 || status.st_size <= 0) {
    ::close(fd);
    fail("cannot open Cohere GGUF");
  }
  size_ = static_cast<uint64_t>(status.st_size);
  // A failed mapping is not an error: every device can still be filled through read.
  void* mapping = map ? ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
  if (mapping != MAP_FAILED) mapped_ = static_cast<const uint8_t*>(mapping);
#endif
}

PackFile::~PackFile() {
  stop_ = true;
  for (auto& thread : prefetchers_) thread.join();
#ifdef _WIN32
  CloseHandle(reinterpret_cast<HANDLE>(file_));
#else
  if (mapped_) ::munmap(const_cast<uint8_t*>(mapped_), size_);
  ::close(static_cast<int>(file_));
#endif
}

size_t PackFile::read(uint64_t offset, void* output, size_t length) const {
  auto* out = static_cast<uint8_t*>(output);
  size_t done = 0;
  while (done < length && offset + done < size_) {
    const size_t want = std::min(length - done, kReadLimit);
#ifdef _WIN32
    OVERLAPPED at{};
    const uint64_t position = offset + done;
    at.Offset = static_cast<DWORD>(position);
    at.OffsetHigh = static_cast<DWORD>(position >> 32);
    DWORD got = 0;
    if (!ReadFile(reinterpret_cast<HANDLE>(file_), out + done, static_cast<DWORD>(want), &got, &at) || got == 0) break;
#else
    const auto got = ::pread(static_cast<int>(file_), out + done, want, static_cast<off_t>(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
#endif
    done += static_cast<size_t>(got);
  }
  return done;
}

void PackFile::prefetch(std::vector<std::pair<uint64_t, uint64_t>> ranges) {
#ifndef _WIN32
  if (!mapped_ || !prefetchers_.empty()) return;
  const auto page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
  // Pieces of at most kPrefetchBytes that start on a page, in file order.
  auto pieces = std::make_shared<std::vector<std::pair<uint64_t, size_t>>>();
  for (auto [begin, end] : ranges) {
    end = std::min(end, size_);
    for (uint64_t at = begin / page * page; at < end; at += kPrefetchBytes) {
      pieces->emplace_back(at, static_cast<size_t>(std::min<uint64_t>(kPrefetchBytes, end - at)));
    }
  }
  auto next = std::make_shared<std::atomic<size_t>>(0);
  const auto prefetch_pieces = [this, pieces, next, page] {
    std::vector<uint8_t> scratch;  // only where the kernel cannot map the pages itself
#ifdef __APPLE__
    std::vector<char> resident(kPrefetchBytes / page);
#else
    std::vector<unsigned char> resident(kPrefetchBytes / page);
#endif
    for (size_t i = (*next)++; i < pieces->size() && !stop_; i = (*next)++) {
      const auto [at, bytes] = (*pieces)[i];
      auto* chunk = const_cast<uint8_t*>(mapped_) + at;
#ifdef MADV_POPULATE_READ
      // Mapping the pages as well as reading them spares the first transcription a page fault per page.
      ++populating_;
      const bool mapped = !released_ && ::madvise(chunk, bytes, MADV_POPULATE_READ) == 0;
      --populating_;
      if (mapped) continue;
#endif
      const size_t count = (bytes + page - 1) / page;
      if (::mincore(reinterpret_cast<char*>(chunk), bytes, resident.data()) == 0 &&
          std::all_of(resident.begin(), resident.begin() + count, [](auto entry) { return (entry & 1) != 0; })) {
        continue;
      }
      scratch.resize(kPrefetchBytes);
      read(at, scratch.data(), bytes);
    }
  };
  // Prefetching only saves time, so a thread that cannot start is left out instead of failing the load.
  try {
    for (int i = 0; i < kReaders; ++i) prefetchers_.emplace_back(prefetch_pieces);
  } catch (const std::system_error&) {
  }
#else
  (void)ranges;
#endif
}

void PackFile::release(const void* data, size_t bytes) {
#ifdef __linux__
  const auto* begin = static_cast<const uint8_t*>(data);
  // Outside a file mapping MADV_DONTNEED would zero the memory.
  if (!mapped_ || begin < mapped_ || begin + bytes > mapped_ + size_) return;
  released_ = true;
  while (populating_) std::this_thread::yield();
  const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const uintptr_t from = (reinterpret_cast<uintptr_t>(begin) + page - 1) / page * page;
  const uintptr_t to = reinterpret_cast<uintptr_t>(begin + bytes) / page * page;
  if (to > from) ::madvise(reinterpret_cast<void*>(from), to - from, MADV_DONTNEED);
#else
  (void)data;
  (void)bytes;
#endif
}

ggml_backend_buffer_t place_weights(PackFile& pack, std::span<const PackTensor> tensors, ggml_context* context,
                                    ggml_backend_t backend) {
  if (tensors.empty()) fail("Cohere GGUF has no tensors");
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& [tensor, offset] = tensors[i];
    const uint64_t size = ggml_nbytes(tensor);
    if (offset > pack.size() || size > pack.size() - offset ||
        (i && tensors[i - 1].offset + ggml_nbytes(tensors[i - 1].tensor) > offset)) {
      fail("Cohere GGUF tensor data lies outside the file or overlaps");
    }
    if (tensor->view_src && !tensor->view_src->buffer) fail("Cohere weight view has no source buffer");
  }
  auto* device = ggml_backend_get_device(backend);
  ggml_backend_dev_props props{};
  ggml_backend_dev_get_props(device, &props);
  std::vector<PackTensor> own, views;
  for (const auto& entry : tensors) (entry.tensor->view_src ? views : own).push_back(entry);
  if (pack.mapped() && props.caps.buffer_from_host_ptr && !own.empty()) {
    // The mapping holds every tensor at its file offset, so the device buffer is the mapped payload itself.
    const uint64_t begin = own.front().offset;
    const uint64_t end = own.back().offset + ggml_nbytes(own.back().tensor);
    size_t largest = 0;
    for (const auto& entry : own) largest = std::max(largest, ggml_nbytes(entry.tensor));
    auto* payload = const_cast<uint8_t*>(pack.mapped()) + begin;
    BufferPtr buffer(ggml_backend_dev_buffer_from_host_ptr(device, payload, static_cast<size_t>(end - begin), largest),
                     ggml_backend_buffer_free);
    if (buffer) {
      std::vector<std::pair<uint64_t, uint64_t>> ranges;
      for (const auto& [tensor, offset] : own) {
        if (ggml_backend_tensor_alloc(buffer.get(), tensor, payload + (offset - begin)) != GGML_STATUS_SUCCESS) {
          fail("cannot map Cohere GGUF tensor");
        }
        // Tensors that follow each other in the file, apart from alignment padding, form one range.
        const uint64_t until = offset + ggml_nbytes(tensor);
        if (!ranges.empty() && offset <= ranges.back().second + 32) {
          ranges.back().second = until;
        } else {
          ranges.emplace_back(offset, until);
        }
      }
      for (const auto& entry : views) {
        if (ggml_backend_view_init(entry.tensor) != GGML_STATUS_SUCCESS) fail("cannot place Cohere weight view");
      }
      copy_tensors(pack, views);
      pack.prefetch(std::move(ranges));
      return buffer.release();
    }
  }
  // Allocating the context also points each view at its source.
  BufferPtr buffer(ggml_backend_alloc_ctx_tensors(context, backend), ggml_backend_buffer_free);
  if (!buffer) fail("cannot allocate Cohere weights");
  if (ggml_backend_buffer_is_host(buffer.get())) {
    copy_tensors(pack, tensors);
  } else {
    stream_to_device(pack, tensors, backend, props);
  }
  return buffer.release();
}

ggml_backend_buffer_t place_weights_bf16_as_f16(PackFile& pack, std::span<const PackTensor> tensors,
                                                ggml_context* context, ggml_backend_t backend,
                                                ggml_backend_buffer_t& half) {
  std::vector<PackTensor> kept, bf16;
  for (const auto& entry : tensors) {
    if (entry.tensor->type != GGML_TYPE_BF16) {
      kept.push_back(entry);
      continue;
    }
    entry.tensor->type = GGML_TYPE_F16;
    bf16.push_back(entry);
  }
  half = nullptr;
  BufferPtr buffer(place_weights(pack, kept, context, backend), ggml_backend_buffer_free);
  BufferPtr converted(nullptr, ggml_backend_buffer_free);
  // Without a mapping to wrap, place_weights allocated the context itself, and these tensors have their room already:
  // ggml would return no buffer for a context with nothing left to allocate.
  if (std::any_of(bf16.begin(), bf16.end(), [](const PackTensor& entry) { return !entry.tensor->data; })) {
    converted.reset(ggml_backend_alloc_ctx_tensors(context, backend));
    if (!converted) throw std::bad_alloc();  // no memory, not a damaged pack: the plugin reports the two differently
    ggml_backend_buffer_set_usage(converted.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  std::vector<ggml_bf16_t> stored;
  std::vector<float> wide;
  for (const auto& [tensor, offset] : bf16) {
    const auto n = ggml_nelements(tensor);
    stored.resize(n);
    wide.resize(n);
    if (pack.read(offset, stored.data(), ggml_nbytes(tensor)) != ggml_nbytes(tensor)) {
      fail("Cohere GGUF payload is truncated");
    }
    ggml_bf16_to_fp32_row(stored.data(), wide.data(), n);
    ggml_fp32_to_fp16_row(wide.data(), static_cast<ggml_fp16_t*>(tensor->data), n);
    if (pack.mapped()) pack.release(pack.mapped() + offset, ggml_nbytes(tensor));
  }
  half = converted.release();
  return buffer.release();
}

}  // namespace mm_cohere_asr
