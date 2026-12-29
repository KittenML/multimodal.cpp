// Streams mapped weights to a GPU without keeping a page-locked copy of the model: threads copy the next pieces from the
// mapped file into a small page-locked ring while earlier chunks cross the bus on a copy queue of their own.
#pragma once

#include "gpu_queue.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define VC_STREAMING_STORES
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace vc::media {

// Thrown before a stage changes anything, so that it can be tried again with more room on the device.
struct OutOfDeviceMemory : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class WeightRing {
 public:
  struct Copy {
    ggml_tensor* target;    // on the device, same type and size as the source bytes
    const uint8_t* source;
  };

  static bool available(ggml_backend_dev_t device) {
    ggml_backend_dev_props properties;
    ggml_backend_dev_get_props(device, &properties);
    return properties.caps.async && properties.caps.events && ggml_backend_dev_host_buffer_type(device);
  }

  explicit WeightRing(ggml_backend_dev_t device)
      : adapts_(std::string_view(ggml_backend_dev_name(device)).starts_with("CUDA")) {  // other drivers take longer for each copy
    if (!available(device))
      throw std::invalid_argument("streamed weights need a device with page-locked host memory, async copies and events");
    queue_.reset(ggml_backend_dev_init(device, nullptr));
    buffer_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), kLarge.slots * kLarge.chunk));
    for (auto& event : events_) event.reset(ggml_backend_event_new(device));
    if (!queue_ || !buffer_ || !events_.back()) throw std::runtime_error("streamed weight ring allocation failed");
  }

  // Creates the copy queue. run() does it at its first call; call it earlier to have the queue before the card fills up.
  void open() {
    if (opened_) return;
    if (!create_queue(queue_.get())) throw OutOfDeviceMemory("the GPU has no memory left to stream weights");
    opened_ = true;
  }

  // The copy queue: before() and after() order it against graph work with events.
  ggml_backend_t queue() const { return queue_.get(); }

  // copied(source, bytes): the ring holds that piece. read(to, source, bytes): another way to get the bytes than from the
  // source's memory, for a ring that stays in the CPU's cache; copied() is not called then. Both run on any thread and must
  // not throw.
  using Copied = std::function<void(const uint8_t* source, size_t bytes)>;
  using Read = std::function<void(uint8_t* to, const uint8_t* source, size_t bytes)>;

  // Uploads every group in order. On the calling thread, before(i) runs ahead of the group's first copy and after(i) once its
  // last copy is queued; the source bytes of group i are no longer needed then. Work in copied() and read() does not hold up
  // the bus, work in after() does.
  // convert(to, source, bytes): for targets that hold another form of the source. It gets all pieces, whatever ring
  // they pass through; `source` + n then stands for byte n of the target.
  // `lead`: how many times the large ring's seconds the small one may take in the trial below and still be used. It starts
  // slowly, at two thirds of its speed, so in a long run a small lead of the large ring says little.
  template <class Before, class After>
  void run(std::span<const std::vector<Copy>> groups, const Before& before, const After& after, const Copied& copied = {},
           const Read& read = {}, double lead = 1, const Read& convert = {}) {
    open();
    const auto fill = [&](bool small, uint8_t* to, const uint8_t* source, size_t bytes) {
      if (convert) return convert(to, source, bytes);
      if (small && read) return read(to, source, bytes);
      if (small) std::memcpy(to, source, bytes);
      else copy_past_caches(to, source, bytes);
      if (copied) copied(source, bytes);
    };
    size_t first = 0;
    const auto part = [&](size_t bytes, const Shape& shape) {  // returns seconds per byte
      size_t last = first, sum = 0;
      while (last < groups.size() && sum < bytes)
        for (const auto& copy : groups[last++]) sum += ggml_nbytes(copy.target);
      const auto start = std::chrono::steady_clock::now();
      upload(shape, groups.subspan(first, last - first), [&](size_t i) { before(first + i); }, [&](size_t i) { after(first + i); }, fill);
      ggml_backend_synchronize(queue_.get());
      first = last;
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / double(std::max(sum, size_t(1)));
    };
    size_t total = 0;
    for (const auto& group : groups)
      for (const auto& copy : group) total += ggml_nbytes(copy.target);
    // On a quiet PC the small ring is about 1.4 times as fast, because it stays in the CPU's cache; a larger one is written to
    // memory and read back. When other programs keep the CPU busy it runs dry, and the large one is twice as fast. So a long
    // run times both in turn first.
    // Without read() the ring stays as it was: for weights that come from a disk, where few large copies are faster.
    const bool adapts = adapts_ && read;
    if (adapts && total >= 16 * kTrial) {
      double small = 0, large = 0;
      part(1, kSmall);  // the first copies after a pause are slower
      for (int i = 0; i < 2; ++i) {
        small += part(kTrial, kSmall);
        large += part(kTrial, kLarge);
      }
      small_ = small < lead * large;
    }
    part(SIZE_MAX, !adapts ? kOther : small_ ? kSmall : kLarge);
  }

  // What one call page-locks for run_locked(), on multiples of it: the call holds the driver for milliseconds, and one for
  // a whole file held it for seconds. No copy may read across two locks.
  static constexpr size_t kLockPiece = size_t(8) << 20;

  // run() for sources that are page-locked: the device reads them itself, with nothing staged. No more pieces are queued at
  // a time than run() has on their way, so others' copies on queue() get in between (a streamed transformer shares it) and
  // before() is called as the copies proceed, so a cancelled request stops there. The caller's thread waits for the device
  // all along, which some drivers do by spinning: not for work that runs beside another thread's kernels.
  template <class Before, class After>
  void run_locked(std::span<const std::vector<Copy>> groups, const Before& before, const After& after) {
    open();
    size_t sent = 0;
    try {
      for (size_t group = 0; group < groups.size(); ++group) {
        before(group);
        for (const auto& copy : groups[group])
          for (size_t offset = 0, size = ggml_nbytes(copy.target), bytes; offset < size; offset += bytes, ++sent) {
            bytes = std::min({kOther.chunk, size - offset, kLockPiece - uintptr_t(copy.source + offset) % kLockPiece});
            if (sent >= kOther.in_flight) ggml_backend_event_synchronize(events_[(sent - kOther.in_flight) % kOther.slots].get());
            ggml_backend_tensor_set_async(queue_.get(), copy.target, copy.source + offset, offset, bytes);
            ggml_backend_event_record(events_[sent % kOther.slots].get(), queue_.get());
          }
        after(group);
      }
    } catch (...) {  // a cancelled prompt: no copy may outlive its target
      ggml_backend_synchronize(queue_.get());
      throw;
    }
  }

 private:
  // slots of chunk bytes, filled in pieces; in_flight chunks are on their way at once.
  struct Shape { size_t chunk, slots, piece, in_flight, threads; };

  template <class Before, class After, class Fill>
  void upload(const Shape& shape, std::span<const std::vector<Copy>> groups, const Before& before, const After& after,
              const Fill& fill_piece) {
    struct Chunk {
      ggml_tensor* target;
      const uint8_t* source;
      size_t offset, bytes, first;  // first: number of its first piece
    };
    const size_t kChunk = shape.chunk, kSlots = shape.slots, kPiece = shape.piece, kInFlight = shape.in_flight;
    const auto pieces = [&](size_t bytes) { return (bytes + kPiece - 1) / kPiece; };
    std::vector<Chunk> chunks;
    std::vector<size_t> ends, owners;  // chunks up to the end of a group; the chunk of a piece
    for (const auto& group : groups) {
      for (const auto& copy : group)
        for (size_t offset = 0, size = ggml_nbytes(copy.target); offset < size; offset += kChunk) {
          chunks.push_back({copy.target, copy.source + offset, offset, std::min(kChunk, size - offset), owners.size()});
          owners.insert(owners.end(), pieces(chunks.back().bytes), chunks.size() - 1);
        }
      ends.push_back(chunks.size());
    }
    auto* ring = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buffer_.get()));
    std::mutex mutex;
    std::condition_variable work, filled;
    size_t next = 0, sent = 0;  // pieces claimed by a thread, chunks whose upload has finished
    std::vector<size_t> missing(kSlots);  // pieces a slot still waits for
    for (size_t i = 0; i < std::min(kSlots, chunks.size()); ++i) missing[i] = pieces(chunks[i].bytes);
    bool stop = false;
    // Claims the next piece and copies it, with the lock released meanwhile.
    const auto fill = [&](std::unique_lock<std::mutex>& lock) {
      const size_t piece = next++, index = owners[piece];
      const auto& chunk = chunks[index];
      const size_t from = (piece - chunk.first) * kPiece, bytes = std::min(kPiece, chunk.bytes - from);
      lock.unlock();
      fill_piece(&shape == &kSmall, ring + index % kSlots * kChunk + from, chunk.source + from, bytes);
      lock.lock();
      if (--missing[index % kSlots] == 0) filled.notify_one();
    };
    const auto ready = [&] { return next < owners.size() && owners[next] < sent + kSlots; };
    struct Workers {
      std::vector<std::thread> threads;
      std::mutex& mutex;
      std::condition_variable& work;
      bool& stop;
      ggml_backend_t queue;
      ~Workers() {  // also when the caller throws: no copy may outlive its tensors
        {
          std::lock_guard lock(mutex);
          stop = true;
        }
        work.notify_all();
        for (auto& thread : threads) thread.join();
        ggml_backend_synchronize(queue);
      }
    } workers{{}, mutex, work, stop, queue_.get()};
    const size_t count = std::min({shape.threads, owners.size(), size_t(std::max(1u, std::thread::hardware_concurrency()))});
    for (size_t i = 0; i < count; ++i)
      workers.threads.emplace_back([&] {
        std::unique_lock lock(mutex);
        while (true) {
          work.wait(lock, [&] { return stop || next == owners.size() || ready(); });
          if (stop || next == owners.size()) return;
          fill(lock);
        }
      });
    size_t index = 0;
    for (size_t group = 0; group < groups.size(); ++group) {
      before(group);
      for (; index < ends[group]; ++index) {
        const size_t slot = index % kSlots;
        const auto& chunk = chunks[index];
        {
          // This thread copies too instead of waiting for the others: on a busy CPU they may not get to run for a while.
          std::unique_lock lock(mutex);
          while (&shape != &kOther && next < owners.size() && owners[next] <= index) fill(lock);
          filled.wait(lock, [&] { return missing[slot] == 0; });
        }
        ggml_backend_tensor_set_async(queue_.get(), chunk.target, ring + slot * kChunk, chunk.offset, chunk.bytes);
        ggml_backend_event_record(events_[slot].get(), queue_.get());
        // Only this thread waits for the device: some drivers spin there, and spinning workers starve the copies.
        if (index < kInFlight) continue;
        ggml_backend_event_synchronize(events_[(index - kInFlight) % kSlots].get());
        {
          std::lock_guard lock(mutex);
          sent = index - kInFlight + 1;
          if (const size_t added = sent + kSlots - 1; added < chunks.size()) missing[added % kSlots] = pieces(chunks[added].bytes);
        }
        work.notify_all();
      }
      after(group);
    }
  }

  // Writes past the caches: the ring does not fit there, and an ordinary copy also reads the memory that it overwrites. On a
  // Ryzen 7 5800X four threads then copy 16 GB/s instead of 10.
  static void copy_past_caches(uint8_t* to, const uint8_t* from, size_t bytes) {
    size_t done = 0;
#ifdef VC_STREAMING_STORES
    if (reinterpret_cast<uintptr_t>(to) % sizeof(__m128i) == 0) {
      for (; done + 64 <= bytes; done += 64) {  // whole cache lines
        const auto* source = reinterpret_cast<const __m128i*>(from + done);
        auto* target = reinterpret_cast<__m128i*>(to + done);
        const __m128i line[] = {_mm_loadu_si128(source), _mm_loadu_si128(source + 1), _mm_loadu_si128(source + 2), _mm_loadu_si128(source + 3)};
        for (int i = 0; i < 4; ++i) _mm_stream_si128(target + i, line[i]);
      }
      _mm_sfence();  // before another thread hands the chunk to the device
    }
#endif
    std::memcpy(to + done, from + done, bytes - done);
  }

  static constexpr size_t kMiB = size_t(1) << 20, kTrial = 128 * kMiB;
  static constexpr Shape kSmall{4 * kMiB, 4, kMiB, 1, 4}, kLarge{16 * kMiB, 12, 4 * kMiB, 6, 6}, kOther{16 * kMiB, 12, 16 * kMiB, 6, 4};
  struct BackendFree { void operator()(ggml_backend_t backend) const { ggml_backend_free(backend); } };
  struct BufferFree { void operator()(ggml_backend_buffer_t buffer) const { ggml_backend_buffer_free(buffer); } };
  struct EventFree { void operator()(ggml_backend_event_t event) const { ggml_backend_event_free(event); } };

  bool adapts_, small_ = true;  // small_: the choice of the last long run
  std::unique_ptr<ggml_backend, BackendFree> queue_;
  std::unique_ptr<ggml_backend_buffer, BufferFree> buffer_;
  std::array<std::unique_ptr<ggml_backend_event, EventFree>, kLarge.slots> events_;
  bool opened_ = false;
};

}  // namespace vc::media
