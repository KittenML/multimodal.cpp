// Streams mapped weights to a GPU without keeping a page-locked copy of the model: worker threads copy the next chunks from
// the mapped file into a small page-locked ring while earlier chunks cross the bus on a copy queue of their own.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "registered_memory.h"

namespace vc::media {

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

  explicit WeightRing(ggml_backend_dev_t device) : shape_(is_cuda(device) ? kCached : kLarge) {
    if (!available(device))
      throw std::invalid_argument("streamed weights need a device with page-locked host memory, async copies and events");
    queue_.reset(ggml_backend_dev_init(device, nullptr));
    buffer_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), shape_.slots * shape_.chunk));
    for (size_t i = 0; i < shape_.slots; ++i) events_[i].reset(ggml_backend_event_new(device));
    if (!queue_ || !buffer_ || !events_[shape_.slots - 1]) throw std::runtime_error("streamed weight ring allocation failed");
  }

  // The copy queue: before() and after() order it against graph work with events.
  ggml_backend_t queue() const { return queue_.get(); }

  // Uploads every group in order. On the calling thread, before(i) runs ahead of the group's first copy and after(i) once its
  // last copy is queued; the source bytes of group i are no longer needed then. copied(source, bytes) runs on a worker thread
  // as soon as the ring holds that piece; it must not throw. Work done there does not hold up the bus, work in after() does.
  template <class Before, class After>
  void run(std::span<const std::vector<Copy>> groups, const Before& before, const After& after,
           const std::function<void(const uint8_t*, size_t)>& copied = {}) {
    struct Chunk {
      ggml_tensor* target;
      const uint8_t* source;
      size_t offset, bytes;
    };
    const auto [chunk_bytes, slots, in_flight] = shape_;
    std::vector<Chunk> chunks;
    std::vector<size_t> ends;
    for (const auto& group : groups) {
      for (const auto& copy : group)
        for (size_t offset = 0, size = ggml_nbytes(copy.target); offset < size; offset += chunk_bytes)
          chunks.push_back({copy.target, copy.source + offset, offset, std::min(chunk_bytes, size - offset)});
      ends.push_back(chunks.size());
    }
    auto* ring = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buffer_.get()));
    std::mutex mutex;
    std::condition_variable changed;
    size_t next = 0, sent = 0;  // chunks claimed by a worker, chunks whose upload has finished
    std::array<bool, kMaxSlots> filled{};
    bool stop = false;
    const auto fill = [&, chunk_bytes = chunk_bytes, slots = slots] {
      std::unique_lock lock(mutex);
      while (!stop && next < chunks.size()) {
        const size_t index = next++, slot = index % slots;
        changed.wait(lock, [&] { return stop || index < sent + slots; });
        if (stop) return;
        lock.unlock();
        std::memcpy(ring + slot * chunk_bytes, chunks[index].source, chunks[index].bytes);
        if (copied) copied(chunks[index].source, chunks[index].bytes);
        lock.lock();
        filled[slot] = true;
        changed.notify_all();
      }
    };
    struct Workers {
      std::vector<std::thread> threads;
      std::mutex& mutex;
      std::condition_variable& changed;
      bool& stop;
      ggml_backend_t queue;
      ~Workers() {  // also when the caller throws: no copy may outlive its tensors
        {
          std::lock_guard lock(mutex);
          stop = true;
        }
        changed.notify_all();
        for (auto& thread : threads) thread.join();
        ggml_backend_synchronize(queue);
      }
    } workers{{}, mutex, changed, stop, queue_.get()};
    const size_t count = std::min({kThreads, chunks.size(), size_t(std::max(1u, std::thread::hardware_concurrency()))});
    for (size_t i = 0; i < count; ++i) workers.threads.emplace_back(fill);
    size_t index = 0;
    for (size_t group = 0; group < groups.size(); ++group) {
      before(group);
      for (; index < ends[group]; ++index) {
        const size_t slot = index % slots;
        {
          std::unique_lock lock(mutex);
          changed.wait(lock, [&] { return filled[slot]; });
          filled[slot] = false;
        }
        const auto& chunk = chunks[index];
        ggml_backend_tensor_set_async(queue_.get(), chunk.target, ring + slot * chunk_bytes, chunk.offset, chunk.bytes);
        ggml_backend_event_record(events_[slot].get(), queue_.get());
        // Only this thread waits for the device: some drivers spin there, and spinning workers starve the copies.
        if (index < in_flight) continue;
        ggml_backend_event_synchronize(events_[(index - in_flight) % slots].get());
        {
          std::lock_guard lock(mutex);
          sent = index - in_flight + 1;
        }
        changed.notify_all();
      }
      after(group);
    }
  }

 private:
  struct Shape { size_t chunk, slots, in_flight; };
  // This ring fits in the CPU's last-level cache, so a byte is read from memory once. From a larger ring it is also written
  // to memory and read back for the bus, and memory bandwidth, not the bus, sets the pace.
  static constexpr Shape kCached{size_t(1) << 20, 16, 4};
  // Each copy with its event costs about 55 us in AMD's runtime, more than the cache saves: few large pieces are faster.
  static constexpr Shape kLarge{size_t(16) << 20, 12, 6};
  static constexpr size_t kMaxSlots = 16, kThreads = 4;
  struct BackendFree { void operator()(ggml_backend_t backend) const { ggml_backend_free(backend); } };
  struct BufferFree { void operator()(ggml_backend_buffer_t buffer) const { ggml_backend_buffer_free(buffer); } };
  struct EventFree { void operator()(ggml_backend_event_t event) const { ggml_backend_event_free(event); } };

  const Shape shape_;
  std::unique_ptr<ggml_backend, BackendFree> queue_;
  std::unique_ptr<ggml_backend_buffer, BufferFree> buffer_;
  std::array<std::unique_ptr<ggml_backend_event, EventFree>, kMaxSlots> events_;
};

}  // namespace vc::media
