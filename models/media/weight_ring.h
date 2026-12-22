// Streams mapped weights to a GPU without keeping a page-locked copy of the model: worker threads copy the next chunks from
// the mapped file into a small page-locked ring while earlier chunks cross the bus on a copy queue of their own. The ring fits
// in the CPU's last-level cache, so a byte is read from memory once. In a ring larger than the cache it is also written to
// memory and read back for the bus, and memory bandwidth, not the bus, sets the pace.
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

  explicit WeightRing(ggml_backend_dev_t device) {
    if (!available(device))
      throw std::invalid_argument("streamed weights need a device with page-locked host memory, async copies and events");
    queue_.reset(ggml_backend_dev_init(device, nullptr));
    buffer_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), kSlots * kChunk));
    for (auto& event : events_) event.reset(ggml_backend_event_new(device));
    if (!queue_ || !buffer_ || !events_.back()) throw std::runtime_error("streamed weight ring allocation failed");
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
    std::vector<Chunk> chunks;
    std::vector<size_t> ends;
    for (const auto& group : groups) {
      for (const auto& copy : group)
        for (size_t offset = 0, size = ggml_nbytes(copy.target); offset < size; offset += kChunk)
          chunks.push_back({copy.target, copy.source + offset, offset, std::min(kChunk, size - offset)});
      ends.push_back(chunks.size());
    }
    auto* ring = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buffer_.get()));
    std::mutex mutex;
    std::condition_variable changed;
    size_t next = 0, sent = 0;  // chunks claimed by a worker, chunks whose upload has finished
    std::array<bool, kSlots> filled{};
    bool stop = false;
    const auto fill = [&] {
      std::unique_lock lock(mutex);
      while (!stop && next < chunks.size()) {
        const size_t index = next++, slot = index % kSlots;
        changed.wait(lock, [&] { return stop || index < sent + kSlots; });
        if (stop) return;
        lock.unlock();
        std::memcpy(ring + slot * kChunk, chunks[index].source, chunks[index].bytes);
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
        const size_t slot = index % kSlots;
        {
          std::unique_lock lock(mutex);
          changed.wait(lock, [&] { return filled[slot]; });
          filled[slot] = false;
        }
        const auto& chunk = chunks[index];
        ggml_backend_tensor_set_async(queue_.get(), chunk.target, ring + slot * kChunk, chunk.offset, chunk.bytes);
        ggml_backend_event_record(events_[slot].get(), queue_.get());
        // Only this thread waits for the device: some drivers spin there, and spinning workers starve the copies.
        if (index < kInFlight) continue;
        ggml_backend_event_synchronize(events_[(index - kInFlight) % kSlots].get());
        {
          std::lock_guard lock(mutex);
          sent = index - kInFlight + 1;
        }
        changed.notify_all();
      }
      after(group);
    }
  }

 private:
  static constexpr size_t kChunk = size_t(1) << 20, kSlots = 16, kInFlight = 4, kThreads = 4;
  struct BackendFree { void operator()(ggml_backend_t backend) const { ggml_backend_free(backend); } };
  struct BufferFree { void operator()(ggml_backend_buffer_t buffer) const { ggml_backend_buffer_free(buffer); } };
  struct EventFree { void operator()(ggml_backend_event_t event) const { ggml_backend_event_free(event); } };

  std::unique_ptr<ggml_backend, BackendFree> queue_;
  std::unique_ptr<ggml_backend_buffer, BufferFree> buffer_;
  std::array<std::unique_ptr<ggml_backend_event, EventFree>, kSlots> events_;
};

}  // namespace vc::media
