// models/vieneu/cuda/vn_conductor.h: the VieNeu CUDA conductor (VIENEU-40 on the lane, until implementation hosts it).
// One thread owns the GPU: per tick it admits waiting chunks into free slots (prefill), replays the frame graph of
// the smallest bucket covering the live slots, reads one host-mapped status word per row (no device-to-host copy
// on the critical path), and launches the codec for rows whose block is due on a second stream, overlapped with the
// next frame. Codec cadence is ROW-relative (plan 3.3): lead-in after 2 frames, then every 4 frames, tail at EOS;
// so a row's blocks (and its audio bytes) do not depend on what else is batched. An output thread turns codec
// blocks into PCM (watermark, vendor int16 conversion, inter-chunk pause padding) and publishes events in order.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vn_engine.h"

namespace vn {

struct Chunk {
  std::vector<int> ids;  // style, tps, phoneme ids, tpe
  int cap = 300;         // frame cap (vendor min(max_new_frames, max_expected_frames(phonemes)))
  float pause_after_s = 0.f;  // vendor gaps_to_silence for the seam after this chunk
};

struct Request {
  uint64_t id = 0;
  int voice = 0;
  RowParams params;
  bool f32 = false;            // MM_FORMAT_F32 (else PCM s16le)
  std::vector<Chunk> chunks;
  std::atomic<bool> cancelled{false};
  // conductor-owned
  int next_chunk = 0;
  int64_t t_submit_ns = 0;
  // output-owned
  int64_t sample_cursor = 0;
  int chunk_index = 0;
  std::vector<float> last_block;  // last emitted (pre-watermark) block of the previous chunk, for pause padding
  int last_block_chunk = -1;
};

// Turns a decoded block into published audio. Called on the output thread, in order per request.
struct OutputSink {
  virtual ~OutputSink() = default;
  virtual void audio(Request& r, std::vector<float>&& mono, int chunk, bool last_of_request) = 0;
  virtual void done(Request& r, int32_t status, const std::string& msg) = 0;
};

struct ConductorStats {
  std::atomic<uint64_t> ticks{0}, frames_rows{0}, admitted{0}, codec_calls{0}, completed{0};
  std::atomic<int> live{0}, queued{0};
};

class Conductor {
 public:
  // output_threads: requests are sharded over this many output threads (watermark + PCM conversion run there in
  // parallel across requests, in order within a request)
  // codec_align: steady 4-frame blocks (row-relative boundaries) are decoded together on ticks that are a multiple of
  // codec_align, so a call batches every row that has a complete block (lead-in and tail blocks go at once).
  Conductor(Engine* e, OutputSink* out, int max_admit_per_tick = 8, int output_threads = 4, int codec_align = 4);
  ~Conductor();
  void submit(std::shared_ptr<Request> r);
  void cancel(uint64_t id);
  void stop();
  const ConductorStats& stats() const { return stats_; }
  int queued() const { return stats_.queued.load(); }

 private:
  struct Row {
    std::shared_ptr<Request> req;
    int chunk = -1;
    int f = 0;        // frames generated
    int d = 0;        // frames handed to the codec
    bool fin = false;
    int length = 0;
    bool released = false;  // LM stepping stopped (all frames generated)
    int pending_codec = 0;  // codec calls in flight that read this slot
  };
  struct CodecJob {
    int k = 0;
    cudaEvent_t ev = nullptr;
    struct Item {
      std::shared_ptr<Request> req;
      int slot, chunk, frames;
      bool last_of_chunk;
    };
    std::vector<Item> items;
  };
  struct OutItem {
    std::shared_ptr<Request> req;
    std::vector<float> mono;
    int chunk;
    bool last_of_request;
    int32_t done_status;  // != INT32_MIN: terminal event only
    std::string msg;
  };

  void loop();
  void out_loop(int shard);
  void deliver(CodecJob& job);
  void push_out(OutItem&& it);

  Engine* e_;
  OutputSink* out_;
  int max_admit_;
  int codec_align_;
  uint64_t tick_ = 0;
  std::vector<Row> rows_;
  std::deque<std::pair<std::shared_ptr<Request>, int>> pending_;  // (request, chunk index)
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::string dead_;    // why the conductor thread ended early (under mu_)
  bool waited_ = false;  // the wait for slot memory was logged
  std::vector<uint64_t> cancels_;
  std::vector<CodecJob> inflight_;  // launched codec calls not yet delivered
  cudaEvent_t ev_frame_ = nullptr;
  std::thread t_;
  // output shards
  struct Shard {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<OutItem> q;
    std::thread t;
  };
  std::vector<std::unique_ptr<Shard>> shards_;
  std::atomic<bool> ostop_{false};
  ConductorStats stats_;
};

}  // namespace vn
