// models/vieneu/cuda/vn_conductor.cc: see vn_conductor.h.
#include "vn_conductor.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include "multimodal.h"

namespace vn {

Conductor::Conductor(Engine* e, OutputSink* out, int max_admit_per_tick, int output_threads, int codec_align)
    : e_(e), out_(out), max_admit_(max_admit_per_tick), codec_align_(std::max(1, codec_align)), rows_(e->bmax()) {
  cudaEventCreateWithFlags(&ev_frame_, cudaEventDisableTiming);
  for (int i = 0; i < std::max(1, output_threads); ++i) shards_.push_back(std::make_unique<Shard>());
  for (size_t i = 0; i < shards_.size(); ++i) shards_[i]->t = std::thread([this, i] { out_loop((int)i); });
  t_ = std::thread([this] { loop(); });
}

Conductor::~Conductor() { stop(); }

void Conductor::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    stop_ = true;
  }
  cv_.notify_all();
  if (t_.joinable()) t_.join();
  ostop_ = true;
  for (auto& sh : shards_) {
    { std::lock_guard<std::mutex> lk(sh->mu); }
    sh->cv.notify_all();
    if (sh->t.joinable()) sh->t.join();
  }
}

void Conductor::submit(std::shared_ptr<Request> r) {
  std::string dead;
  {
    std::lock_guard<std::mutex> lk(mu_);
    dead = dead_;
    if (dead.empty()) {
      pending_.emplace_back(r, 0);
      stats_.queued.fetch_add(1);
    }
  }
  if (!dead.empty()) push_out(OutItem{std::move(r), {}, 0, true, MM_ERR_INTERNAL, dead});  // nobody would take it up
  cv_.notify_one();
}

void Conductor::cancel(uint64_t id) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
  }
  cv_.notify_one();
}

void Conductor::push_out(OutItem&& it) {
  const uint64_t h = (it.req->id * 0x9E3779B97F4A7C15ull) >> 32;  // ids may be strided: hash before sharding
  Shard& sh = *shards_[h % shards_.size()];
  {
    std::lock_guard<std::mutex> lk(sh.mu);
    sh.q.push_back(std::move(it));
  }
  sh.cv.notify_one();
}

void Conductor::deliver(CodecJob& job) {
  cudaEventSynchronize(job.ev);
  const float* out = e_->codec_out_host(job.k);
  const int spf = e_->samples_per_frame();
  for (size_t b = 0; b < job.items.size(); ++b) {
    auto& it = job.items[b];
    rows_[it.slot].pending_codec -= 1;
    if (it.req->cancelled.load()) continue;
    const float* p = out + (size_t)b * job.k * spf;
    std::vector<float> mono(p, p + (size_t)it.frames * spf);
    const bool last_req = it.last_of_chunk && it.chunk + 1 == (int)it.req->chunks.size();
    push_out(OutItem{it.req, std::move(mono), it.chunk, last_req, INT32_MIN, {}});
  }
  job.items.clear();
}

namespace {
double mono_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

void Conductor::loop() {
  const int B = e_->bmax();
  const bool prof = std::getenv("VN_PROFILE") != nullptr;
  double p_admit = 0, p_deliver = 0, p_fsync = 0, p_codec = 0, p_t0 = mono_ms(), p_last = p_t0;
  uint64_t p_ticks = 0, p_adm = 0, p_rows = 0, p_ccalls = 0, p_crows = 0;
  std::vector<std::pair<std::shared_ptr<Request>, int>> admits;  // taken off the queue in this tick
  try {
    for (;;) {
      double tp = mono_ms();
      admits.clear();
      std::vector<uint64_t> cancels;
      {
        std::unique_lock<std::mutex> lk(mu_);
        auto busy = [&] {
          for (const auto& r : rows_)
            if (r.req) return true;
          return !inflight_.empty();
        };
        cv_.wait(lk, [&] { return stop_ || !pending_.empty() || !cancels_.empty() || busy(); });
        if (stop_) break;
        cancels.swap(cancels_);
        // admissions: lowest free slots; the burst rule admits everything that fits when nothing is generating yet
        int free_slots = 0;
        bool generating = false;
        for (const auto& r : rows_) {
          if (!r.req) ++free_slots;
          else if (!r.released) generating = true;
        }
        const int limit = generating ? std::min(free_slots, max_admit_) : free_slots;
        while (!pending_.empty() && (int)admits.size() < limit) {
          admits.push_back(pending_.front());
          pending_.pop_front();
        }
      }
      // cancellations: stop generating, deliver DONE(cancelled) once
      for (uint64_t id : cancels) {
        for (auto& r : rows_) {
          if (r.req && r.req->id == id && !r.req->cancelled.exchange(true)) {
            push_out(OutItem{r.req, {}, r.chunk, true, MM_ERR_CANCELLED, "cancelled"});
          }
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = pending_.begin(); it != pending_.end();) {
          if (it->first->id == id) {
            if (!it->first->cancelled.exchange(true))
              push_out(OutItem{it->first, {}, it->second, true, MM_ERR_CANCELLED, "cancelled"});
            it = pending_.erase(it);
            stats_.queued.fetch_sub(1);
          } else {
            ++it;
          }
        }
      }
      if (prof) tp = mono_ms();
      for (size_t ai = 0; ai < admits.size(); ++ai) {
        auto& a = admits[ai];
        auto& req = a.first;
        if (req->cancelled.load()) {
          stats_.queued.fetch_sub(1);
          continue;
        }
        int slot = -1;
        for (int s = 0; s < B; ++s)
          if (!rows_[s].req) {
            slot = s;
            break;
          }
        // No memory for one more slot: the rest wait for a slot in use to free. (A prompt too long for the memory left
        // is not helped by that: admit() fails that request alone.)
        if (!e_->ensure_slots(slot + 1) &&
            std::any_of(rows_.begin(), rows_.end(), [](const Row& r) { return r.req != nullptr; })) {
          if (!std::exchange(waited_, true))
            std::fprintf(stderr, "[vieneu-cuda] no GPU memory for slot %d: requests wait for a slot in use\n", slot);
          std::lock_guard<std::mutex> lk(mu_);
          pending_.insert(pending_.begin(), admits.begin() + ai, admits.end());
          break;
        }
        ++p_adm;
        stats_.queued.fetch_sub(1);
        const Chunk& ch = req->chunks[a.second];
        RowParams p = req->params;
        p.cap = ch.cap;
        // per-chunk seed: request seed mixed with the chunk index (splitmix64 finaliser)
        uint64_t z = req->params.seed + 0x9E3779B97F4A7C15ull * (uint64_t)(a.second + 1);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        p.seed = z ^ (z >> 31);
        const std::string err = e_->admit(slot, ch.ids, req->voice, p);
        if (!err.empty()) {
          const int code = err == "out of GPU memory" ? MM_ERR_GPU_MEMORY_LIMIT : MM_ERR_INVALID_REQUEST;
          if (!req->cancelled.exchange(true)) push_out(OutItem{req, {}, a.second, true, code, err});
          continue;
        }
        e_->codec_reset(slot);
        Row& r = rows_[slot];
        r = Row{};
        r.req = req;
        r.chunk = a.second;
        stats_.admitted.fetch_add(1);
      }
      if (prof) {
        const double t = mono_ms();
        p_admit += t - tp;
        tp = t;
      }
      // rows that were cancelled stop now
      for (int s = 0; s < B; ++s) {
        Row& r = rows_[s];
        if (r.req && r.req->cancelled.load() && !r.released) {
          e_->release(s);
          r.released = true;
        }
      }
      int hi = 0, live = 0;
      for (int s = 0; s < B; ++s)
        if (rows_[s].req && !rows_[s].released) {
          hi = s + 1;
          ++live;
        }
      stats_.live.store(live);
      if (hi > 0) {
        e_->frame(hi);
        cudaEventRecord(ev_frame_, e_->lm_stream());
        stats_.ticks.fetch_add(1);
        stats_.frames_rows.fetch_add((uint64_t)live);
      }
      if (prof) tp = mono_ms();
      // while the GPU runs: hand finished codec blocks to the output threads (no waiting here). Always the oldest first:
      // the last block of an answer ends it, so a block that comes after that one would be lost.
      while (!inflight_.empty() && cudaEventQuery(inflight_.front().ev) == cudaSuccess) {
        deliver(inflight_.front());
        inflight_.erase(inflight_.begin());
      }
      if (prof) {
        const double t = mono_ms();
        p_deliver += t - tp;
        tp = t;
      }
      if (hi > 0) {
        cudaEventSynchronize(ev_frame_);
      } else {
        for (auto& j : inflight_) deliver(j);  // nothing generating: wait for the codec instead of spinning
        inflight_.clear();
      }
      if (prof) {
        const double t = mono_ms();
        p_fsync += t - tp;
        tp = t;
        ++p_ticks;
        p_rows += live;
      }
      // status + codec cadence (row-relative)
      std::vector<int> ks(B, 0);
      for (int s = 0; s < B; ++s) {
        Row& r = rows_[s];
        if (!r.req) continue;
        if (!r.released) {
          const int* st = e_->status() + s * 4;
          r.f = st[0];
          if (st[1] && !r.fin) {
            r.fin = true;
            r.length = st[2];
          }
          if (r.fin) {
            e_->release(s);
            r.released = true;
            // the vendor submits the next chunk as soon as this one's frames exist
            if (!r.req->cancelled.load() && r.chunk + 1 < (int)r.req->chunks.size()) {
              std::lock_guard<std::mutex> lk(mu_);
              pending_.emplace_front(r.req, r.chunk + 1);
              stats_.queued.fetch_add(1);
            }
          }
        }
        if (r.req->cancelled.load()) continue;
        const int have = r.fin ? r.length : r.f;
        const int pend = have - r.d;
        if (pend <= 0) continue;
        if (r.fin) ks[s] = std::min(4, pend);
        else if (r.d == 0 && r.f >= 2) ks[s] = pend;  // lead-in (2 frames), at once
        else if (pend >= 4 && (tick_ % (uint64_t)codec_align_ == 0 || pend >= 4 + codec_align_)) ks[s] = 4;
      }
      ++tick_;
      for (int k = 1; k <= 4; ++k) {
        std::vector<int> slots, first;
        CodecJob job;
        job.k = k;
        for (int s = 0; s < B; ++s) {
          if (ks[s] != k) continue;
          Row& r = rows_[s];
          slots.push_back(s);
          first.push_back(r.d);
          r.d += k;
          r.pending_codec += 1;
          const bool last = r.fin && r.d >= r.length;
          job.items.push_back({r.req, s, r.chunk, k, last});
        }
        if (slots.empty()) continue;
        // the k-sized output buffer and staging are reused: deliver the previous call of this k first, and all before it
        while (std::any_of(inflight_.begin(), inflight_.end(), [&](const CodecJob& j) { return j.k == k; })) {
          deliver(inflight_.front());
          inflight_.erase(inflight_.begin());
        }
        job.ev = e_->codec(slots, first, k, hi > 0 ? ev_frame_ : nullptr);
        stats_.codec_calls.fetch_add(1);
        ++p_ccalls;
        p_crows += slots.size();
        inflight_.push_back(std::move(job));
      }
      if (prof) {
        const double t = mono_ms();
        p_codec += t - tp;
        if (t - p_last > 2000) {
          std::fprintf(stderr,
                       "[vieneu-cuda prof] %.0f ms: ticks %llu (%.2f ms/tick) rows/tick %.1f admits %llu | ms: admit %.0f "
                       "deliver-wait %.0f frame-wait %.0f codec-launch %.0f | codec calls %llu rows/call %.1f\n",
                       t - p_last, (unsigned long long)p_ticks, (t - p_last) / std::max<uint64_t>(1, p_ticks),
                       (double)p_rows / std::max<uint64_t>(1, p_ticks), (unsigned long long)p_adm, p_admit, p_deliver,
                       p_fsync, p_codec, (unsigned long long)p_ccalls,
                       (double)p_crows / std::max<uint64_t>(1, p_ccalls));
          p_last = t;
          p_ticks = p_adm = p_rows = p_ccalls = p_crows = 0;
          p_admit = p_deliver = p_fsync = p_codec = 0;
        }
      }
      // free slots whose generation ended and whose last block is decoded (or cancelled)
      for (int s = 0; s < B; ++s) {
        Row& r = rows_[s];
        if (!r.req || !r.released || r.pending_codec > 0) continue;
        if (r.req->cancelled.load() || (r.fin && r.d >= r.length)) {
          if (!r.req->cancelled.load() && r.chunk + 1 == (int)r.req->chunks.size()) stats_.completed.fetch_add(1);
          r = Row{};
        }
      }
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[vieneu-cuda] conductor died: %s\n", ex.what());
    {
      std::lock_guard<std::mutex> lk(mu_);
      dead_ = std::string("the engine stopped: ") + ex.what();  // submit() answers with this from now on
    }
    for (auto& p : admits)
      if (!p.first->cancelled.exchange(true)) push_out(OutItem{p.first, {}, p.second, true, MM_ERR_INTERNAL, ex.what()});
    for (auto& r : rows_)
      if (r.req && !r.req->cancelled.exchange(true)) push_out(OutItem{r.req, {}, r.chunk, true, MM_ERR_INTERNAL, ex.what()});
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : pending_)
      if (!p.first->cancelled.exchange(true)) push_out(OutItem{p.first, {}, p.second, true, MM_ERR_INTERNAL, ex.what()});
    pending_.clear();
  }
  for (auto& j : inflight_) cudaEventSynchronize(j.ev);
  // shutdown: everything still live ends with DONE(shutdown)
  for (auto& r : rows_)
    if (r.req && !r.req->cancelled.exchange(true)) push_out(OutItem{r.req, {}, r.chunk, true, MM_ERR_CANCELLED, "shutdown"});
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& p : pending_)
    if (!p.first->cancelled.exchange(true)) push_out(OutItem{p.first, {}, p.second, true, MM_ERR_CANCELLED, "shutdown"});
  pending_.clear();
}

void Conductor::out_loop(int shard) {
  Shard& sh = *shards_[shard];
  for (;;) {
    OutItem it;
    {
      std::unique_lock<std::mutex> lk(sh.mu);
      sh.cv.wait(lk, [&] { return ostop_.load() || !sh.q.empty(); });
      if (sh.q.empty()) return;
      it = std::move(sh.q.front());
      sh.q.pop_front();
    }
    if (it.done_status != INT32_MIN) {
      out_->done(*it.req, it.done_status, it.msg);
      continue;
    }
    if (it.req->cancelled.load()) continue;
    out_->audio(*it.req, std::move(it.mono), it.chunk, it.last_of_request);
    if (it.last_of_request) out_->done(*it.req, MM_OK, "");
  }
}

}  // namespace vn
