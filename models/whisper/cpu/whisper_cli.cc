// whisper_cli: transcribe 16 kHz mono PCM16 WAV files with the Multimodal.cpp Whisper CPU engine.
//   whisper_cli --model m.vcw --cpus 0,1,2,3,4 [--repeat N] [--debug-dir DIR]
//               [--language en|auto] [--timestamps] [--beam N] [--parallel N] [--cancel-after-ms MS] a.wav [b.wav ...]
// Prints one JSON line per transcription (in completion order with --parallel > 1). Defaults = the board contract
// (language en, no timestamps, beam 5). --debug-dir dumps mel/encoder/first-logits (float32 raw) for the first file.
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "whisper_cpu.h"

static bool read_wav(const char* path, std::vector<float>& pcm) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (b.size() < 44 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4)) return false;
  size_t p = 12;
  int ch = 0, bits = 0, rate = 0;
  while (p + 8 <= b.size()) {
    uint32_t sz;
    std::memcpy(&sz, b.data() + p + 4, 4);
    if (!std::memcmp(b.data() + p, "fmt ", 4)) {
      uint16_t c, bps;
      uint32_t r;
      std::memcpy(&c, b.data() + p + 10, 2);
      std::memcpy(&r, b.data() + p + 12, 4);
      std::memcpy(&bps, b.data() + p + 22, 2);
      ch = c; rate = (int)r; bits = bps;
    } else if (!std::memcmp(b.data() + p, "data", 4)) {
      if (ch != 1 || bits != 16 || rate != 16000) return false;
      size_t n = std::min<size_t>(sz, b.size() - p - 8) / 2;
      pcm.resize(n);
      const int16_t* s = (const int16_t*)(b.data() + p + 8);
      for (size_t i = 0; i < n; ++i) pcm[i] = (float)s[i] / 32768.0f;
      return true;
    }
    p += 8 + sz + (sz & 1);
  }
  return false;
}

static std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
    else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof buf, "\\u%04x", c); o += buf; }
    else o += (char)c;
  }
  return o;
}

static void dump(const std::string& path, const float* p, size_t n) {
  FILE* f = fopen(path.c_str(), "wb");
  fwrite(p, 4, n, f);
  fclose(f);
}

int main(int argc, char** argv) {
  const char* model = nullptr;
  const char* cpus = "";
  const char* debug_dir = nullptr;
  int repeat = 1, timestamps = 0, beam = 0, parallel = 1, cancel_after_ms = -1;
  bool show_segments = false;
  const char* language = "en";
  std::vector<const char*> files;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    else if (!strcmp(argv[i], "--cpus") && i + 1 < argc) cpus = argv[++i];
    else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--debug-dir") && i + 1 < argc) debug_dir = argv[++i];
    else if (!strcmp(argv[i], "--language") && i + 1 < argc) language = argv[++i];
    else if (!strcmp(argv[i], "--timestamps")) timestamps = 1;
    else if (!strcmp(argv[i], "--segments")) show_segments = true;
    else if (!strcmp(argv[i], "--beam") && i + 1 < argc) beam = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--parallel") && i + 1 < argc) parallel = std::max(1, atoi(argv[++i]));
    else if (!strcmp(argv[i], "--cancel-after-ms") && i + 1 < argc) cancel_after_ms = atoi(argv[++i]);
    else files.push_back(argv[i]);
  }
  if (!model) { fprintf(stderr, "usage: whisper_cli --model m.vcw [--cpus list] [--repeat N] [--debug-dir D] wav...\n"); return 2; }
  auto t0 = std::chrono::steady_clock::now();
  vcw_engine* e = vcw_create(model, cpus);
  if (!e) return 1;
  double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "{\"event\":\"loaded\",\"load_ms\":%.1f}\n", load_ms);
  if (debug_dir && !files.empty()) {
    std::vector<float> pcm;
    if (!read_wav(files[0], pcm)) { fprintf(stderr, "bad wav %s\n", files[0]); return 1; }
    std::vector<float> mel(128 * 3000), enc((size_t)1500 * 1280), lg(51866);
    vcw_debug_mel(e, pcm.data(), (int)pcm.size(), mel.data());
    dump(std::string(debug_dir) + "/mel.f32", mel.data(), mel.size());
    vcw_debug_encode(e, mel.data(), enc.data());
    dump(std::string(debug_dir) + "/enc.f32", enc.data(), enc.size());
    vcw_debug_first_logits(e, mel.data(), lg.data());
    dump(std::string(debug_dir) + "/logits0.f32", lg.data(), lg.size());
    fprintf(stderr, "{\"event\":\"debug_dumped\"}\n");
  }
  struct Item { std::string path; int rep; double audio_s; };
  std::vector<Item> items;
  for (int r = 0; r < repeat; ++r)
    for (const char* fpath : files) items.push_back({fpath, r, 0});
  std::mutex mu;
  std::condition_variable cv;
  int inflight = 0;
  struct Ctx { Item* it; std::mutex* mu; std::condition_variable* cv; int* inflight; bool segs; };
  auto cb = [](void* user, uint64_t, const vcw_result* r) {
    Ctx* c = (Ctx*)user;
    std::string seg;
    if (c->segs) {
      seg = ",\"segments\":[";
      for (int i = 0; i < r->n_segments; ++i) {
        const vcw_segment& g = r->segments[i];
        char buf[160];
        snprintf(buf, sizeof buf, "%s{\"start\":%.2f,\"end\":%.2f,\"avg_logprob\":%.6f,\"no_speech_prob\":%.6f,\"text\":\"", i ? "," : "",
                 g.start, g.end, g.avg_logprob, g.no_speech_prob);
        seg += buf + json_escape(std::string(g.text, g.text_len)) + "\"}";
      }
      seg += "]";
    }
    const vcw_stats& st = r->stats;
    std::string text(r->text ? r->text : "", r->text_len);
    {
      std::lock_guard<std::mutex> g(*c->mu);
      printf("{\"file\":\"%s\",\"rep\":%d,\"status\":%d,\"language\":\"%s\",\"audio_s\":%.3f,\"total_ms\":%.1f,\"queue_ms\":%.1f,"
             "\"mel_ms\":%.1f,\"encode_ms\":%.1f,\"decode_ms\":%.1f,\"windows\":%d,\"steps\":%d,\"tokens\":%d,\"text\":\"%s\"%s}\n",
             c->it->path.c_str(), c->it->rep, r->status, r->language ? r->language : "", c->it->audio_s, st.total_ms, st.queue_ms,
             st.mel_ms, st.encode_ms, st.decode_ms, st.segments, st.decode_steps, st.tokens, json_escape(text).c_str(), seg.c_str());
      fflush(stdout);
      --*c->inflight;
    }
    c->cv->notify_all();
  };
  std::vector<Ctx> ctxs(items.size());
  for (size_t k = 0; k < items.size(); ++k) {
    std::vector<float> pcm;
    if (!read_wav(items[k].path.c_str(), pcm)) { fprintf(stderr, "bad wav %s\n", items[k].path.c_str()); return 1; }
    items[k].audio_s = pcm.size() / 16000.0;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return inflight < parallel; });
      ++inflight;
    }
    ctxs[k] = Ctx{&items[k], &mu, &cv, &inflight, timestamps != 0 || show_segments};
    vcw_request rq{};
    rq.pcm = pcm.data();
    rq.n_samples = (int)pcm.size();
    rq.language = strcmp(language, "auto") == 0 ? nullptr : language;
    rq.timestamps = timestamps;
    rq.beam_size = beam;
    char err[256];
    uint64_t id = vcw_submit(e, &rq, cb, &ctxs[k], err, sizeof err);
    if (!id) { fprintf(stderr, "submit failed: %s\n", err); return 1; }
    if (cancel_after_ms >= 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(cancel_after_ms));
      vcw_cancel(e, id);
    }
  }
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return inflight == 0; });
  }
  if (getenv("VCW_PROFILE")) printf("{\"profile\":%s}\n", vcw_profile_json(e));
  vcw_destroy(e);
  return 0;
}
