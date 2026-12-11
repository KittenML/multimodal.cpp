// vcw_plugin_test: whisper-turbo (cpu-avx2) golden test through the public ABI only (multimodal.h -> libmultimodal).
//   vcw_plugin_test PACK LANES_JSON GOLDEN.jsonl AUDIO_DIR [CPUS]
// GOLDEN rows {"id", "text"} = OpenAI whisper transcribe() FP32 @86098128 transcripts (board flags); audio is
// AUDIO_DIR/<id>.wav (16 kHz mono PCM16, the board's asr.prepare_data output). Checks, all through mm_asr_submit:
//  1. board contract (language en, no timestamps, beam 5): every transcript byte-identical to the golden, with all
//     requests in flight at once (cross-request batching must not change bytes);
//  2. segment timestamps: at least one TRANSCRIPT event per request, t0 <= t1 within the audio;
//  3. cancel right after submit -> DONE(MM_ERR_CANCELLED) exactly once;
//  4. unsupported parameters fail closed synchronously (temperature 0.4, word timestamps).
// Exit 0 = PASS. Without arguments (ctest on a host without the pack) it prints SKIP and returns 77.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {

struct Req {
  std::mutex m;
  std::condition_variable cv;
  bool done = false;
  int status = -1, done_events = 0, transcripts = 0;
  std::string text;
  bool ts_ok = true;
  double audio_ms = 0;
};

int32_t on_event(void* user, const mm_event* ev) {
  Req* r = static_cast<Req*>(user);
  std::lock_guard<std::mutex> lk(r->m);
  if (ev->kind == MM_EVENT_TRANSCRIPT) {
    ++r->transcripts;
    if (ev->text) r->text += ev->text;
    if (ev->t0_ms < 0 || ev->t1_ms < ev->t0_ms || ev->t1_ms > r->audio_ms + 20) r->ts_ok = false;
  } else if (ev->kind == MM_EVENT_DONE) {
    ++r->done_events;
    r->status = ev->status;
    r->done = true;
    r->cv.notify_all();
  }
  return 0;
}

std::string json_str(const std::string& line, const char* key) {
  const std::string k = std::string("\"") + key + "\": \"";
  size_t p = line.find(k);
  if (p == std::string::npos) return {};
  p += k.size();
  std::string out;
  for (; p < line.size() && line[p] != '"'; ++p) {
    if (line[p] == '\\' && p + 1 < line.size()) {
      ++p;
      if (line[p] == 'u' && p + 4 < line.size()) {  // \uXXXX (BMP) -> UTF-8
        const unsigned cp = std::stoul(line.substr(p + 1, 4), nullptr, 16);
        p += 4;
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
        else { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
        continue;
      }
      out += line[p] == 'n' ? '\n' : line[p];
    } else {
      out += line[p];
    }
  }
  return out;
}

bool read_file(const std::string& p, std::vector<uint8_t>* out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), {});
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::printf("SKIP: vcw_plugin_test PACK LANES_JSON GOLDEN.jsonl AUDIO_DIR [CPUS]\n");
    return 77;
  }
  const std::string pack = argv[1], lanes = argv[2], golden = argv[3], dir = argv[4];
  const std::string cpus = argc > 5 ? argv[5] : "auto";
  mm_engine_config c{};
  c.struct_size = sizeof c;
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  c.lanes_json = lanes.c_str();
  mm_engine* eng = nullptr;
  mm_error e{};
  if (mm_engine_create(&c, &eng, &e) != MM_OK) { std::printf("FAIL engine_create: %s\n", e.message); return 1; }
  const std::string opts = "{\"cpus\": \"" + cpus + "\"}";
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "whisper-turbo";
  d.pack = pack.c_str();
  d.options_json = opts.c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &e) != MM_OK) { std::printf("FAIL model_load: %s\n", e.message); return 1; }

  std::vector<std::pair<std::string, std::string>> gold;
  {
    std::ifstream f(golden);
    for (std::string l; std::getline(f, l);)
      if (!l.empty()) gold.push_back({json_str(l, "id"), json_str(l, "text")});
  }
  int fails = 0;
  auto submit = [&](const std::vector<uint8_t>& wav, Req* r, int ts, double temp, mm_request_id* id) {
    mm_asr_params p{};
    p.struct_size = sizeof p;
    p.model = model;
    p.audio = wav.data();
    p.audio_len = wav.size();
    p.input = MM_AUDIO_IN_ENCODED;
    p.audio_format = "wav";
    p.language = "en";
    p.timestamps = ts;
    p.temperature = temp;
    p.on_event = on_event;
    p.on_event_user = r;
    r->audio_ms = (wav.size() - 44) / 32.0;
    mm_error ee{};
    return mm_asr_submit(eng, &p, id, &ee);
  };
  auto wait = [](Req* r) {
    std::unique_lock<std::mutex> lk(r->m);
    r->cv.wait(lk, [&] { return r->done; });
  };
  // 1. board contract, all in flight
  std::vector<std::vector<uint8_t>> wavs(gold.size());
  std::vector<Req> reqs(gold.size());
  std::vector<mm_request_id> ids(gold.size());
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < gold.size(); ++i) {
    if (!read_file(dir + "/" + gold[i].first + ".wav", &wavs[i])) { std::printf("FAIL missing %s\n", gold[i].first.c_str()); return 1; }
    if (submit(wavs[i], &reqs[i], MM_TIMESTAMPS_NONE, 0.0, &ids[i]) != MM_OK) { std::printf("FAIL submit %zu\n", i); return 1; }
  }
  int same = 0;
  for (size_t i = 0; i < gold.size(); ++i) {
    wait(&reqs[i]);
    const bool ok = reqs[i].status == MM_OK && reqs[i].text == gold[i].second && reqs[i].done_events == 1;
    same += ok;
    if (!ok) std::printf("DIFF %s: \"%s\" vs \"%s\"\n", gold[i].first.c_str(), reqs[i].text.c_str(), gold[i].second.c_str());
    mm_release(eng, ids[i]);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("{\"check\":\"board_contract\",\"identical\":%d,\"n\":%zu,\"wall_s\":%.1f}\n", same, gold.size(), secs);
  fails += same != (int)gold.size();
  // 2. segment timestamps on the first 4
  int ts_ok = 0;
  const size_t nts = std::min<size_t>(4, gold.size());
  std::vector<Req> treq(nts);
  for (size_t i = 0; i < nts; ++i) {
    mm_request_id id;
    if (submit(wavs[i], &treq[i], MM_TIMESTAMPS_SEGMENT, 0.0, &id) != MM_OK) { ++fails; continue; }
    wait(&treq[i]);
    ts_ok += treq[i].status == MM_OK && treq[i].transcripts >= 1 && treq[i].ts_ok;
    mm_release(eng, id);
  }
  std::printf("{\"check\":\"segment_timestamps\",\"ok\":%d,\"n\":%zu}\n", ts_ok, nts);
  fails += ts_ok != (int)nts;
  // 3. cancel
  {
    Req r;
    mm_request_id id;
    submit(wavs[0], &r, MM_TIMESTAMPS_NONE, 0.0, &id);
    mm_cancel(eng, id, MM_CANCEL_REQUEST);
    wait(&r);
    const bool ok = r.status == MM_ERR_CANCELLED && r.done_events == 1;
    std::printf("{\"check\":\"cancel\",\"status\":%d,\"ok\":%s}\n", r.status, ok ? "true" : "false");
    fails += !ok;
    mm_release(eng, id);
  }
  // 4. fail closed
  {
    Req r1, r2;
    mm_request_id id;
    const int a = submit(wavs[0], &r1, MM_TIMESTAMPS_NONE, 0.4, &id);
    const int b = submit(wavs[0], &r2, MM_TIMESTAMPS_WORD, 0.0, &id);
    const bool ok = a == MM_ERR_UNSUPPORTED && b == MM_ERR_UNSUPPORTED;
    std::printf("{\"check\":\"fail_closed\",\"temperature\":%d,\"word_ts\":%d,\"ok\":%s}\n", a, b, ok ? "true" : "false");
    fails += !ok;
  }
  mm_engine_destroy(eng);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
