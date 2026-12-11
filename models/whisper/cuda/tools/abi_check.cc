// vcw_abi_check: golden test of the whisper-turbo CUDA backend through the public C ABI (multimodal.h).
// Loads the plugin, transcribes the dev16 clips (board contract: beam 5, T = 0, no timestamps, English) at
// concurrency 1 and then all at once, and compares every request's tokens (TRANSCRIPT fields_json "tokens") with
// the OpenAI reference's tokens (tools/golden.py golden.jsonl). Exit 0 only if all match at both concurrencies.
//   vcw_abi_check --pack /path/to/pack --lanes config/lanes.json --golden golden16/golden.jsonl \
//                 --fixtures dev16.jsonl
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {

std::string arg(int argc, char** argv, const char* k, const char* d = nullptr) {
  for (int i = 1; i + 1 < argc; ++i)
    if (!std::strcmp(argv[i], k)) return argv[i + 1];
  if (!d) { std::fprintf(stderr, "missing %s\n", k); std::exit(2); }
  return d;
}

// "key": "string" / "key": [ints] from one flat JSON line
std::string jstr(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) return {};
  size_t q = s.find('"', s.find(':', k) + 1);
  size_t e = s.find('"', q + 1);
  return s.substr(q + 1, e - q - 1);
}
std::vector<int> jints(const std::string& s, const char* key) {
  std::vector<int> v;
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) return v;
  size_t a = s.find('[', k), e = s.find(']', a);
  std::stringstream ss(s.substr(a + 1, e - a - 1));
  std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::atoi(t.c_str()));
  return v;
}
std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

struct Req {
  std::string id;
  std::vector<int> tokens;
  int32_t status = -1;
  bool done = false;
};
std::mutex g_mu;
std::condition_variable g_cv;

int32_t on_event(void* user, const mm_event* ev) {
  Req* r = static_cast<Req*>(user);
  std::lock_guard<std::mutex> lk(g_mu);
  if (ev->kind == MM_EVENT_TRANSCRIPT && ev->fields_json) {
    auto t = jints(ev->fields_json, "tokens");
    r->tokens.insert(r->tokens.end(), t.begin(), t.end());
  } else if (ev->kind == MM_EVENT_DONE) {
    r->status = ev->status;
    r->done = true;
    g_cv.notify_all();
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string pack = arg(argc, argv, "--pack"), lanes = arg(argc, argv, "--lanes", "");
  const std::string golden = arg(argc, argv, "--golden"), fixtures = arg(argc, argv, "--fixtures");
  std::map<std::string, std::vector<int>> gold;
  {
    std::ifstream f(golden);
    for (std::string l; std::getline(f, l);) if (!l.empty()) gold[jstr(l, "id")] = jints(l, "tokens");
  }
  std::vector<std::pair<std::string, std::string>> clips;  // id, wav bytes
  {
    const std::string base = fixtures.substr(0, fixtures.find_last_of('/') + 1);
    std::ifstream f(fixtures);
    for (std::string l; std::getline(f, l);) {
      if (l.empty()) continue;
      std::string p = jstr(l, "audio_path");
      if (p.empty()) p = jstr(l, "resolved_audio_path");
      if (!p.empty() && p[0] != '/') p = base + p;
      clips.emplace_back(jstr(l, "id"), slurp(p));
    }
  }
  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CUDA;
  if (!lanes.empty()) cfg.lanes_json = lanes.c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) { std::fprintf(stderr, "engine: %s\n", err.message); return 1; }
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "whisper-turbo";
  d.pack = pack.c_str();
  d.options_json = "{\"default_language\":\"en\",\"fallback\":false,\"condition_on_previous_text\":false}";
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &err) != MM_OK) { std::fprintf(stderr, "load: %s\n", err.message); return 1; }
  int failures = 0;
  for (int pass = 0; pass < 2; ++pass) {  // pass 0: one at a time; pass 1: all in flight together
    std::vector<Req> reqs(clips.size());
    size_t next = 0;
    auto submit = [&](size_t k) {
      reqs[k].id = clips[k].first;
      mm_asr_params p{};
      p.struct_size = sizeof(p);
      p.model = model;
      p.audio = clips[k].second.data();
      p.audio_len = clips[k].second.size();
      p.input = MM_AUDIO_IN_ENCODED;
      p.audio_format = "wav";
      p.language = "en";
      p.task = MM_ASR_TRANSCRIBE;
      p.timestamps = MM_TIMESTAMPS_NONE;
      p.on_event = on_event;
      p.on_event_user = &reqs[k];
      mm_request_id id = 0;
      if (mm_asr_submit(eng, &p, &id, &err) != MM_OK) {
        std::fprintf(stderr, "submit %s: %s\n", clips[k].first.c_str(), err.message);
        std::lock_guard<std::mutex> lk(g_mu);
        reqs[k].done = true;
      }
    };
    if (pass == 0) {
      for (next = 0; next < clips.size(); ++next) {
        submit(next);
        std::unique_lock<std::mutex> lk(g_mu);
        g_cv.wait(lk, [&] { return reqs[next].done; });
      }
    } else {
      for (size_t k = 0; k < clips.size(); ++k) submit(k);
      std::unique_lock<std::mutex> lk(g_mu);
      g_cv.wait(lk, [&] { for (auto& r : reqs) if (!r.done) return false; return true; });
    }
    int same = 0;
    for (auto& r : reqs) {
      const bool ok = r.status == MM_OK && gold.count(r.id) && gold[r.id] == r.tokens;
      same += ok;
      if (!ok) std::fprintf(stderr, "pass %d DIFF %s status %d\n", pass, r.id.c_str(), r.status);
    }
    std::printf("{\"pass\": \"%s\", \"clips\": %zu, \"token_identical\": %d}\n", pass ? "concurrent" : "sequential",
                reqs.size(), same);
    failures += (int)reqs.size() - same;
  }
  mm_engine_destroy(eng);
  std::printf("%s\n", failures ? "VCW_ABI_CHECK FAIL" : "VCW_ABI_CHECK PASS");
  return failures ? 1 : 0;
}
