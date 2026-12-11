// indic_vc_cli: the Multimodal.cpp arm of the indic-phone harness, through the PUBLIC C ABI only (multimodal.h, libmultimodal):
// mm_engine_create -> mm_model_load("indic-conformer", pack) -> mm_asr_submit per clip (PCM s16, 16 kHz, METRICS) ->
// TRANSCRIPT / METRICS / DONE events via the per-request callback. One fresh process = one configuration.
// Prints the same JSON lines as indic_phone_cli (load, req, summary), so the lane analysis scripts read both.
//   indic_vc_cli --pack DIR --fixtures F.bin [--warm 2] [--timed 24] [--threads N] [--cores 7,6,0-5] [--spin-us 300]
//                [--gemm 0|12|16] [--lang hi] [--decoder ctc|rnnt] [--label L] [--loop-s S] [--lane android-arm64]
//                [--sha256 HEX] [--revision REV] [--words] [--pcm-rate 16000 (fixtures at another rate are resampled in-process)]
// Request ms = submit -> DONE (engine + publisher overhead included). RTF = sum(request ms) / sum(audio ms) over the
// timed requests (back to back, c1). Memory: VmHWM from /proc/self/status (the lane's only memory metric).
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
struct Clip { std::string id; std::vector<int16_t> pcm; };
std::vector<Clip> read_fixtures(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
  char magic[4]; uint32_t n;
  f.read(magic, 4); f.read((char*)&n, 4);
  if (std::memcmp(magic, "IPHF", 4)) { std::fprintf(stderr, "bad fixture file\n"); std::exit(2); }
  std::vector<Clip> out(n);
  for (auto& c : out) {
    uint32_t l, s;
    f.read((char*)&l, 4); c.id.resize(l); f.read(&c.id[0], l);
    f.read((char*)&s, 4); c.pcm.resize(s); f.read((char*)c.pcm.data(), (std::streamsize)s * 2);
  }
  return out;
}
std::string status_field(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind(key, 0) == 0) {
      size_t p = line.find_first_of("0123456789");
      return p == std::string::npos ? "" : line.substr(p, line.find(' ', p) - p);
    }
  return "";
}
std::string freqs() {
  std::string s;
  for (int c = 0; c < 16; ++c) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/scaling_cur_freq");
    if (!f) break;
    long v = 0; f >> v;
    s += (c ? "," : "") + std::to_string(v / 1000);
  }
  return s;
}
std::string jesc(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '"' || ch == '\\') { o.push_back('\\'); o.push_back((char)ch); }
    else if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
    else o.push_back((char)ch);
  }
  return o;
}
// Pulls one number / string field out of the METRICS JSON (flat object written by the plugin).
std::string jfield(const std::string& js, const char* key) {
  const std::string k = std::string("\"") + key + "\":";
  size_t p = js.find(k);
  if (p == std::string::npos) return "";
  p += k.size();
  if (js[p] == '"') { size_t e = js.find('"', p + 1); return js.substr(p + 1, e - p - 1); }
  size_t e = js.find_first_of(",}", p);
  return js.substr(p, e - p);
}

struct Req {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int32_t status = 0;
  std::string text, metrics, words, error;
};
int32_t on_event(void* user, const mm_event* ev) {
  Req* r = static_cast<Req*>(user);
  std::lock_guard<std::mutex> lk(r->mu);
  if (ev->kind == MM_EVENT_TRANSCRIPT && ev->text) {
    r->text += ev->text;
    if (ev->fields_json) r->words = ev->fields_json;
  } else if (ev->kind == MM_EVENT_METRICS && ev->fields_json) {
    r->metrics = ev->fields_json;
  } else if (ev->kind == MM_EVENT_DONE) {
    r->status = ev->status;
    if (ev->error) r->error = ev->error->message;
    r->done = true;
    r->cv.notify_all();
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    k = k.substr(2);
    if (k == "words" || k == "profile") a[k] = "1";
    else if (i + 1 < argc) a[k] = argv[++i];
  }
  auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
  const std::string pack = get("pack", "."), label = get("label", "vc"), lang = get("lang", "hi");
  const std::string lane = get("lane", "android-arm64"), decoder = get("decoder", "ctc");
  const int warm = std::atoi(get("warm", "2").c_str()), timed = std::atoi(get("timed", "12").c_str());
  const double loop_s = std::atof(get("loop-s", "0").c_str());
  auto clips = read_fixtures(get("fixtures", "fixtures.bin"));
  if ((int)clips.size() < 1 + warm + (timed > 0 ? 1 : 0)) { std::fprintf(stderr, "not enough clips\n"); return 2; }

  std::string opts = "{";
  auto add = [&](const std::string& kv) { opts += (opts.size() > 1 ? "," : "") + kv; };
  if (a.count("threads")) add("\"threads\":" + a["threads"]);
  if (a.count("cores")) add("\"cores\":\"" + a["cores"] + "\"");
  if (a.count("spin-us")) add("\"spin_us\":" + a["spin-us"]);
  if (a.count("gemm")) add("\"gemm\":" + a["gemm"]);
  if (a.count("profile")) add("\"profile\":true");
  add("\"language\":\"" + lang + "\"");
  opts += "}";

  const double tl0 = now_ms();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  cfg.lane = lane.c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) {
    std::fprintf(stderr, "mm_engine_create: %s\n", err.message);
    return 1;
  }
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "indic-conformer";
  d.pack = pack.c_str();
  d.options_json = opts.c_str();
  const std::string sha = get("sha256", ""), rev = get("revision", "");
  if (!sha.empty()) d.sha256 = sha.c_str();
  if (!rev.empty()) d.revision = rev.c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &err) != MM_OK) {
    std::fprintf(stderr, "mm_model_load: %s\n", err.message);
    mm_engine_destroy(eng);
    return 1;
  }
  const double load_ms = now_ms() - tl0;
  mm_model_info info{};
  info.struct_size = sizeof info;
  mm_model_info_get(eng, model, &info);
  std::printf("{\"kind\":\"load\",\"label\":\"%s\",\"arm\":\"vc\",\"backend\":\"%s\",\"lane\":\"%s\",\"options\":%s,"
              "\"build\":%s,\"load_ms\":%.1f,\"vmhwm_kb\":%s,\"vmrss_kb\":%s}\n",
              label.c_str(), info.backend, info.lane, opts.c_str(), mm_build_info(), load_ms,
              status_field("VmHWM").c_str(), status_field("VmRSS").c_str());
  std::fflush(stdout);
  const std::string control = "{\"decoder\":\"" + decoder + "\"}";
  const int pcm_rate = std::atoi(get("pcm-rate", "16000").c_str());  // fixture PCM rate (the plugin resamples)
  double sum_ms = 0, sum_audio = 0, sum_enc = 0;
  int n_timed = 0, failures = 0;
  std::string last_metrics;
  std::string f0, f1;
  auto one = [&](const Clip& c, const char* phase, int idx) {
    Req r;
    mm_asr_params p{};
    p.struct_size = sizeof p;
    p.flags = MM_REQ_METRICS;
    p.model = model;
    p.audio = c.pcm.data();
    p.audio_len = c.pcm.size() * 2;
    p.input = MM_AUDIO_IN_PCM_S16;
    p.sample_rate = pcm_rate;
    p.language = lang.c_str();
    p.task = MM_ASR_TRANSCRIBE;
    p.timestamps = a.count("words") ? MM_TIMESTAMPS_WORD : MM_TIMESTAMPS_NONE;
    p.control_json = control.c_str();
    p.on_event = &on_event;
    p.on_event_user = &r;
    mm_request_id id = 0;
    const double t0 = now_ms();
    if (mm_asr_submit(eng, &p, &id, &err) != MM_OK) {
      std::fprintf(stderr, "mm_asr_submit: %s\n", err.message);
      ++failures;
      return;
    }
    {
      std::unique_lock<std::mutex> lk(r.mu);
      r.cv.wait(lk, [&] { return r.done; });
    }
    const double ms = now_ms() - t0;
    mm_release(eng, id);
    if (r.status != MM_OK) {
      std::fprintf(stderr, "request %s failed: %d %s\n", c.id.c_str(), r.status, r.error.c_str());
      ++failures;
    }
    const double audio_ms = c.pcm.size() * 1000.0 / pcm_rate;
    last_metrics = r.metrics;
    const std::string fe = jfield(r.metrics, "frontend_ms"), enc = jfield(r.metrics, "encoder_ms"),
                      dec = jfield(r.metrics, "decode_ms"), T = jfield(r.metrics, "frames"), h = jfield(r.metrics, "enc_hash"),
                      q = jfield(r.metrics, "queue_ms");
    std::printf("{\"kind\":\"req\",\"label\":\"%s\",\"phase\":\"%s\",\"i\":%d,\"id\":\"%s\",\"audio_ms\":%.1f,\"ms\":%.2f,"
                "\"fe\":%s,\"enc\":%s,\"dec\":%s,\"q\":%s,\"T\":%s,\"h\":\"%s\",\"status\":%d,\"text\":\"%s\"%s%s}\n",
                label.c_str(), phase, idx, c.id.c_str(), audio_ms, ms, fe.empty() ? "0" : fe.c_str(), enc.empty() ? "0" : enc.c_str(),
                dec.empty() ? "0" : dec.c_str(), q.empty() ? "0" : q.c_str(), T.empty() ? "0" : T.c_str(), h.c_str(), r.status,
                jesc(r.text).c_str(), r.words.empty() ? "" : ",\"fields\":", r.words.c_str());
    std::fflush(stdout);
    if (!std::strcmp(phase, "timed")) { sum_ms += ms; sum_audio += audio_ms; sum_enc += std::atof(enc.c_str()); ++n_timed; }
  };
  one(clips[0], "cold", 0);
  for (int i = 0; i < warm; ++i) one(clips[1 + i], "warm", 1 + i);
  f0 = freqs();
  const double tb = now_ms();
  do {
    for (int i = 0; i < timed && 1 + warm + i < (int)clips.size(); ++i) one(clips[1 + warm + i], "timed", 1 + warm + i);
  } while (loop_s > 0 && now_ms() - tb < loop_s * 1000.0);
  f1 = freqs();
  if (!last_metrics.empty() && last_metrics.find("profile_ms") != std::string::npos)
    std::printf("{\"kind\":\"profile\",\"label\":\"%s\",\"metrics\":%s}\n", label.c_str(), last_metrics.c_str());
  std::string mj(4096, '\0');
  size_t len = 0;
  if (mm_models_json(eng, &mj[0], mj.size(), &len) == MM_OK) mj.resize(len ? len - 1 : 0); else mj = "[]";
  std::printf("{\"kind\":\"summary\",\"label\":\"%s\",\"arm\":\"vc\",\"n_timed\":%d,\"failures\":%d,\"sum_ms\":%.1f,"
              "\"sum_audio_ms\":%.1f,\"rtf\":%.5f,\"enc_rtf\":%.5f,\"load_ms\":%.1f,\"vmhwm_kb\":%s,\"freq_start\":\"%s\","
              "\"freq_end\":\"%s\",\"models\":%s}\n",
              label.c_str(), n_timed, failures, sum_ms, sum_audio, sum_audio > 0 ? sum_ms / sum_audio : 0.0,
              sum_audio > 0 ? sum_enc / sum_audio : 0.0, load_ms, status_field("VmHWM").c_str(), f0.c_str(), f1.c_str(),
              mj.c_str());
  std::fflush(stdout);
  mm_model_unload(eng, model);
  mm_engine_destroy(eng);
  return failures ? 1 : 0;
}
