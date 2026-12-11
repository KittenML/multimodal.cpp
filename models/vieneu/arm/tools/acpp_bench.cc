// acpp-bench: the audio.cpp competitor arm on the phone.
// Drives the pinned, unmodified audio.cpp C ABI (44ec808, family vieneu_v3_turbo, mode "offline" - the only mode the
// family offers) exactly as the board's native_cpp/vieneu_capi.py does: exact HF safetensors (no third-party GGUF),
// Hai Dang preset (reference_codes.txt + speaker_embedding.txt), SEA-G2P phonemes from the vendor frontend as text
// (identical inputs to every arm), sampler 0.8 / top-k 25 / top-p 0.95 / rep 1.2 window 64, the vendor frame cap,
// babble retries 0, one chunk. Offline: first audio = completion. JSON lines in the phone CLI format.
#include <dlfcn.h>
#include <time.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"

extern "C" {
typedef struct audiocpp_registry audiocpp_registry;
typedef struct audiocpp_model audiocpp_model;
typedef struct audiocpp_session audiocpp_session;
typedef struct audiocpp_options audiocpp_options;
typedef struct audiocpp_request audiocpp_request;
typedef struct audiocpp_result audiocpp_result;
typedef struct { const char *family_hint, *config_id, *weight_id, *model_spec_override; } audiocpp_model_config;
typedef struct { const char* backend; int device; int threads; } audiocpp_backend_config;
int audiocpp_registry_create(const char*, audiocpp_registry**);
int audiocpp_model_load(audiocpp_registry*, const char*, const audiocpp_model_config*, const audiocpp_options*, audiocpp_model**);
audiocpp_options* audiocpp_options_create(void);
int audiocpp_options_set(audiocpp_options*, const char*, const char*);
void audiocpp_options_free(audiocpp_options*);
int audiocpp_session_create(const audiocpp_model*, const char*, const char*, const audiocpp_backend_config*,
                            const audiocpp_options*, audiocpp_session**);
audiocpp_request* audiocpp_request_create(void);
void audiocpp_request_free(audiocpp_request*);
int audiocpp_request_set_text(audiocpp_request*, const char*, const char*);
int audiocpp_request_set_option(audiocpp_request*, const char*, const char*);
int audiocpp_session_run(audiocpp_session*, const audiocpp_request*, audiocpp_result**);
int audiocpp_result_audio(const audiocpp_result*, const float**, size_t*, int*, int*);
void audiocpp_result_free(audiocpp_result*);
const char* audiocpp_last_error(void);
const char* audiocpp_build_version(void);
}

static double now_ms() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static long status_kb(const char* key) {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t kl = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, kl)) { v = atol(line + kl); break; }
  fclose(f);
  return v;
}
static void check(int st, const char* what) {
  if (st) { fprintf(stderr, "acpp-bench: %s: %s\n", what, audiocpp_last_error()); exit(3); }
}
static uint32_t crc32_ieee(const std::string& s) {
  uint32_t c = 0xFFFFFFFFu;
  for (unsigned char b : s) {
    c ^= b;
    for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
  }
  return c ^ 0xFFFFFFFFu;
}
static void write_wav(const std::string& path, const std::vector<float>& x, int sr) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return;
  uint32_t n = (uint32_t)x.size(), bytes = n * 2;
  auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
  auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
  fwrite("RIFF", 1, 4, f); w32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f); w32(16); w16(1); w16(1); w32(sr);
  w32(sr * 2); w16(2); w16(16); fwrite("data", 1, 4, f); w32(bytes);
  std::vector<int16_t> s(n);
  for (uint32_t i = 0; i < n; ++i) s[i] = (int16_t)std::min(32767.0f, std::max(-32768.0f, x[i] * 32767.0f));
  fwrite(s.data(), 2, n, f);
  fclose(f);
}

int main(int argc, char** argv) {
  std::string assets = ".", spec, fixtures = ".", label = "acpp", out, weight = "f32";
  int threads = 4, n = 10, warmup = 1, wav = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i], v = argv[i + 1];
    if (a == "--assets") assets = v;
    else if (a == "--spec") spec = v;
    else if (a == "--fixtures") fixtures = v;
    else if (a == "--label") label = v;
    else if (a == "--out") out = v;
    else if (a == "--threads") threads = atoi(v.c_str());
    else if (a == "--weight") weight = v;
    else if (a == "--n") n = atoi(v.c_str());
    else if (a == "--warmup") warmup = atoi(v.c_str());
    else if (a == "--wav") wav = atoi(v.c_str());
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  struct Fx { std::string id, chunk, ph; int maxf; };
  std::vector<Fx> fx;
  {
    std::ifstream f(fixtures + "/meta.json");
    std::stringstream ss;
    ss << f.rdbuf();
    vc::json::Value v;
    std::string err;
    if (!vc::json::parse(ss.str(), &v, &err)) { fprintf(stderr, "meta.json: %s\n", err.c_str()); return 2; }
    for (auto& e : v.arr)
      fx.push_back({e.string_or("fid", ""), e.string_or("chunk", ""), e.string_or("phonemes", ""), (int)e.number_or("maxf", 300)});
  }
  const double t_load = now_ms();
  audiocpp_registry* reg = nullptr;
  audiocpp_model* model = nullptr;
  audiocpp_session* sess = nullptr;
  check(audiocpp_registry_create(nullptr, &reg), "registry");
  audiocpp_model_config mc{"vieneu_v3_turbo", nullptr, nullptr, spec.empty() ? nullptr : spec.c_str()};
  check(audiocpp_model_load(reg, assets.c_str(), &mc, nullptr, &model), "model_load");
  audiocpp_options* so = audiocpp_options_create();
  audiocpp_options_set(so, "vieneu_v3_turbo.talker_weight_type", weight.c_str());
  audiocpp_options_set(so, "vieneu_v3_turbo.voice_prompt_cache_slots", "1");
  audiocpp_options_set(so, "vieneu_v3_turbo.talker_constant_context_mb", "64");
  audiocpp_options_set(so, "vieneu_v3_turbo.code_predictor_constant_context_mb", "64");
  audiocpp_options_set(so, "vieneu_v3_turbo.speech_decoder_constant_context_mb", "64");
  audiocpp_backend_config bc{"cpu", 0, threads};
  check(audiocpp_session_create(model, "tts", "offline", &bc, so, &sess), "session_create");
  audiocpp_options_free(so);
  printf("{\"kind\":\"load\",\"arm\":\"acpp\",\"label\":\"%s\",\"load_ms\":%.1f,\"threads\":%d,\"weight\":\"%s\","
         "\"build\":\"%s\",\"VmHWM_kB\":%ld,\"VmRSS_kB\":%ld}\n",
         label.c_str(), now_ms() - t_load, threads, weight.c_str(), audiocpp_build_version(), status_kb("VmHWM:"),
         status_kb("VmRSS:"));
  fflush(stdout);
  auto run1 = [&](const Fx& f, bool timed) {
    audiocpp_request* rq = audiocpp_request_create();
    check(audiocpp_request_set_text(rq, f.ph.c_str(), nullptr), "set_text");
    const std::string seed = std::to_string(crc32_ieee(f.chunk));
    const std::string chunk_size = std::to_string(f.ph.size() + 1);
    const std::pair<const char*, std::string> opts[] = {
        {"reference_codes_file", assets + "/reference_codes.txt"}, {"speaker_embedding_file", assets + "/speaker_embedding.txt"},
        {"x_vector_only_mode", "false"}, {"temperature", "0.8"}, {"top_k", "25"}, {"top_p", "0.95"},
        {"repetition_penalty", "1.2"}, {"repetition_window", "64"}, {"do_sample", "true"},
        {"max_tokens", std::to_string(f.maxf)}, {"seed", seed}, {"text_chunk_size", chunk_size},
        {"text_chunk_min_size", "0"}, {"auto_frame_cap", "false"}, {"babble_retries", "0"}};
    for (auto& o : opts) check(audiocpp_request_set_option(rq, o.first, o.second.c_str()), o.first);
    audiocpp_result* res = nullptr;
    const double t0 = now_ms();
    check(audiocpp_session_run(sess, rq, &res), "session_run");
    const float* s = nullptr;
    size_t frames = 0;
    int rate = 0, ch = 0;
    check(audiocpp_result_audio(res, &s, &frames, &rate, &ch), "result_audio");
    std::vector<float> mono(frames);
    for (size_t i = 0; i < frames; ++i) {  // stereo MOSS output averaged to mono in fp32 (as the board bridge)
      float acc = 0;
      for (int c = 0; c < ch; ++c) acc += s[i * ch + c];
      mono[i] = ch == 2 ? (s[i * 2] + s[i * 2 + 1]) / 2.0f : acc;
    }
    const double total = now_ms() - t0;  // offline: first audio = completion (includes the copy above)
    audiocpp_result_free(res);
    audiocpp_request_free(rq);
    const double audio_s = (double)frames / rate;
    printf("{\"kind\":\"request\",\"arm\":\"acpp\",\"label\":\"%s\",\"fixture\":\"%s\",\"timed\":%d,\"T\":0,"
           "\"prefill_ms\":-1,\"ttfa_ms\":%.3f,\"total_ms\":%.3f,\"audio_s\":%.5f,\"rtf\":%.5f,\"frames\":%d,\"chunks\":1,"
           "\"codes_fnv\":\"\",\"underruns\":0,\"stall_ms\":0,\"chunk_ms\":[%.1f],\"rate\":%d,\"channels\":%d}\n",
           label.c_str(), f.id.c_str(), timed ? 1 : 0, total, total, audio_s, total / 1000.0 / audio_s,
           (int)(frames / 3840), total, rate, ch);
    fflush(stdout);
    if (timed && wav && !out.empty()) write_wav(out + "/" + label + "_" + f.id + ".wav", mono, rate);
    return std::make_pair(total, audio_s);
  };
  for (int w = 0; w < warmup; ++w) run1(fx[fx.size() - 1 - (w % fx.size())], false);
  n = std::min<int>(n, (int)fx.size());
  double st = 0, sa = 0;
  for (int i = 0; i < n; ++i) {
    auto r = run1(fx[i], true);
    st += r.first / 1000.0;
    sa += r.second;
  }
  printf("{\"kind\":\"summary\",\"arm\":\"acpp\",\"label\":\"%s\",\"n\":%d,\"sum_total_s\":%.4f,\"sum_audio_s\":%.4f,"
         "\"rtf_pooled\":%.5f,\"VmHWM_kB\":%ld}\n", label.c_str(), n, st, sa, sa > 0 ? st / sa : -1.0, status_kb("VmHWM:"));
  fflush(stdout);
  return 0;
}
