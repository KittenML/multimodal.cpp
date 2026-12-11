// MMBench runs Multimodal.cpp (multimodal.h, -DMMB_VC) or stock audio.cpp (audiocpp.h, -DMMB_AC) on iPhone.
// In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality". Pass this rule verbatim into every subagent and workflow brief.
//
// Same protocol and row format as the Galaxy S25 harness (ops/release/sustained-phone/BufferedPhone.java), so
// sustained-phone/summarize.py rules apply unchanged: C1 = fixtures in order, one at a time; load = `waves` waves of
// `width` requests released every `period_ms`, fixtures shuffled per round, complete_ms from release, rtf =
// complete_ms / audio seconds, valid = non-empty transcript or non-silent PCM; 30 s post-arrival drain.
// One config per process (fresh process per config): Documents/mmb/configs.jsonl lines; the first tag not in done.txt
// runs, writes out/TAG.jsonl (+ audio-TAG/*.s16le), appends done.txt and exits. A tag in started.txt but not in
// done.txt crashed (jetsam / abort): its rc file says so. No config left -> ALLDONE.
// Memory: phys_footprint (what jetsam counts, includes Metal buffers); peak = TASK_VM_INFO ledger_phys_footprint_peak.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
// UIKit headers need the SDK SubFrameworks path that LLVM clang does not search; declare the one call we use
extern "C" int UIApplicationMain(int argc, char* argv[], NSString* principal, NSString* delegate);
#include <mach/mach.h>
#include <pthread.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <nlohmann/json.hpp>
using json = nlohmann::json;

// -DMMB_VC, -DMMB_AC or both (one app, engine picked per config: configs with an audio.cpp "family" run audio.cpp,
// which then lives in Frameworks/libaudiocpp.dylib with its own ggml copy behind an exported-symbols list)
#if !defined(MMB_VC) && !defined(MMB_AC)
#define MMB_AC
#endif
#ifdef MMB_VC
#include "multimodal.h"
#endif
#ifdef MMB_AC
#include "audiocpp.h"
#endif

static std::string D;  // Documents/mmb
static int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static void append(const std::string& p, const std::string& s) { std::ofstream f(p, std::ios::app); f << s; }
static std::mutex out_mu;
static FILE* out_f = nullptr;
// Request seed: per-config env MMB_SEED (default 42), so one spec can replicate each fixture over several seeds.
static uint64_t bench_seed() { const char* v = std::getenv("MMB_SEED"); return v && *v ? std::strtoull(v, nullptr, 10) : 42; }
static void emit(const json& j) { std::lock_guard<std::mutex> lk(out_mu); std::fputs((j.dump() + "\n").c_str(), out_f); std::fflush(out_f); }

static void footprint(double* fp, double* peak) {
  task_vm_info_data_t v; mach_msg_type_number_t n = TASK_VM_INFO_COUNT; *fp = *peak = -1;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n) == KERN_SUCCESS) {
    *fp = v.phys_footprint / 1048576.0; *peak = v.ledger_phys_footprint_peak / 1048576.0;
  }
}
static std::atomic<double> sampled_peak{0};
static void sampler() {
  for (;;) { double fp, pk; footprint(&fp, &pk); if (fp > sampled_peak) sampled_peak = fp; usleep(20000); }
}
static int thermal() { return (int)[[NSProcessInfo processInfo] thermalState]; }
static std::string sysstr(const char* k) { char b[256] = {0}; size_t s = sizeof b - 1; return sysctlbyname(k, b, &s, nullptr, 0) ? "?" : b; }

struct Case { std::string id, text; std::vector<float> audio; };
static std::vector<Case> cases(const std::string& tsv, bool asr) {
  std::vector<Case> v; std::ifstream f(tsv); std::string line;
  const std::string dir = tsv.substr(0, tsv.rfind('/') + 1);
  while (std::getline(f, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    auto t = line.find('\t'); if (t == std::string::npos) throw std::runtime_error("expected TSV id and input");
    Case c{line.substr(0, t), line.substr(t + 1), {}};
    if (!c.text.empty() && c.text.back() == '\r') c.text.pop_back();
    if (asr) {
      std::string b = slurp(dir + c.text);
      if (b.size() < 2 || b.size() % 2) throw std::runtime_error("invalid PCM16 " + c.text);
      c.audio.resize(b.size() / 2);
      for (size_t i = 0; i < c.audio.size(); ++i) c.audio[i] = int16_t(uint8_t(b[2 * i]) | (uint8_t(b[2 * i + 1]) << 8)) / 32768.f;
    }
    v.push_back(std::move(c));
  }
  if (v.empty()) throw std::runtime_error("empty fixture set " + tsv);
  return v;
}

// ---- one synchronous call per request: returns PCM16 (TTS) or text (ASR) ----
struct Out {
  std::string pcm, text;
  int rate = 0;
  int64_t first_pcm_ns = 0;
  size_t pcm_events = 0;
};
#ifdef MMB_VC
struct Req { std::mutex mu; std::condition_variable cv; std::deque<mm_event> q; std::vector<std::string> data, texts, errors; };
static int32_t on_event(void* user, const mm_event* e) {
  auto* r = (Req*)user; std::lock_guard<std::mutex> lk(r->mu);
  mm_event c = *e; r->data.push_back(e->data && e->data_len ? std::string((const char*)e->data, e->data_len) : std::string());
  r->texts.push_back(e->text ? e->text : "");
  r->errors.push_back(e->error ? std::string(e->error->code) + " " + e->error->message : "");
  r->q.push_back(c); r->cv.notify_one(); return 0;
}
struct EngVC {
  mm_engine* e = nullptr; mm_model_id mid = 0; mm_voice_id vid = MM_INVALID_ID; int rate = 24000;
  std::string control, language;
  bool stream_audio = false;
  float speed = 1.0f;
  void load(const json& c) {
    mm_engine_config cfg{}; cfg.struct_size = sizeof cfg; cfg.abi_version = MM_ABI_VERSION;
    const std::string dev = c.value("device", "metal");
    cfg.device_kind = dev == "cpu" ? MM_DEVICE_CPU : MM_DEVICE_METAL;
    const std::string lanes = D + "/lanes.json", lane = c.value("lane", dev == "cpu" ? "cpu-arm64" : "metal");
    cfg.lanes_json = lanes.c_str(); cfg.lane = lane.c_str();
    mm_error err{};
    if (mm_engine_create(&cfg, &e, &err) != MM_OK) throw std::runtime_error(std::string("mm_engine_create: ") + err.message);
    const std::string name = c["model"], pack = D + "/" + c["pack"].get<std::string>();
    std::string opts = c.value("options", json::object()).dump();
    for (size_t at; (at = opts.find("@D/")) != std::string::npos;) opts.replace(at, 3, D + "/");  // device-relative paths
    if (c.contains("control_file")) control = slurp(D + "/" + c["control_file"].get<std::string>());
    if (c.contains("control")) control = c.at("control").dump();
    language = c.value("language", "");
    stream_audio = c.value("stream_audio", false);
    speed = c.value("speed", 1.0f);
    const std::string mode = c.value("mode_key", "default");
    mm_model_desc d{}; d.struct_size = sizeof d; d.name = name.c_str(); d.pack = pack.c_str(); d.options_json = opts.c_str(); d.mode = mode.c_str();
    if (mm_model_load(e, &d, &mid, &err) != MM_OK) throw std::runtime_error(std::string("mm_model_load: ") + err.code + " " + err.message);
    mm_model_info info{}; info.struct_size = sizeof info; mm_model_info_get(e, mid, &info);
    if (info.sample_rate > 0) rate = info.sample_rate;
    const std::string voice = c.value("voice", "-");
    if (voice != "-" && mm_voice_lookup(e, mid, voice.c_str(), &vid, &err) != MM_OK) throw std::runtime_error(std::string("voice: ") + err.message);
  }
  Out run(const Case& k, bool asr) {
    Req r; mm_error err{}; mm_request_id id = 0; int32_t st;
    if (asr) {
      mm_asr_params p{}; p.struct_size = sizeof p; p.model = mid; p.audio = k.audio.data(); p.audio_len = k.audio.size() * 4;
      p.input = MM_AUDIO_IN_PCM_F32; p.sample_rate = 16000; p.language = language.empty() ? "en" : language.c_str();
      p.control_json = control.empty() ? nullptr : control.c_str();
      p.on_event = on_event; p.on_event_user = &r;
      st = mm_asr_submit(e, &p, &id, &err);
    } else {
      mm_tts_params p{}; p.struct_size = sizeof p; p.model = mid; p.text = k.text.data(); p.text_len = k.text.size(); p.voice = vid;
      p.flags = MM_REQ_SEED; p.seed = bench_seed(); p.speed = speed; p.language = language.empty() ? nullptr : language.c_str();
      p.control_json = control.empty() ? nullptr : control.c_str();
      p.format = MM_FORMAT_PCM; p.output = stream_audio ? MM_OUTPUT_STREAM : MM_OUTPUT_COMPLETE;
      p.on_event = on_event; p.on_event_user = &r;
      st = mm_tts_submit(e, &p, &id, &err);
    }
    if (st != MM_OK) throw std::runtime_error(std::string("submit: ") + err.code + " " + err.message);
    Out o; o.rate = rate; size_t i = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(r.mu); r.cv.wait(lk, [&] { return r.q.size() > i; });
      const mm_event ev = r.q[i];
      const std::string data = r.data[i], text = r.texts[i], error = r.errors[i];
      ++i;
      lk.unlock();
      if (ev.kind == MM_EVENT_AUDIO) {
        if (o.first_pcm_ns == 0) o.first_pcm_ns = now_ns();
        ++o.pcm_events;
        o.pcm += data;
      }
      else if (ev.kind == MM_EVENT_TRANSCRIPT && ev.is_final) { if (!o.text.empty() && !text.empty() && text[0] != ' ') o.text += ' '; o.text += text; }
      else if (ev.kind == MM_EVENT_DONE) {
        mm_release(e, id);
        if (ev.status != MM_OK)
          throw std::runtime_error("request status " + std::to_string(ev.status) + (error.empty() ? "" : ": " + error));
        break;
      }
    }
    return o;
  }
  std::string info() { return mm_build_info(); }
};
#endif
#ifdef MMB_AC
struct EngAC {
  audiocpp_registry* reg = nullptr; audiocpp_model* model = nullptr; audiocpp_session* s = nullptr; std::mutex mu;
  std::vector<float> ref; std::string ref_text, voice; int ref_rate = 16000; bool custom = false; json req_opts = json::object();
  static void ok(audiocpp_status st, const char* w) { if (st != AUDIOCPP_OK) throw std::runtime_error(std::string(w) + ": " + (audiocpp_last_error() ?: "?")); }
  void load(const json& c) {
    ok(audiocpp_registry_create(nullptr, &reg), "registry");
    const std::string fam = c["family"], pack = D + "/" + c["pack"].get<std::string>();
    audiocpp_model_config mc{fam.c_str(), nullptr, nullptr, nullptr};
    ok(audiocpp_model_load(reg, pack.c_str(), &mc, nullptr, &model), "load");
    const std::string dev = c.value("device", "metal");
    audiocpp_backend_config b{dev.c_str(), 0, c.value("threads", 4)};
    const bool asr = c.value("task", "tts") == "asr";
    ok(audiocpp_session_create(model, asr ? "asr" : "tts", "offline", &b, nullptr, &s), "session");
    voice = c.value("voice", "-"); for (char& ch : voice) ch = (char)std::tolower(ch);
    custom = c["model"] == "qwen3-tts-custom";
    req_opts = c.value("request_options", json::object());  // e.g. whisper: language/max_tokens/return_timestamps as the whisper cell's audio.cpp arm
    if (c.contains("reference_pcm")) {
      std::string b2 = slurp(D + "/" + c["reference_pcm"].get<std::string>()); ref.resize(b2.size() / 4); memcpy(ref.data(), b2.data(), ref.size() * 4);
      ref_text = slurp(D + "/" + c["reference_text"].get<std::string>()); while (!ref_text.empty() && isspace(ref_text.back())) ref_text.pop_back();
      ref_rate = c.value("reference_sample_rate", 16000);
    }
  }
  Out run(const Case& k, bool asr) {
    std::lock_guard<std::mutex> lk(mu);  // stock C API: one shared offline session (as the S25 audio.cpp arm)
    std::unique_ptr<audiocpp_request, decltype(&audiocpp_request_free)> rq(audiocpp_request_create(), audiocpp_request_free);
    for (auto& [ok_, ov] : req_opts.items()) ok(audiocpp_request_set_option(rq.get(), ok_.c_str(), ov.get<std::string>().c_str()), "request_option");
    if (asr) ok(audiocpp_request_set_audio(rq.get(), k.audio.data(), k.audio.size(), 16000, 1), "audio");
    else {
      ok(audiocpp_request_set_text(rq.get(), k.text.c_str(), nullptr), "text");
      ok(audiocpp_request_set_option(rq.get(), "seed", std::to_string(bench_seed()).c_str()), "seed");
      if (custom) ok(audiocpp_request_set_option(rq.get(), "voice_id", voice.c_str()), "voice");
      if (!ref.empty()) {
        ok(audiocpp_request_set_voice_audio(rq.get(), ref.data(), ref.size(), ref_rate, 1), "ref");
        ok(audiocpp_request_set_option(rq.get(), "reference_text", ref_text.c_str()), "reftext");
      }
    }
    audiocpp_result* raw = nullptr; ok(audiocpp_session_run(s, rq.get(), &raw), "run");
    std::unique_ptr<audiocpp_result, decltype(&audiocpp_result_free)> res(raw, audiocpp_result_free);
    Out o;
    if (asr) { const char* t = nullptr; const char* l = nullptr; ok(audiocpp_result_text(res.get(), &t, &l), "text"); o.text = t ? t : ""; }
    else {
      const float* w = nullptr; size_t fr = 0; int ch = 0; ok(audiocpp_result_audio(res.get(), &w, &fr, &o.rate, &ch), "audio");
      if (ch != 1 || o.rate <= 0) throw std::runtime_error("unexpected PCM shape");
      o.pcm.resize(2 * fr);
      for (size_t i = 0; i < fr; ++i) {
        if (!std::isfinite(w[i])) throw std::runtime_error("nonfinite PCM sample");
        long v = std::lround(std::clamp(w[i], -1.f, 1.f) * 32768); int16_t x = (int16_t)std::clamp(v, -32768L, 32767L);
        memcpy(&o.pcm[2 * i], &x, 2);
      }
    }
    return o;
  }
  std::string info() { return std::string("{\"audiocpp\":\"") + audiocpp_build_version() + "\",\"session\":\"single shared offline C API session\"}"; }
};
#endif
static std::string engine_of(const json& c) {
#ifdef MMB_VC
  if (!c.contains("family")) return "multimodal";
#endif
  return "audio.cpp";
}
struct Eng {
#ifdef MMB_VC
  EngVC vc;
#endif
#ifdef MMB_AC
  EngAC ac;
#endif
  bool is_ac = false;
  void load(const json& c) {
    is_ac = engine_of(c) == "audio.cpp";
#ifdef MMB_AC
    if (is_ac) return ac.load(c);
#endif
#ifdef MMB_VC
    vc.load(c);
#endif
  }
  Out run(const Case& k, bool asr) {
#ifdef MMB_AC
    if (is_ac) return ac.run(k, asr);
#endif
#ifdef MMB_VC
    return vc.run(k, asr);
#endif
    throw std::runtime_error("engine not built in");
  }
  std::string info() {
#ifdef MMB_AC
    if (is_ac) return ac.info();
#endif
#ifdef MMB_VC
    return vc.info();
#endif
    return "";
  }
};

static Eng* eng = nullptr;
static void measure(const Case& k, bool asr, int64_t release, int index, int wave, const std::string& audio_path) {
  const int64_t start = now_ns();
  json row{{"kind", index < 0 ? "warmup" : "request"}, {"index", index}, {"wave", wave}, {"id", k.id}};
  try {
    Out o = eng->run(k, asr); const int64_t end = now_ns();
    double audio_s; bool valid;
    if (asr) { row["text"] = o.text; audio_s = k.audio.size() / 16000.0; valid = o.text.find_first_not_of(" \t\n") != std::string::npos; }
    else {
      audio_s = o.pcm.size() / (2.0 * o.rate); bool nz = false;
      for (char ch : o.pcm) if (ch) { nz = true; break; }
      valid = nz && o.pcm.size() % 2 == 0 && o.rate > 0; row["sample_rate"] = o.rate; row["pcm_bytes"] = o.pcm.size();
      if (o.first_pcm_ns != 0) {
        row["first_pcm_ms"] = (o.first_pcm_ns - start) / 1e6;
        row["pcm_events"] = o.pcm_events;
      }
      if (!audio_path.empty()) { std::ofstream f(D + "/out/" + audio_path, std::ios::binary); f << o.pcm; row["audio_file"] = audio_path.substr(audio_path.rfind('/') + 1); }
    }
    const double arrival = (end - release) / 1e6;
    row["client_ms"] = (end - start) / 1e6; row["complete_ms"] = arrival; row["queue_ms"] = (start - release) / 1e6;
    double fp, pk; footprint(&fp, &pk); row["ledger_peak_mib"] = pk;  // peak so far: compares engines over the same request prefix
    row["audio_s"] = audio_s; row["completed"] = true; row["valid"] = valid; row["rtf"] = audio_s > 0 ? json(arrival / (1000 * audio_s)) : json(nullptr);
  } catch (const std::exception& e) {
    row["completed"] = false; row["valid"] = false; row["timing"] = "NOT RUN"; row["failure_ms"] = (now_ns() - release) / 1e6; row["error"] = e.what();
  }
  emit(row);
}

static void memory_row(const char* when) {
  double fp, pk; footprint(&fp, &pk);
  // resident = every resident page incl. clean file-backed ones (mmapped weights), which phys_footprint leaves out
  task_vm_info_data_t v{}; mach_msg_type_number_t n = TASK_VM_INFO_COUNT; const double M = 1048576.0;
  const bool vm = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n) == KERN_SUCCESS;
  emit({{"kind", "process"}, {"status", "VmHWM: " + std::to_string((long long)(pk * 1024)) + " kB"}, {"when", when},
        {"metric", "phys_footprint (ledger peak; VmHWM field kept for summarize.py)"}, {"phys_footprint_mib", fp},
        {"ledger_peak_mib", pk}, {"sampled_peak_mib", sampled_peak.load()}, {"thermal_state", thermal()},
        {"resident_mib", vm ? v.resident_size / M : -1}, {"resident_peak_mib", vm ? v.resident_size_peak / M : -1},
        {"internal_mib", vm ? v.internal / M : -1}, {"external_mib", vm ? v.external / M : -1}});
}

// Memory-bandwidth ceiling for the roofline: GPU blit copy and a float4 read-reduce kernel over a shared buffer,
// timed with the command buffer's GPU start/end stamps (best of `reps`).
static void bw_probe(const json& c) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
  const size_t n = (size_t)c.value("probe_mib", 512) << 20; const uint32_t n4 = (uint32_t)(n / 16), grid = 1u << 20;
  id<MTLBuffer> a = [dev newBufferWithLength:n options:MTLResourceStorageModeShared], b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
  id<MTLBuffer> o = [dev newBufferWithLength:grid * 4 options:MTLResourceStorageModeShared];
  memset(a.contents, 1, n); memset(b.contents, 0, n);
  NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\nkernel void rd(device const float4* x [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]], uint g [[threads_per_grid]]) { float4 s = 0; for (uint k = i; k < n4; k += g) s += x[k]; o[i] = s.x + s.y + s.z + s.w; }";
  NSError* err = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  id<MTLComputePipelineState> ps = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err] : nil;
  double best_copy = 1e9, best_read = 1e9;
  for (int r = 0; r < c.value("reps", 8); ++r) {
    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:n]; [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
    best_copy = std::min(best_copy, cb.GPUEndTime - cb.GPUStartTime);
    if (!ps) continue;
    cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps]; [ce setBuffer:a offset:0 atIndex:0]; [ce setBuffer:o offset:0 atIndex:1]; [ce setBytes:&n4 length:4 atIndex:2];
    [ce dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    best_read = std::min(best_read, cb.GPUEndTime - cb.GPUStartTime);
  }
  emit({{"kind", "probe"}, {"bytes", n}, {"copy_gbps", 2.0 * n / best_copy / 1e9}, {"read_gbps", ps ? json(n / best_read / 1e9) : json(nullptr)},
        {"copy_ms", best_copy * 1e3}, {"read_ms", ps ? json(best_read * 1e3) : json(nullptr)}, {"error", err ? err.localizedDescription.UTF8String : ""}});
}

static int run_config(const json& c) {
  const std::string tag = c["tag"]; const bool asr = c.value("task", "tts") == "asr";
  out_f = std::fopen((D + "/out/" + tag + ".jsonl").c_str(), "w");
  std::freopen((D + "/out/" + tag + ".stderr").c_str(), "w", stderr);
  if (c.contains("probe")) { bw_probe(c); memory_row("end"); return 0; }
  append(D + "/out/" + tag + ".thermal-before.txt", "thermal status: " + std::to_string(thermal()) + "\n");
  const std::string fx = D + "/" + c.value("fixtures", "fixtures");
  std::vector<Case> fixtures = cases(fx + "/measured.tsv", asr), warm = cases(fx + "/warmup.tsv", asr);
  const int width = c.value("width", 1), waves = c.value("waves", 0), round = c.value("round", 0);
  const long period = c.value("period_ms", 0L);
  emit({{"kind", "build"}, {"engine", engine_of(c)}, {"config", c}, {"device", sysstr("hw.machine")}, {"os", sysstr("kern.osversion")},
        {"ncpu", std::thread::hardware_concurrency()}});
  // per-config runtime env (e.g. GGML_METAL_* switches); set before the engine creates its ggml devices
  if (c.contains("env")) for (auto& [k, v] : c["env"].items()) setenv(k.c_str(), v.get<std::string>().c_str(), 1);
  const int64_t t0 = now_ns();
  eng = new Eng();
  try { eng->load(c); } catch (const std::exception& e) {
    emit({{"kind", "load-error"}, {"timing", "NOT RUN"}, {"failure_ms", (now_ns() - t0) / 1e6}, {"error", e.what()}});
    memory_row("load-error");
    return 3;
  }
  emit({{"kind", "load"}, {"info", eng->info()}, {"load_ms", (now_ns() - t0) / 1e6}, {"waves", waves}, {"width", width}, {"period_ms", period},
        {"engine_threads", c.value("threads", 0)}, {"round", round}});
  memory_row("after-load");
  std::filesystem::create_directories(D + "/out/audio-" + tag);
  measure(warm[0], asr, now_ns(), -1, -1, "");
  if (period == 0) {
    for (size_t i = 0; i < fixtures.size(); ++i)
      measure(fixtures[i], asr, now_ns(), (int)i, (int)i, asr ? "" : "audio-" + tag + "/" + std::to_string(i) + ".s16le");
  } else {
    std::mt19937 g(5901 + round); std::shuffle(fixtures.begin(), fixtures.end(), g);  // shortcut: std PRNG, not Java's Collections.shuffle order
    const int64_t first = now_ns() + 150'000'000LL;
    std::vector<std::thread> pool; std::mutex qm; std::condition_variable qcv; std::deque<std::function<void()>> q; bool closed = false;
    for (int t = 0; t < width; ++t) pool.emplace_back([&] {
      for (;;) { std::function<void()> f; { std::unique_lock<std::mutex> lk(qm); qcv.wait(lk, [&] { return closed || !q.empty(); }); if (q.empty()) return; f = std::move(q.front()); q.pop_front(); } f(); }
    });
    for (int w = 0; w < waves; ++w) {
      const int64_t rel = first + int64_t(period) * w * 1'000'000LL;
      while (now_ns() < rel) usleep(std::max<int64_t>(100, (rel - now_ns()) / 1000));
      const bool cap = !asr && (w == 0 || w == waves / 3 || w == (2 * waves) / 3);
      for (int s = 0; s < width; ++s) {
        const int idx = w * width + s; const Case* k = &fixtures[idx % fixtures.size()];
        std::string ap = cap ? "audio-" + tag + "/" + std::to_string(idx) + ".s16le" : "";
        { std::lock_guard<std::mutex> lk(qm); q.push_back([=] { measure(*k, asr, rel, idx, w, ap); }); }
        qcv.notify_one();
      }
    }
    { std::lock_guard<std::mutex> lk(qm); closed = true; } qcv.notify_all();
    const int64_t drain = first + int64_t(period) * waves * 1'000'000LL + 30'000'000'000LL;
    std::atomic<int> joined{0};
    std::thread waiter([&] { for (auto& t : pool) t.join(); joined = 1; });
    while (!joined && now_ns() < drain) usleep(200000);
    if (!joined) {
      size_t pending; { std::lock_guard<std::mutex> lk(qm); pending = q.size(); }
      emit({{"kind", "drain"}, {"unstarted", pending}, {"timing", "NOT RUN"},
            {"elapsed_ms", (now_ns() - first) / 1e6}, {"error", "30-second post-arrival drain exceeded"}});
      memory_row("drain"); append(D + "/out/" + tag + ".thermal-after.txt", "thermal status: " + std::to_string(thermal()) + "\n");
      std::fflush(out_f);
      std::fflush(stderr);
      append(D + "/out/" + tag + ".rc", "2\n");
      append(D + "/done.txt", tag + "\n");
      _exit(2);  // Native calls can still use the queue and worker state on this stack.
    }
    waiter.join();
  }
  memory_row("end");
  append(D + "/out/" + tag + ".thermal-after.txt", "thermal status: " + std::to_string(thermal()) + "\n");
  return 0;
}

// devicectl cannot always copy a directory back: list every output file so the host can copy them one by one
static void write_manifest() {
  std::string m;
  for (auto& e : std::filesystem::recursive_directory_iterator(D + "/out"))
    if (e.is_regular_file()) m += e.path().string().substr(D.size() + 1) + "\n";
  std::ofstream(D + "/MANIFEST.txt") << m;
}

static void* bench(void*) {
  NSString* docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
  D = std::string(docs.UTF8String) + "/mmb";
  std::filesystem::create_directories(D + "/out");
  // Kokoro G2P: eSpeak NG is dlopen'd; iOS allows that only for signed dylibs inside the app bundle (Frameworks/)
  const std::string espeak = std::string(NSBundle.mainBundle.bundlePath.UTF8String) + "/Frameworks/libespeak-ng.dylib";
  if (std::filesystem::exists(espeak) && std::filesystem::exists(D + "/espeak-ng-data/phontab")) {
    setenv("AUDIOCPP_ESPEAK_LIBRARY", espeak.c_str(), 1); setenv("AUDIOCPP_ESPEAK_DATA", (D + "/espeak-ng-data").c_str(), 1);
  }
  const std::string mecab = std::string(NSBundle.mainBundle.bundlePath.UTF8String) + "/Frameworks/libmecab.dylib";
  if (std::filesystem::is_regular_file(mecab)) setenv("AUDIOCPP_MECAB_LIBRARY", mecab.c_str(), 1);
  std::thread(sampler).detach();
  std::set<std::string> done, started;
  { std::istringstream s(slurp(D + "/done.txt")); std::string t; while (s >> t) done.insert(t); }
  { std::istringstream s(slurp(D + "/started.txt")); std::string t; while (s >> t) started.insert(t); }
  std::istringstream cl(slurp(D + "/configs.jsonl")); std::string line;
  while (std::getline(cl, line)) {
    if (line.find('{') == std::string::npos) continue;
    json c = json::parse(line); const std::string tag = c["tag"];
    if (done.count(tag)) continue;
    // tag = MODEL__ENGINE.MODE.rN: a variant (MODEL__ENGINE) that crashed or hung once is not relaunched (each hang costs
    // the host's per-launch cap); its later configs are recorded NOT RUN with the reason
    const std::string variant = tag.substr(0, tag.find('.'));
    if (started.count(tag)) {  // previous process died inside this config (jetsam, abort, host kill after a hang): record and move on
      append(D + "/out/" + tag + ".rc", "crashed (process ended before the config finished; jetsam, abort or a hang killed by the host)\n");
      append(D + "/crashed.txt", variant + " " + tag + "\n");
      append(D + "/done.txt", tag + "\n"); continue;
    }
    if (std::string cr = slurp(D + "/crashed.txt"); cr.find(variant + " ") != std::string::npos) {
      std::ofstream(D + "/out/" + tag + ".jsonl") << json{{"kind", "load-error"}, {"timing", "NOT RUN"}, {"config", c},
          {"error", "not launched: an earlier config of this variant crashed or hung (" + cr.substr(cr.find(variant + " ")).substr(0, cr.substr(cr.find(variant + " ")).find('\n')) + ")"}}.dump() << "\n";
      append(D + "/out/" + tag + ".rc", "not launched (variant crashed earlier)\n");
      append(D + "/done.txt", tag + "\n"); continue;
    }
    append(D + "/started.txt", tag + "\n");
    int rc = 1;
#ifdef MMB_VC
    // same-session baseline: stock audio.cpp + its own ggml live in Frameworks/libacbench.dylib (MMB_DYLIB build of this
    // file, only mmb_ac_run_config exported), so both engines run interleaved on one phone, one config per fresh process
    if (c.value("engine", "") == "audio.cpp") {
      void* h = dlopen((std::string(NSBundle.mainBundle.bundlePath.UTF8String) + "/Frameworks/libacbench.dylib").c_str(), RTLD_NOW | RTLD_LOCAL);
      auto fn = h ? (int (*)(const char*, const char*))dlsym(h, "mmb_ac_run_config") : nullptr;
      rc = fn ? fn(D.c_str(), line.c_str()) : 5;
      if (!fn) append(D + "/out/" + tag + ".rc", std::string("NOT RUN: dlopen ") + (dlerror() ?: "?") + "\n");
      append(D + "/out/" + tag + ".rc", std::to_string(rc) + "\n"); append(D + "/done.txt", tag + "\n");
      std::fflush(stderr); write_manifest(); _exit(0);
    }
#endif
    try { rc = run_config(c); } catch (const std::exception& e) { if (out_f) emit({{"kind", "error"}, {"timing", "NOT RUN"}, {"error", e.what()}}); rc = 4; }
    append(D + "/out/" + tag + ".rc", std::to_string(rc) + "\n");
    append(D + "/done.txt", tag + "\n");
    if (out_f) std::fclose(out_f);
    std::fflush(stderr);  // stderr is a fully buffered file after freopen; _exit does not flush
    write_manifest();
    _exit(0);  // fresh process per config: the host relaunches
  }
  write_manifest();
  append(D + "/ALLDONE", "1\n");
  _exit(0);
}

#ifdef MMB_DYLIB
extern "C" __attribute__((visibility("default"))) int mmb_ac_run_config(const char* docs, const char* config) {
  D = docs; std::thread(sampler).detach();
  int rc = 4;
  try { rc = run_config(json::parse(config)); } catch (const std::exception& e) { if (out_f) emit({{"kind", "error"}, {"timing", "NOT RUN"}, {"error", e.what()}}); }
  if (out_f) std::fclose(out_f);
  return rc;
}
#else
int main(int argc, char** argv) {
  pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 64 << 20);
  pthread_t th; pthread_create(&th, &at, bench, nullptr);
  @autoreleasepool { return UIApplicationMain(argc, argv, nil, nil); }
}
#endif
