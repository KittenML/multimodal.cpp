// sano_abi_server: a board-harness-compatible HTTP front for the "sano" plugin that talks to the model ONLY through
// the Multimodal.cpp C ABI (multimodal.h -> libmultimodal -> registry -> plugin). Lane tool (sano-hip) for timed labs until
// the integrated multimodal-server (core-server) serves plugins; it has no admission queue, auth or drain of its own
// (those are the production server's; the C ABI admits by bytes).
//
//   sano_abi_server --pack DIR [--espeak-library L --espeak-data D] [--lanes-json config/lanes.json]
//                   [--lane amd-rx7900xtx] [--host 127.0.0.1] [--port 8130] [--http-threads 160]
//                   [--model-id sano-native-f32] [--options '{"max_batch_frames":8192}']
//
//   POST /v1/audio/speech {"model","input","response_format":"wav"|"pcm","speed":1.0,"text_chunk_size":280}
//   GET  /health, /identity, /v1/identity, /metrics (JSON: mm_stats_json + mm_models_json)
#include "multimodal.h"

// Every board request opens a new TCP connection (aiohttp force_close): a listen backlog of 5 drops SYNs at c64
// and the client retransmits after 1 s (initial, screen-vc-001: p99 1.1 s), hence 4096 + TCP_NODELAY.
#define CPPHTTPLIB_LISTEN_BACKLOG 4096
#define CPPHTTPLIB_TCP_NODELAY true
#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

using nlohmann::json;

namespace {

httplib::Server* g_server = nullptr;
void on_signal(int) {
  if (g_server) g_server->stop();
}

const char* arg(int argc, char** argv, const char* name, const char* dflt) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return dflt;
}

struct Pending {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int32_t status = MM_OK;
  int http = 200;
  std::string error;
  std::string body;
};

// Runs on the publisher thread; buffers are valid only during the call.
int32_t on_event(void* user, const mm_event* e) {
  auto* p = static_cast<Pending*>(user);
  std::lock_guard<std::mutex> lk(p->mu);
  if (e->kind == MM_EVENT_AUDIO && e->data && e->data_len) {
    p->body.append(reinterpret_cast<const char*>(e->data), e->data_len);
  } else if (e->kind == MM_EVENT_DONE) {
    p->status = e->status;
    if (e->error) {
      p->http = e->error->http_status ? e->error->http_status : 500;
      p->error = e->error->message;
    }
    p->done = true;
    p->cv.notify_all();
  }
  return 0;
}

std::string error_body(const std::string& msg, const char* type = "invalid_request_error") {
  return json{{"error", {{"message", msg}, {"type", type}}}}.dump();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string pack = arg(argc, argv, "--pack", "");
  if (pack.empty()) {
    std::fprintf(stderr, "usage: see the header of tools/sano_abi_server.cc\n");
    return 2;
  }
  const std::string host = arg(argc, argv, "--host", "127.0.0.1");
  const int port = std::atoi(arg(argc, argv, "--port", "8130"));
  const int http_threads = std::atoi(arg(argc, argv, "--http-threads", "160"));
  const std::string model_id = arg(argc, argv, "--model-id", "sano-native-f32");
  const std::string lanes_json = arg(argc, argv, "--lanes-json", "");
  const std::string lane = arg(argc, argv, "--lane", "amd-rx7900xtx");
  json options = json::parse(arg(argc, argv, "--options", "{}"));
  if (const char* l = arg(argc, argv, "--espeak-library", nullptr)) options["espeak_library"] = l;
  if (const char* d = arg(argc, argv, "--espeak-data", nullptr)) options["espeak_data"] = d;
  const std::string options_s = options.dump();

  const auto t_load = std::chrono::steady_clock::now();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_HIP;
  cfg.device = 0;
  cfg.lanes_json = lanes_json.empty() ? nullptr : lanes_json.c_str();
  cfg.lane = lane.c_str();
  mm_engine* engine = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &engine, &err) != MM_OK) {
    std::fprintf(stderr, "mm_engine_create: %s\n", err.message);
    return 1;
  }
  mm_model_desc desc{};
  desc.struct_size = sizeof(desc);
  desc.name = "sano";
  desc.pack = pack.c_str();
  desc.options_json = options_s.c_str();
  mm_model_id model = MM_INVALID_ID;
  if (mm_model_load(engine, &desc, &model, &err) != MM_OK) {
    std::fprintf(stderr, "mm_model_load: %s (%s)\n", err.message, err.param);
    mm_engine_destroy(engine);
    return 1;
  }
  const double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
  mm_model_info info{};
  info.struct_size = sizeof(info);
  mm_model_info_get(engine, model, &info);
  const json build = json::parse(mm_build_info());
  const json identity = {
      {"engine", "multimodal"},
      {"engine_version", build.value("git_sha", "unknown")},
      {"engine_build", build},
      {"serving_path", "sano_abi_server -> multimodal.h C ABI -> libmultimodal -> plugin sano (models/sano/hip)"},
      {"model", model_id},
      {"hf_model", "ampixa/sanoTTS"},
      {"model_revision", info.revision},
      {"model_sha256", info.sha256},
      {"dtype", "float32"},
      {"quant", "none"},
      {"precision_tier", info.precision_tier == MM_TIER_X ? "X (fp32 FFMA)" : "P"},
      {"lane", info.lane},
      {"backend", info.backend},
      {"lanes_evidence", info.evidence},
      {"backend_requested", "hip"},
      {"voice", "amy"},
      {"sample_rate", info.sample_rate},
      {"seed_policy", "ignored_deterministic_piperlite"},
      {"generation_mode", "buffered_whole_utterance"},
      {"concurrency_mode", "single_process_cross_request_gpu_batching"},
      {"frontend", "audio.cpp 44ec8089 sanotts piper frontend (vendored, byte-identical) + eSpeak-ng via dlopen"},
      {"options", options},
      {"device_bytes", info.device_bytes},
      {"load_ms", load_ms},
      {"output_cache", false},
  };
  std::fprintf(stderr, "sano_abi_server: model loaded in %.0f ms (%s); listening on %s:%d\n", load_ms,
               identity.dump().c_str(), host.c_str(), port);

  httplib::Server svr;
  g_server = &svr;
  svr.new_task_queue = [http_threads] { return new httplib::ThreadPool(static_cast<size_t>(http_threads)); };
  svr.set_keep_alive_max_count(1000);
  svr.set_read_timeout(360, 0);
  svr.set_write_timeout(360, 0);
  svr.set_payload_max_length(1 << 20);
  svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("{\"status\":\"ok\"}", "application/json");
  });
  auto id_handler = [&identity](const httplib::Request&, httplib::Response& res) {
    res.set_content(identity.dump(), "application/json");
  };
  svr.Get("/identity", id_handler);
  svr.Get("/v1/identity", id_handler);
  svr.Get("/metrics", [engine](const httplib::Request&, httplib::Response& res) {
    std::string a(1 << 16, '\0'), b(1 << 16, '\0');
    size_t la = 0, lb = 0;
    mm_stats_json(engine, a.data(), a.size(), &la);
    mm_models_json(engine, b.data(), b.size(), &lb);
    a.resize(std::strlen(a.c_str()));
    b.resize(std::strlen(b.c_str()));
    res.set_content("{\"engine\":" + (a.empty() ? std::string("{}") : a) + ",\"models\":" +
                        (b.empty() ? std::string("[]") : b) + "}",
                    "application/json");
  });
  svr.Post("/v1/audio/speech", [engine, model](const httplib::Request& req, httplib::Response& res) {
    json body;
    try {
      body = json::parse(req.body);
    } catch (const std::exception&) {
      res.status = 400;
      res.set_content(error_body("body is not JSON"), "application/json");
      return;
    }
    const std::string input = body.value("input", "");
    const std::string fmt = body.value("response_format", "wav");
    double speed = 1.0;
    if (body.contains("speed") && body["speed"].is_number()) speed = body["speed"].get<double>();
    std::string control;
    if (body.contains("text_chunk_size") && body["text_chunk_size"].is_number_integer())
      control = json{{"text_chunk_size", body["text_chunk_size"].get<int64_t>()}}.dump();
    auto p = std::make_shared<Pending>();
    mm_tts_params tp{};
    tp.struct_size = sizeof(tp);
    tp.model = model;
    tp.text = input.data();
    tp.text_len = input.size();
    tp.voice = MM_INVALID_ID;
    tp.speed = speed;
    tp.format = fmt == "pcm" ? MM_FORMAT_PCM : MM_FORMAT_WAV;
    tp.output = MM_OUTPUT_COMPLETE;
    tp.on_event = on_event;
    tp.on_event_user = p.get();
    tp.control_json = control.empty() ? nullptr : control.c_str();
    mm_request_id id = MM_INVALID_ID;
    mm_error e{};
    if (fmt != "wav" && fmt != "pcm") {
      res.status = 400;
      res.set_content(error_body("response_format must be wav or pcm"), "application/json");
      return;
    }
    if (mm_tts_submit(engine, &tp, &id, &e) != MM_OK) {
      res.status = e.http_status ? e.http_status : 500;
      res.set_content(error_body(e.message), "application/json");
      return;
    }
    {
      std::unique_lock<std::mutex> lk(p->mu);
      p->cv.wait(lk, [&] { return p->done; });
    }
    mm_release(engine, id);
    if (p->status != MM_OK) {
      res.status = p->http;
      res.set_content(error_body(p->error, "server_error"), "application/json");
      return;
    }
    res.set_content(std::move(p->body), fmt == "pcm" ? "audio/pcm" : "audio/wav");
  });
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const bool ok = svr.listen(host, port);
  mm_engine_destroy(engine);
  return ok ? 0 : 1;
}
