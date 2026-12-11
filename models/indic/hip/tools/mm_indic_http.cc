// vc-indic-http: standalone C++ HTTP front for the "indic-conformer" plugin. No Python.
// Interim until the server gains a plugin backend (core/RFC/indic-hip-0001): it speaks exactly the subset of
// OpenAI /v1/audio/transcriptions the board ASR client (asr/client.py) uses, and forwards every request to the
// plugin through the public multimodal.h C ABI (mm_asr_submit + a per-request event callback).
//
//   vc-indic-http --pack P.vcpk [--lanes config/lanes.json] [--lane amd-rx7900xtx] [--options JSON]
//                 [--port 8100] [--host 127.0.0.1] [--identity-json '{"arm":"V"}']
// Routes: POST /v1/audio/transcriptions (multipart: file, language, model, response_format json|text, decoder),
//         GET /health, GET /identity, GET /v1/models, GET /stats.
// One thread per connection (keep-alive honoured); the plugin's device thread does the batching.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "multimodal.h"

namespace {

mm_engine* g_eng = nullptr;
mm_model_id g_model = 0;
std::string g_identity = "{}";
std::atomic<uint64_t> g_served{0}, g_failed{0};

std::string esc(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(char(c)); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
    else o.push_back(char(c));
  }
  return o;
}

bool send_all(int fd, const std::string& s) {
  size_t o = 0;
  while (o < s.size()) {
    const ssize_t n = ::send(fd, s.data() + o, s.size() - o, MSG_NOSIGNAL);
    if (n <= 0) return false;
    o += size_t(n);
  }
  return true;
}

bool respond(int fd, int code, const std::string& body, const char* ctype, bool keep) {
  const char* reason = code == 200 ? "OK" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large"
                     : code == 429 ? "Too Many Requests" : code >= 500 ? "Server Error" : "Bad Request";
  char h[256];
  std::snprintf(h, sizeof(h), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n", code,
                reason, ctype, body.size(), keep ? "keep-alive" : "close");
  return send_all(fd, std::string(h) + body);
}

std::string lower(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

struct Part {
  std::string name, data;
};

// multipart/form-data body -> parts (bounds-checked)
bool parse_multipart(const std::string& body, const std::string& boundary, std::vector<Part>* out) {
  const std::string delim = "--" + boundary;
  size_t p = body.find(delim);
  while (p != std::string::npos) {
    p += delim.size();
    if (body.compare(p, 2, "--") == 0) return true;  // closing delimiter
    if (body.compare(p, 2, "\r\n") != 0) return false;
    p += 2;
    const size_t he = body.find("\r\n\r\n", p);
    if (he == std::string::npos) return false;
    const std::string headers = body.substr(p, he - p);
    const size_t ds = he + 4;
    const size_t de = body.find("\r\n" + delim, ds);
    if (de == std::string::npos) return false;
    Part part;
    const std::string lh = lower(headers);
    const size_t n = lh.find("name=\"");
    if (n != std::string::npos) {
      const size_t e = headers.find('"', n + 6);
      if (e != std::string::npos) part.name = headers.substr(n + 6, e - n - 6);
    }
    part.data = body.substr(ds, de - ds);
    out->push_back(std::move(part));
    p = body.find(delim, de + 2);
  }
  return false;
}

struct Pending {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int32_t status = 0;
  int http = 500;
  std::string text, fields, error, code;
};

int32_t on_event(void* user, const mm_event* e) {
  auto* p = static_cast<Pending*>(user);
  std::lock_guard<std::mutex> lk(p->mu);
  if (e->kind == MM_EVENT_TRANSCRIPT) {
    p->text = e->text ? e->text : "";
    p->fields = e->fields_json ? e->fields_json : "";
  } else if (e->kind == MM_EVENT_DONE) {
    p->status = e->status;
    if (e->status != MM_OK && e->error) {
      p->error = e->error->message;
      p->code = e->error->code;
      p->http = e->error->http_status;
    }
    p->done = true;
    p->cv.notify_all();
  }
  return 0;
}

std::string field_number(const std::string& json, const std::string& key) {
  const size_t p = json.find("\"" + key + "\":");
  if (p == std::string::npos) return "null";
  size_t a = p + key.size() + 3, b = a;
  while (b < json.size() && (std::isdigit(static_cast<unsigned char>(json[b])) || json[b] == '-')) ++b;
  return b > a ? json.substr(a, b - a) : "null";
}

std::string err_json(const std::string& msg, const std::string& code) {
  return "{\"error\":{\"message\":\"" + esc(msg) + "\",\"type\":\"invalid_request_error\",\"code\":\"" + esc(code) + "\"}}";
}

bool transcribe(int fd, const std::string& ctype, const std::string& body, bool keep) {
  const std::string lct = lower(ctype);
  const size_t b = lct.find("boundary=");
  if (lct.find("multipart/form-data") == std::string::npos || b == std::string::npos)
    return respond(fd, 400, err_json("multipart/form-data body required", "invalid_request"), "application/json", keep);
  std::string boundary = ctype.substr(b + 9);
  if (const size_t semi = boundary.find(';'); semi != std::string::npos) boundary.resize(semi);
  if (boundary.size() >= 2 && boundary.front() == '"') boundary = boundary.substr(1, boundary.size() - 2);
  std::vector<Part> parts;
  if (!parse_multipart(body, boundary, &parts))
    return respond(fd, 400, err_json("malformed multipart body", "invalid_request"), "application/json", keep);
  std::string language, format = "json", decoder;
  const std::string* file = nullptr;
  for (const auto& p : parts) {
    if (p.name == "file") file = &p.data;
    else if (p.name == "language") language = p.data;
    else if (p.name == "response_format") format = p.data;
    else if (p.name == "decoder") decoder = p.data;
  }
  if (!file) return respond(fd, 400, err_json("file is required", "invalid_request"), "application/json", keep);
  if (format != "json" && format != "text")
    return respond(fd, 400, err_json("response_format must be json or text", "invalid_response_format"), "application/json", keep);
  const std::string control = decoder.empty() ? "" : "{\"decoder\":\"" + esc(decoder) + "\"}";
  Pending pend;
  mm_asr_params p{};
  p.struct_size = sizeof(p);
  p.model = g_model;
  p.audio = file->data();
  p.audio_len = file->size();
  p.input = MM_AUDIO_IN_ENCODED;
  p.language = language.empty() ? nullptr : language.c_str();
  p.task = MM_ASR_TRANSCRIBE;
  p.control_json = control.empty() ? nullptr : control.c_str();
  p.on_event = on_event;
  p.on_event_user = &pend;
  mm_request_id id = 0;
  mm_error e{};
  if (mm_asr_submit(g_eng, &p, &id, &e) != MM_OK) {
    ++g_failed;
    return respond(fd, e.http_status ? e.http_status : 400, err_json(e.message, e.code), "application/json", keep);
  }
  {
    std::unique_lock<std::mutex> lk(pend.mu);
    pend.cv.wait(lk, [&] { return pend.done; });
  }
  mm_release(g_eng, id);
  if (pend.status != MM_OK) {
    ++g_failed;
    return respond(fd, pend.http ? pend.http : 500, err_json(pend.error, pend.code), "application/json", keep);
  }
  ++g_served;
  if (format == "text") return respond(fd, 200, pend.text, "text/plain; charset=utf-8", keep);
  const std::string out = "{\"text\":\"" + esc(pend.text) + "\",\"effective_batch_requests\":" +
                          field_number(pend.fields, "effective_batch_requests") + ",\"encoder_frames\":" +
                          field_number(pend.fields, "encoder_frames") + "}";
  return respond(fd, 200, out, "application/json", keep);
}

void serve_conn(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  std::string buf;
  char tmp[65536];
  while (true) {
    size_t he;
    while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
      if (buf.size() > 65536) { ::close(fd); return; }
      const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) { ::close(fd); return; }
      buf.append(tmp, size_t(n));
    }
    const std::string head = buf.substr(0, he);
    buf.erase(0, he + 4);
    const size_t le = head.find("\r\n");
    const std::string line = head.substr(0, le);
    const size_t s1 = line.find(' '), s2 = line.find(' ', s1 + 1);
    if (s1 == std::string::npos || s2 == std::string::npos) { ::close(fd); return; }
    const std::string method = line.substr(0, s1), path = line.substr(s1 + 1, s2 - s1 - 1);
    std::map<std::string, std::string> hdr;
    size_t pos = le == std::string::npos ? head.size() : le + 2;
    while (pos < head.size()) {
      size_t e = head.find("\r\n", pos);
      if (e == std::string::npos) e = head.size();
      const std::string h = head.substr(pos, e - pos);
      const size_t c = h.find(':');
      if (c != std::string::npos) {
        size_t v = c + 1;
        while (v < h.size() && h[v] == ' ') ++v;
        hdr[lower(h.substr(0, c))] = h.substr(v);
      }
      pos = e + 2;
    }
    const bool keep = lower(hdr["connection"]) != "close";
    std::string body;
    if (lower(hdr["transfer-encoding"]).find("chunked") != std::string::npos) {
      while (true) {  // chunked: size line, data, CRLF; 0-size ends
        size_t le2;
        while ((le2 = buf.find("\r\n")) == std::string::npos) {
          const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
          if (n <= 0) { ::close(fd); return; }
          buf.append(tmp, size_t(n));
        }
        const size_t sz = std::strtoul(buf.substr(0, le2).c_str(), nullptr, 16);
        buf.erase(0, le2 + 2);
        if (body.size() + sz > (64u << 20)) { respond(fd, 413, err_json("body too large", "request_too_large"), "application/json", false); ::close(fd); return; }
        while (buf.size() < sz + 2) {
          const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
          if (n <= 0) { ::close(fd); return; }
          buf.append(tmp, size_t(n));
        }
        body.append(buf, 0, sz);
        buf.erase(0, sz + 2);
        if (sz == 0) break;
      }
    } else {
      const size_t cl = std::strtoul(hdr["content-length"].c_str(), nullptr, 10);
      if (cl > (64u << 20)) { respond(fd, 413, err_json("body too large", "request_too_large"), "application/json", false); ::close(fd); return; }
      while (buf.size() < cl) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { ::close(fd); return; }
        buf.append(tmp, size_t(n));
      }
      body = buf.substr(0, cl);
      buf.erase(0, cl);
    }
    bool ok;
    if (method == "POST" && path == "/v1/audio/transcriptions") ok = transcribe(fd, hdr["content-type"], body, keep);
    else if (method == "GET" && path == "/health") ok = respond(fd, 200, "{\"status\":\"ok\"}", "application/json", keep);
    else if (method == "GET" && path == "/identity") ok = respond(fd, 200, g_identity, "application/json", keep);
    else if (method == "GET" && path == "/v1/models")
      ok = respond(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"indic\",\"object\":\"model\"}]}", "application/json", keep);
    else if (method == "GET" && path == "/stats") {
      std::vector<char> s(1 << 16);
      size_t sl = 0;
      mm_stats_json(g_eng, s.data(), s.size(), &sl);
      char b[128];
      std::snprintf(b, sizeof(b), ",\"http_served\":%llu,\"http_failed\":%llu}", (unsigned long long)g_served.load(),
                    (unsigned long long)g_failed.load());
      std::string js = sl ? std::string(s.data()) : "{}";
      if (!js.empty() && js.back() == '}') js.pop_back();
      ok = respond(fd, 200, "{\"engine\":" + js + "}" + std::string(b), "application/json", keep);
    } else ok = respond(fd, 404, err_json("not found", "not_found"), "application/json", keep);
    if (!ok || !keep) { ::close(fd); return; }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a = {{"--lanes", ""}, {"--lane", "amd-rx7900xtx"}, {"--options", "{}"},
                                          {"--port", "8100"}, {"--host", "127.0.0.1"}, {"--identity-json", "{}"}};
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  if (a["--pack"].empty()) { std::fprintf(stderr, "--pack required\n"); return 2; }
  signal(SIGPIPE, SIG_IGN);
  const auto t0 = std::chrono::steady_clock::now();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = mm_abi_version();
  cfg.device_kind = MM_DEVICE_HIP;
  cfg.lanes_json = a["--lanes"].empty() ? nullptr : a["--lanes"].c_str();
  cfg.lane = a["--lane"].c_str();
  mm_error err{};
  if (mm_engine_create(&cfg, &g_eng, &err) != MM_OK) { std::fprintf(stderr, "engine_create: %s\n", err.message); return 1; }
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "indic-conformer";
  d.pack = a["--pack"].c_str();
  d.options_json = a["--options"].c_str();
  if (mm_model_load(g_eng, &d, &g_model, &err) != MM_OK) { std::fprintf(stderr, "model_load: %s\n", err.message); return 1; }
  const double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  mm_model_info info{};
  info.struct_size = sizeof(info);
  mm_model_info_get(g_eng, g_model, &info);
  char idb[1024];
  std::snprintf(idb, sizeof(idb),
                "{\"engine\":\"multimodal-indic-hip\",\"server\":\"vc-indic-http (standalone C++ front, multimodal.h ABI)\","
                "\"backend\":\"%s\",\"lane\":\"%s\",\"tier\":\"%s\",\"device_bytes\":%llu,\"ready_s\":%.3f,\"options\":\"%s\","
                "\"build\":%s,\"extra\":%s}",
                info.backend, info.lane, info.precision_tier == MM_TIER_X ? "X" : "P", (unsigned long long)info.device_bytes,
                ready_s, esc(a["--options"]).c_str(), mm_build_info(), a["--identity-json"].c_str());
  g_identity = idb;
  std::printf("%s\n", g_identity.c_str());
  std::fflush(stdout);
  const int ls = ::socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(uint16_t(std::atoi(a["--port"].c_str())));
  inet_pton(AF_INET, a["--host"].c_str(), &addr.sin_addr);
  if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(ls, 1024) != 0) {
    std::perror("bind/listen");
    return 1;
  }
  std::fprintf(stderr, "vc-indic-http listening on %s:%s (ready %.2f s)\n", a["--host"].c_str(), a["--port"].c_str(), ready_s);
  while (true) {
    const int fd = ::accept(ls, nullptr, nullptr);
    if (fd < 0) continue;
    std::thread(serve_conn, fd).detach();
  }
}
