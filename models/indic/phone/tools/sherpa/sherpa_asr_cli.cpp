// sherpa_asr_cli: competitor arm sherpa-onnx (C API, offline NeMo CTC recognizer) in the indic-phone harness format.
// One fresh process: create the recognizer once, then per clip CreateOfflineStream -> AcceptWaveform -> Decode ->
// GetResult (c1, back to back). Same JSON lines as indic_phone_cli (load, req, summary); VmHWM from /proc.
//   sherpa_asr_cli --model-file assets/sherpa_ctc_hi.onnx --tokens sherpa-indic/tokens.txt --fixtures F.bin [--warm 2]
//                  [--timed 24] [--threads 8] [--label L]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "sherpa-onnx/c-api/c-api.h"

namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
struct Clip { std::string id; std::vector<float> pcm; };
std::vector<Clip> read_fixtures(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  char magic[4]; uint32_t n;
  f.read(magic, 4); f.read((char*)&n, 4);
  std::vector<Clip> out(n);
  for (auto& c : out) {
    uint32_t l, s;
    f.read((char*)&l, 4); c.id.resize(l); f.read(&c.id[0], l);
    f.read((char*)&s, 4);
    std::vector<int16_t> p(s);
    f.read((char*)p.data(), (std::streamsize)s * 2);
    c.pcm.resize(s);
    for (uint32_t i = 0; i < s; ++i) c.pcm[i] = p[i] / 32768.f;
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
std::string jesc(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '"' || ch == '\\') { o.push_back('\\'); o.push_back((char)ch); }
    else if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
    else o.push_back((char)ch);
  }
  return o;
}
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i] + 2] = argv[i + 1];
  auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
  const std::string dir = get("model", "."), label = get("label", "sherpa");
  const int threads = std::atoi(get("threads", "8").c_str()), warm = std::atoi(get("warm", "2").c_str()),
            timed = std::atoi(get("timed", "24").c_str());
  auto clips = read_fixtures(get("fixtures", "fx27.bin"));
  const std::string model = get("model-file", (dir + "/model.onnx").c_str()), tokens = get("tokens", (dir + "/tokens.txt").c_str());
  SherpaOnnxOfflineRecognizerConfig c;
  std::memset(&c, 0, sizeof c);
  c.feat_config.sample_rate = 16000;
  c.feat_config.feature_dim = 80;
  c.model_config.nemo_ctc.model = model.c_str();
  c.model_config.tokens = tokens.c_str();
  c.model_config.num_threads = threads;
  c.model_config.provider = "cpu";
  c.model_config.debug = 0;
  c.decoding_method = "greedy_search";
  const double t0 = now_ms();
  const SherpaOnnxOfflineRecognizer* rec = SherpaOnnxCreateOfflineRecognizer(&c);
  if (!rec) { std::fprintf(stderr, "create failed\n"); return 1; }
  const double load_ms = now_ms() - t0;
  std::printf("{\"kind\":\"load\",\"label\":\"%s\",\"arm\":\"sherpa\",\"threads\":%d,\"load_ms\":%.1f,\"vmhwm_kb\":%s}\n",
              label.c_str(), threads, load_ms, status_field("VmHWM").c_str());
  double sum_ms = 0, sum_audio = 0;
  int n_timed = 0;
  for (int i = 0; i < 1 + warm + timed && i < (int)clips.size(); ++i) {
    const Clip& cl = clips[i];
    const char* phase = i == 0 ? "cold" : i <= warm ? "warm" : "timed";
    const double s0 = now_ms();
    const SherpaOnnxOfflineStream* st = SherpaOnnxCreateOfflineStream(rec);
    SherpaOnnxAcceptWaveformOffline(st, 16000, cl.pcm.data(), (int32_t)cl.pcm.size());
    SherpaOnnxDecodeOfflineStream(rec, st);
    const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(st);
    std::string text = r && r->text ? r->text : "";
    SherpaOnnxDestroyOfflineRecognizerResult(r);
    SherpaOnnxDestroyOfflineStream(st);
    const double ms = now_ms() - s0, audio_ms = cl.pcm.size() / 16.0;
    // strip leading/trailing spaces (sherpa joins BPE pieces with the word-start marker turned into spaces)
    size_t b = text.find_first_not_of(' '), e = text.find_last_not_of(' ');
    text = b == std::string::npos ? std::string() : text.substr(b, e - b + 1);
    std::printf("{\"kind\":\"req\",\"label\":\"%s\",\"phase\":\"%s\",\"i\":%d,\"id\":\"%s\",\"audio_ms\":%.1f,\"ms\":%.2f,\"text\":\"%s\"}\n",
                label.c_str(), phase, i, cl.id.c_str(), audio_ms, ms, jesc(text).c_str());
    std::fflush(stdout);
    if (!std::strcmp(phase, "timed")) { sum_ms += ms; sum_audio += audio_ms; ++n_timed; }
  }
  std::printf("{\"kind\":\"summary\",\"label\":\"%s\",\"arm\":\"sherpa\",\"threads\":%d,\"n_timed\":%d,\"sum_ms\":%.1f,\"sum_audio_ms\":%.1f,"
              "\"rtf\":%.5f,\"load_ms\":%.1f,\"vmhwm_kb\":%s}\n",
              label.c_str(), threads, n_timed, sum_ms, sum_audio, sum_ms / sum_audio, load_ms, status_field("VmHWM").c_str());
  SherpaOnnxDestroyOfflineRecognizer(rec);
  return 0;
}
