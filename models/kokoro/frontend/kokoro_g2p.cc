// kokoro-g2p: the C++ text front end for the kokoro plugin. One helper process speaks the G2PPool frame protocol
// (g2p_helper.h; same frames as the former Python misaki helper):
//   frame    = 4-byte little-endian length + UTF-8 JSON
//   startup  = {"id": 0, "ready": true, "langs": [...], "versions": {...}}
//   request  = {"id": n, "lang": "a", "text": "..."}
//   response = {"id": n, "phonemes": "<first chunk>", "chunks": ["...", ...], "error": null}
// Phonemes come from audio.cpp's multilingual Kokoro G2P (third_party/audiocpp, Apache-2.0): eSpeak-ng for English
// (with upstream's E2M table), Spanish, French, Hindi, Italian and Portuguese; MeCab + UniDic for Japanese; the
// embedded jieba/pypinyin tables for Chinese. eSpeak-ng and MeCab are loaded with dlopen in this process only.
//   kokoro-g2p --pack kokoro.gguf   resources (g2p/*, unidic/*) from the GGUF's embedded files
//   kokoro-g2p --root DIR           resources from DIR/g2p, DIR/unidic, DIR/espeak-ng-data
// Text is split on blank lines, then into chunks of at most 510 phonemes at the last sentence, clause or comma
// break (KPipeline's waterfall), else the last space.
#include <sys/stat.h>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <system_error>
#include "../../../core/include/vc/windows_process.h"
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../gguf_pack.h"
#include "../spoken_text.h"
#include "engine/models/kokoro_tts/g2p_multilingual.h"
#include "phonemes.h"

namespace {

constexpr size_t kLimit = 510;

std::u32string u32(const std::string& s) {
  std::u32string o;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (n == 0 || i + size_t(n) > s.size()) { ++i; continue; }
    char32_t cp = n == 1 ? c : n == 2 ? (c & 0x1f) : n == 3 ? (c & 0x0f) : (c & 0x07);
    for (int k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + size_t(k)] & 0x3f);
    o.push_back(cp);
    i += size_t(n);
  }
  return o;
}

std::string u8(const std::u32string& s) {
  std::string o;
  for (char32_t c : s) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xc0 | (c >> 6)); o += char(0x80 | (c & 0x3f)); }
    else if (c < 0x10000) { o += char(0xe0 | (c >> 12)); o += char(0x80 | ((c >> 6) & 0x3f)); o += char(0x80 | (c & 0x3f)); }
    else { o += char(0xf0 | (c >> 18)); o += char(0x80 | ((c >> 12) & 0x3f)); o += char(0x80 | ((c >> 6) & 0x3f)); o += char(0x80 | (c & 0x3f)); }
  }
  return o;
}

std::u32string trim(std::u32string s) {
  const size_t a = s.find_first_not_of(U" \t\r\n");
  if (a == std::u32string::npos) return {};
  return s.substr(a, s.find_last_not_of(U" \t\r\n") - a + 1);
}

// Splits one phoneme string into chunks of at most kLimit code points.
void chunk(std::u32string ps, std::vector<std::string>* out) {
  ps = trim(std::move(ps));
  while (ps.size() > kLimit) {
    size_t cut = 0;
    for (const char32_t* marks : {U"!.?…", U":;", U",—"}) {
      for (size_t i = kLimit; i-- > 0;)
        if (std::u32string(marks).find(ps[i]) != std::u32string::npos && (i + 1 == ps.size() || ps[i + 1] == U' ')) {
          cut = i + 1;
          break;
        }
      if (cut) break;
    }
    if (!cut) {
      const size_t sp = ps.rfind(U' ', kLimit);
      cut = sp == std::u32string::npos || sp == 0 ? kLimit : sp;
    }
    const std::u32string head = trim(ps.substr(0, cut));
    if (!head.empty()) out->push_back(u8(head));
    ps = trim(ps.substr(cut));
  }
  if (!ps.empty()) out->push_back(u8(ps));
}

bool read_exact(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

void send(FILE* f, const std::string& body) {
  const uint32_t n = uint32_t(body.size());
  const unsigned char h[4] = {uint8_t(n), uint8_t(n >> 8), uint8_t(n >> 16), uint8_t(n >> 24)};
  std::fwrite(h, 1, 4, f);
  std::fwrite(body.data(), 1, body.size(), f);
  std::fflush(f);
}

// The sounds that the model knows.
std::string vocabulary(const std::string& pack) {
  std::string err, out;
  auto g = mm_kokoro::Gguf::open(pack, &err);
  std::string_view bytes;
  vc::json::Value config;
  if (g && g->file("config.json", &bytes) && vc::json::parse(bytes, &config, &err))
    if (const auto* vocab = config.get("vocab"))
      for (const auto& sound : vocab->obj) out += sound.first;
  return out;
}

// Writes the GGUF's embedded g2p/ and unidic/ files once into a per-pack cache directory.
std::filesystem::path extract(const std::string& pack) {
  std::string err;
  auto g = mm_kokoro::Gguf::open(pack, &err);
  if (!g) throw std::runtime_error(err);
  const char* base = std::getenv("MM_KOKORO_G2P_CACHE");
  std::filesystem::path root = base && *base ? base : std::filesystem::temp_directory_path();
#if defined(_WIN32)
  const auto file = std::filesystem::u8path(pack);
  const auto user = std::string("windows");  // Windows' temp directory is per user
  const auto size = std::filesystem::file_size(file);
  const auto modified = std::filesystem::last_write_time(file).time_since_epoch().count();
  const auto process = _getpid();
#else
  struct stat st {};
  stat(pack.c_str(), &st);
  const auto user = std::to_string(getuid());
  const auto size = st.st_size;
  const auto modified = st.st_mtime;
  const auto process = getpid();
#endif
  root /= "kokoro-g2p-" + user + "-" + std::to_string(size) + "-" + std::to_string(modified);
#if defined(_WIN32)
  // Windows cannot replace a cached file while another helper has it open.
  std::filesystem::create_directories(root);
  vc::win::Handle extraction_lock(CreateFileW((root / ".extract.lock").c_str(), GENERIC_READ | GENERIC_WRITE,
                                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                                             FILE_ATTRIBUTE_NORMAL, nullptr));
  OVERLAPPED lock_range{};
  if (!extraction_lock || !LockFileEx(extraction_lock.get(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &lock_range))
    throw std::system_error(GetLastError(), std::system_category(), "lock Kokoro G2P cache");
#endif
  for (const auto& name : g->file_names()) {
    if (name.rfind("g2p/", 0) != 0 && name.rfind("unidic/", 0) != 0 && name.rfind("espeak-ng-data/", 0) != 0) continue;
    const auto dst = root / name;
    std::string_view bytes;
    g->file(name, &bytes);
    std::error_code ec;
    if (std::filesystem::exists(dst, ec) && std::filesystem::file_size(dst, ec) == bytes.size()) continue;
    std::filesystem::create_directories(dst.parent_path());
    auto tmp = dst;
    tmp += ".tmp" + std::to_string(process);
    std::ofstream(tmp, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
    std::filesystem::rename(tmp, dst);
  }
  return root;
}

}  // namespace

int main(int argc, char** argv) {
  // The protocol owns the original stdout; anything a library prints goes to stderr.
#if defined(_WIN32)
  _setmode(_fileno(stdin), _O_BINARY);
  FILE* proto = _fdopen(_dup(_fileno(stdout)), "wb");
  _dup2(_fileno(stderr), _fileno(stdout));
#else
  FILE* proto = fdopen(dup(1), "wb");
  dup2(2, 1);
#endif
  if (!proto) return 2;
#if defined(_WIN32)
  _setmode(_fileno(proto), _O_BINARY);
#endif
  std::filesystem::path root;
  std::string vocab;
  try {
    for (int i = 1; i + 1 < argc; i += 2) {
      if (!std::strcmp(argv[i], "--pack")) root = extract(argv[i + 1]), vocab = vocabulary(argv[i + 1]);
      else if (!std::strcmp(argv[i], "--root")) root = argv[i + 1];
    }
    if (root.empty()) throw std::runtime_error("usage: kokoro-g2p --pack kokoro.gguf | --root DIR");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kokoro-g2p: %s\n", e.what());
    return 2;
  }
  engine::models::kokoro_tts::MultilingualG2P g2p(root);
  std::vector<std::string> langs;
  {
    const char* env = std::getenv("MM_KOKORO_G2P_LANGS");
    std::string s = env && *env ? env : "a";
    for (size_t p = 0; p <= s.size();) {
      size_t e = s.find(',', p);
      if (e == std::string::npos) e = s.size();
      if (e > p) langs.push_back(s.substr(p, e - p));
      p = e + 1;
    }
  }
  for (const auto& l : langs) {  // warm eSpeak for the alphabetic languages (ja/zh load their tables on first use)
    if (l == "j" || l == "z") continue;
    try { g2p.phonemize("Warm up.", l); } catch (const std::exception& e) { std::fprintf(stderr, "kokoro-g2p warm-up %s: %s\n", l.c_str(), e.what()); }
  }
  std::string ready = "{\"id\":0,\"ready\":true,\"langs\":[";
  for (size_t i = 0; i < langs.size(); ++i) ready += (i ? "," : "") + vc::json::quote(langs[i]);
  ready += "],\"versions\":{\"helper\":\"kokoro-g2p (audio.cpp b913f2e multilingual G2P)\"}}";
  send(proto, ready);
  for (;;) {
    unsigned char h[4];
    if (!read_exact(stdin, h, 4)) return 0;
    const uint32_t n = uint32_t(h[0]) | uint32_t(h[1]) << 8 | uint32_t(h[2]) << 16 | uint32_t(h[3]) << 24;
    if (n > (64u << 20)) return 2;
    std::string body(n, '\0');
    if (n && !read_exact(stdin, body.data(), n)) return 0;
    double id = 0;
    try {
      vc::json::Value req;
      std::string err;
      if (!vc::json::parse(body, &req, &err)) throw std::runtime_error("bad request: " + err);
      id = req.number_or("id", 0);
      const std::string lang = req.string_or("lang", "a"), text = req.string_or("text", "");
      bool loaded = false;
      for (const auto& l : langs) loaded |= l == lang;
      if (!loaded) throw std::runtime_error("language '" + lang + "' not loaded (MM_KOKORO_G2P_LANGS)");
      std::vector<std::string> chunks;
      std::string para;
      auto flush = [&] {
        const std::u32string t = trim(u32(para));
        para.clear();
        if (!t.empty())
          chunk(u32(mm_kokoro::phonemize(u8(t), lang, vocab,
                                      [&](const std::string& part) {
                                        const bool english = lang == "a" || lang == "b";
                                        return g2p.phonemize(english ? mm_kokoro::spoken_english(part) : part, lang);
                                      })),
                &chunks);
      };
      for (size_t i = 0; i < text.size(); ++i) {  // paragraphs: split on runs of newlines
        if (text[i] == '\n') {
          if (!para.empty()) flush();
        } else {
          para += text[i];
        }
      }
      flush();
      std::string resp = "{\"id\":" + std::to_string((long long)id) + ",\"phonemes\":" +
                         vc::json::quote(chunks.empty() ? "" : chunks[0]) + ",\"chunks\":[";
      for (size_t i = 0; i < chunks.size(); ++i) resp += (i ? "," : "") + vc::json::quote(chunks[i]);
      send(proto, resp + "],\"error\":null}");
    } catch (const std::exception& e) {
      std::string what = e.what();
      if (what.size() > 500) what.resize(500);
      send(proto, "{\"id\":" + std::to_string((long long)id) + ",\"phonemes\":\"\",\"chunks\":[],\"error\":" +
                      vc::json::quote(what) + "}");
    }
  }
}
