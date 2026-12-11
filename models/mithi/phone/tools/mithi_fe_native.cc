// mithi_fe_native: native drop-in for models/mithi/frontend/mithi_fe_helper.py (same JSON-lines protocol), so the
// Mithi backends can run their front end with no Python in the serving path. GPL espeak-ng stays in
// its own process (multimodal-gpl-g2p), started by this one.
//
//   mithi_fe_native [ignored positional] --assets A [--warm en,hi] [--fe-data D] [--gpl-helper H] [--espeak-data E]
// Defaults are next to this executable: mithi_fe_data/, multimodal-gpl-g2p, espeak-ng-data/. The ignored positional
// lets an engine that spawns `<helper_python> <helper_script> --assets A` use helper_python = this binary.
//   request : {"id": <int>, "text": <str>, "lang": "en", "max_phonemes": 400}
//   response: {"id": <int>, "pieces": [{"ids", "tok_word", "has_words", "n_words", "sp_ids", "sp_owner", "n_ps"}]}
//             or {"id": <int>, "error": <str>}
#include <limits.h>
#include <algorithm>
#include <signal.h>
#include <unistd.h>

#include <cstdio>
#include <iostream>
#include <string>

#include "mithi_fe.h"
#include "nlohmann/json.hpp"

using namespace mfe;
using nlohmann::json;

static std::string exe_dir() {
  char buf[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return ".";
  buf[n] = 0;
  std::string s(buf);
  size_t k = s.rfind('/');
  return k == std::string::npos ? "." : s.substr(0, k);
}

static bool run(MithiFrontEnd& fe, const std::string& text, const std::string& lang, int maxp, json* pieces,
                std::string* err) {
  const auto& L = MithiFrontEnd::languages();
  if (std::find(L.begin(), L.end(), lang) == L.end()) { *err = "ValueError: unknown language " + lang; return false; }
  U32 t = from_utf8(text);
  if (strip(t).empty()) { *err = "ValueError: empty text"; return false; }
  std::vector<U32> parts;
  if (!fe.split_text(t, lang, maxp, &parts, err)) return false;
  *pieces = json::array();
  for (auto& p : parts) {
    Products r;
    if (!fe.run(p, lang, &r, err)) return false;
    bool has = r.n_groups == static_cast<int>(r.words.size());
    json o = {{"ids", r.ids}, {"tok_word", r.tok_word}, {"has_words", has ? 1 : 0},
              {"n_words", static_cast<int>(r.words.size())},
              {"sp_ids", has ? json(r.sp_ids) : json::array()}, {"sp_owner", has ? json(r.sp_owner) : json::array()},
              {"n_ps", static_cast<int>(r.ps.size())}};
    pieces->push_back(o);
  }
  return true;
}

int main(int argc, char** argv) {
  signal(SIGPIPE, SIG_IGN);
  std::string ed = exe_dir();
  FrontEndConfig cfg{"", ed + "/mithi_fe_data", ed + "/multimodal-gpl-g2p", ed + "/espeak-ng-data"};
  std::string warm = "en";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--assets") cfg.assets = next();
    else if (a == "--warm") warm = next();
    else if (a == "--fe-data") cfg.data = next();
    else if (a == "--gpl-helper") cfg.helper_exe = next();
    else if (a == "--espeak-data") cfg.espeak_data = next();
  }
  MithiFrontEnd fe;
  std::string err;
  if (cfg.assets.empty() || !fe.init(cfg, &err)) {
    std::fprintf(stderr, "mithi_fe_native: init failed: %s\n", err.c_str());
    return 1;
  }
  size_t s = 0;
  while (s <= warm.size()) {
    size_t e = warm.find(',', s);
    std::string lg = warm.substr(s, e == std::string::npos ? std::string::npos : e - s);
    if (!lg.empty()) { json p; run(fe, lg == "en" ? "Hello there." : "\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87", lg, 400, &p, &err); }
    if (e == std::string::npos) break;
    s = e + 1;
  }
  std::cout << json({{"ready", true}, {"pid", static_cast<int>(getpid())}}).dump() << "\n" << std::flush;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    json res;
    json rid = nullptr;
    auto req = json::parse(line, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
      res = {{"id", rid}, {"error", "JSONDecodeError: bad request"}};
    } else {
      rid = req.value("id", json(nullptr));
      json pieces;
      std::string e2;
      if (!req.contains("text") || !req["text"].is_string()) res = {{"id", rid}, {"error", "KeyError: 'text'"}};
      else if (run(fe, req["text"].get<std::string>(), req.value("lang", std::string("en")), req.value("max_phonemes", 400), &pieces, &e2))
        res = {{"id", rid}, {"pieces", pieces}};
      else res = {{"id", rid}, {"error", e2.substr(0, 300)}};
    }
    std::cout << res.dump(-1, ' ', false, json::error_handler_t::replace) << "\n" << std::flush;
  }
  return 0;
}
