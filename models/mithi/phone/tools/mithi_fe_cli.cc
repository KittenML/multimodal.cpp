// mithi_fe_cli: parity + timing driver for the native Mithi front end.
//   mithi_fe_cli spacy  --data D --check spacy_check.jsonl            tokens / features / tags vs spaCy
//   mithi_fe_cli golden --assets A --data D --helper H --espeak E --inp golden.jsonl [--out diffs.jsonl]
//        per record: every stage vs the reference (norm, each G2P call, ps from the reference norm, ps, ids,
//        words, tok_word, sp ids/owners, split pieces); prints a JSON summary
//   mithi_fe_cli text --assets A --data D --helper H --espeak E --lang hi "text"   (products for one text)
//   mithi_fe_cli norm --data D --inp norm_cases.jsonl     {"lang","text","norm"}: the normaliser against the
//        reference's output; prints each difference and fails if there is one
#if !defined(_WIN32)
#include <signal.h>
#endif

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "maya_norm.h"
#include "mithi_fe.h"
#include "misaki_en.h"
#include "nlohmann/json.hpp"
#include "spacy_en.h"

using namespace mfe;
using nlohmann::json;

static std::string arg(int argc, char** argv, const char* k, const char* d = "") {
  for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == k) return argv[i + 1];
  return d;
}

static std::string u8(const U32& s) { return to_utf8(s); }
static std::vector<int> vi(const json& j) { std::vector<int> v; for (auto& x : j) v.push_back(x.get<int>()); return v; }

int main(int argc, char** argv) {
#if !defined(_WIN32)
  signal(SIGPIPE, SIG_IGN);
#endif
  if (argc < 2) { std::fprintf(stderr, "usage: mithi_fe_cli spacy|golden|text|norm ...\n"); return 2; }
  std::string mode = argv[1];
  std::string err;
  if (mode == "spacy") {
    SpacyEn sp;
    if (!sp.init(arg(argc, argv, "--data"), &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::ifstream f(arg(argc, argv, "--check"));
    std::string line;
    long docs = 0, tok_ok = 0, feat_ok = 0, tag_ok = 0, toks = 0, tagged = 0, shown = 0;
    std::map<int, long> feat_bad;
    while (std::getline(f, line)) {
      auto r = json::parse(line);
      ++docs;
      auto t = sp.tokenize(from_utf8(r["text"].get<std::string>()));
      bool same = t.size() == r["tokens"].size();
      for (size_t i = 0; same && i < t.size(); ++i)
        same = u8(t[i].text) == r["tokens"][i][0].get<std::string>() &&
               (t[i].spacy ? " " : "") == r["tokens"][i][1].get<std::string>();
      if (!same) {
        if (shown++ < 8) {
          std::string a, b;
          for (auto& x : t) a += "[" + u8(x.text) + (x.spacy ? "_" : "") + "]";
          for (auto& x : r["tokens"]) b += "[" + x[0].get<std::string>() + (x[1].get<std::string>().empty() ? "" : "_") + "]";
          std::fprintf(stderr, "TOK  ours %s\n     ref  %s\n", a.c_str(), b.c_str());
        }
        continue;
      }
      ++tok_ok;
      std::vector<uint64_t> fe;
      sp.features(t, &fe);
      bool fok = true;
      for (size_t i = 0; i < t.size(); ++i)
        for (int k = 0; k < 6; ++k)
          if (std::to_string(fe[i * 6 + k]) != r["feats"][i][k].get<std::string>()) {
            fok = false;
            feat_bad[k]++;
            if (shown++ < 16) std::fprintf(stderr, "FEAT %d tok '%s' ours %llu ref %s\n", k, u8(t[i].text).c_str(),
                                         static_cast<unsigned long long>(fe[i * 6 + k]), r["feats"][i][k].get<std::string>().c_str());
          }
      feat_ok += fok;
      sp.tag(&t);
      bool tok_tags = true;
      for (size_t i = 0; i < t.size(); ++i) {
        ++toks;
        if (t[i].tag == r["tokens"][i][6].get<std::string>()) ++tagged;
        else tok_tags = false;
      }
      tag_ok += tok_tags;
    }
    json s = {{"docs", docs}, {"tokens_identical_docs", tok_ok}, {"features_identical_docs", feat_ok},
              {"tags_identical_docs", tag_ok}, {"tokens", toks}, {"tags_identical", tagged}};
    for (auto& kv : feat_bad) s["feat_bad_" + std::to_string(kv.first)] = kv.second;
    std::printf("%s\n", s.dump().c_str());
    return 0;
  }
  if (mode == "norm") {
    MayaNormalizer maya;
    if (!maya.init(arg(argc, argv, "--data"), &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::ifstream f(arg(argc, argv, "--inp"));
    std::string line;
    long n = 0, bad = 0;
    while (std::getline(f, line)) {
      const auto r = json::parse(line);
      ++n;
      const std::string got = u8(maya.normalise_text(from_utf8(r["text"].get<std::string>()), r["lang"].get<std::string>()));
      if (got == r["norm"].get<std::string>()) continue;
      ++bad;
      std::printf("%s\n", json{{"lang", r["lang"]}, {"text", r["text"]}, {"want", r["norm"]}, {"got", got}}.dump().c_str());
    }
    std::fprintf(stderr, "%ld cases, %ld differ\n", n, bad);
    return bad || !n ? 1 : 0;
  }
  FrontEndConfig cfg{arg(argc, argv, "--assets"), arg(argc, argv, "--data"), arg(argc, argv, "--helper"),
                     arg(argc, argv, "--espeak")};
  MithiFrontEnd fe;
  auto t0 = std::chrono::steady_clock::now();
  if (!fe.init(cfg, &err)) { std::fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
  double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (mode == "text") {
    Products p;
    std::string lang = arg(argc, argv, "--lang", "en");
    if (!fe.run(from_utf8(argv[argc - 1]), lang, &p, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    json o = {{"norm", u8(p.norm)}, {"ps", u8(p.ps)}, {"ids", p.ids}, {"n_groups", p.n_groups}, {"sp_ids", p.sp_ids},
              {"sp_owner", p.sp_owner}, {"init_ms", init_ms}};
    std::vector<std::string> w;
    for (auto& x : p.words) w.push_back(u8(x));
    o["words"] = w;
    std::printf("%s\n", o.dump().c_str());
    return 0;
  }
  if (mode != "golden") return 2;
  std::ifstream f(arg(argc, argv, "--inp"));
  std::string outp = arg(argc, argv, "--out");
  std::ofstream out;
  if (!outp.empty()) out.open(outp);
  std::string line;
  std::map<std::string, long> c;
  double fe_ms = 0;
  while (std::getline(f, line)) {
    auto r = json::parse(line);
    if (r.contains("error")) { c["ref_error"]++; continue; }
    c["n"]++;
    std::string lang = r["lang"];
    U32 text = from_utf8(r["text"].get<std::string>());
    json d = {{"id", r["id"]}, {"lang", lang}};
    bool all = true;
    // stage: normaliser
    U32 norm = fe.normalizer()->normalise_text(text, lang);
    bool norm_ok = u8(norm) == r["norm"].get<std::string>();
    c["norm_ok"] += norm_ok;
    if (!norm_ok) { d["norm"] = {u8(norm), r["norm"]}; all = false; }
    // stage: each G2P call with the reference input
    for (auto& g : r["g2p"]) {
      std::string eng = g[0];
      U32 in = from_utf8(g[1].get<std::string>()), o;
      bool ok = eng == "en" ? fe.g2p_en(in, &o, &err) : fe.g2p_espeak(eng, in, &o, &err);
      if (!ok) { c["g2p_fail"]++; d["g2p_err"] = err; all = false; continue; }
      bool same = u8(o) == g[2].get<std::string>();
      c[std::string("g2p_") + (eng == "en" ? "en" : "espeak") + "_calls"]++;
      c[std::string("g2p_") + (eng == "en" ? "en" : "espeak") + "_ok"] += same;
      if (!same) { d["g2p"].push_back({eng, g[1], u8(o), g[2]}); all = false; }
    }
    // stage: phonemes from the reference norm
    U32 ps_rn;
    if (fe.phonemize_norm(text, from_utf8(r["norm"].get<std::string>()), lang, &ps_rn, &err)) {
      bool same = u8(ps_rn) == r["ps"].get<std::string>();
      c["ps_from_ref_norm_ok"] += same;
      if (!same) { d["ps_rn"] = {u8(ps_rn), r["ps"]}; all = false; }
    }
    // full products
    Products p;
    auto a = std::chrono::steady_clock::now();
    if (!fe.run(text, lang, &p, &err)) { c["run_fail"]++; d["run_err"] = err; out << d.dump() << "\n"; continue; }
    fe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    bool ps_ok = u8(p.ps) == r["ps"].get<std::string>();
    bool ids_ok = p.ids == vi(r["ids"]);
    std::vector<std::string> ws;
    for (auto& x : p.words) ws.push_back(u8(x));
    bool words_ok = ws == r["words"].get<std::vector<std::string>>();
    bool tw_ok = p.tok_word == vi(r["tok_word"]) && p.n_groups == r["n_groups"].get<int>();
    bool sp_ok = p.sp_ids == vi(r["sp_ids"]) && p.sp_owner == vi(r["sp_owner"]);
    c["ps_ok"] += ps_ok; c["ids_ok"] += ids_ok; c["words_ok"] += words_ok; c["tok_word_ok"] += tw_ok; c["sp_ok"] += sp_ok;
    // SentencePiece isolated: reference words -> pieces
    {
      std::vector<U32> rw;
      for (auto& w : r["words"]) for (auto& x : split_ws(from_utf8(w.get<std::string>()))) rw.push_back(x);
      std::vector<int> raw, ids, own;
      fe.pieces(rw, &raw, &ids, &own);
      bool same = ids == vi(r["sp_ids"]) && own == vi(r["sp_owner"]);
      c["sp_from_ref_words_ok"] += same;
      if (!same) { d["sp_rw"] = {raw, r["sp_raw"]}; all = false; }
    }
    if (!words_ok) { d["words"] = {ws, r["words"]}; all = false; }
    if (!ps_ok) { d["ps"] = {u8(p.ps), r["ps"]}; all = false; }
    if (r.contains("pieces")) {
      std::vector<U32> pcs;
      if (fe.split_text(text, lang, 400, &pcs, &err)) {
        std::vector<std::string> pv;
        for (auto& x : pcs) pv.push_back(u8(x));
        bool same = pv == r["pieces"].get<std::vector<std::string>>();
        c["pieces_ok"] += same;
        if (!same) { d["pieces"] = {pv, r["pieces"]}; all = false; }
      }
    }
    bool e2e = ps_ok && ids_ok && words_ok && tw_ok && sp_ok;
    c["all_products_ok"] += e2e;
    if (!all && out.is_open()) out << d.dump() << "\n";
  }
  json s(c);
  s["init_ms"] = init_ms;
  s["fe_ms_total"] = fe_ms;
  std::printf("%s\n", s.dump().c_str());
  return 0;
}
