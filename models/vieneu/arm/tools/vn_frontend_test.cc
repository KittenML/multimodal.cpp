// vn-frontend-test: parity of the C++ text frontend (vn_frontend + SEA-G2P C ABI) against the vendor Python
// --dict sea_g2p.bin --corpus make_frontend_corpus.py output. Compares chunks, gaps and the
// phonemes of every chunk; prints one JSON summary line (+ the first mismatches on stderr); exit 1 on any mismatch.
// --bench N: also times chunk_text + phonemize_chunk over the corpus N times (frontend cost per text).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"
#include "../vn_frontend.h"

using namespace vc::vieneu;

int main(int argc, char** argv) {
  std::string dict, corpus;
  int bench = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--dict") dict = argv[i + 1];
    else if (a == "--corpus") corpus = argv[i + 1];
    else if (a == "--bench") bench = atoi(argv[i + 1]);
  }
  std::string err;
  auto fe = TextFrontend::open(dict, &err);
  if (!fe) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
  std::ifstream f(corpus);
  std::string line;
  int n = 0, ok_chunks = 0, ok_gaps = 0, ok_ph = 0, n_chunks = 0, shown = 0;
  std::vector<std::string> texts;
  while (std::getline(f, line)) {
    vc::json::Value v;
    if (!vc::json::parse(line, &v, &err)) continue;
    n++;
    const std::string text = v.string_or("text", "");
    texts.push_back(text);
    std::vector<std::string> want_c, want_g, want_p;
    for (auto& x : v.get("chunks")->arr) want_c.push_back(x.str);
    for (auto& x : v.get("gaps")->arr) want_g.push_back(x.str);
    for (auto& x : v.get("phonemes")->arr) want_p.push_back(x.str);
    const auto got = fe->chunk_text(text);
    const bool cok = got.chunks == want_c, gok = got.gaps == want_g;
    ok_chunks += cok;
    ok_gaps += gok;
    if ((!cok || !gok) && shown < 5) {
      shown++;
      fprintf(stderr, "CHUNK MISMATCH text=%s\n  want=%zu got=%zu\n", vc::json::quote(text).c_str(), want_c.size(), got.chunks.size());
      for (size_t k = 0; k < std::max(want_c.size(), got.chunks.size()); ++k)
        fprintf(stderr, "  [%zu] want=%s\n       got =%s\n", k, k < want_c.size() ? vc::json::quote(want_c[k]).c_str() : "-",
                k < got.chunks.size() ? vc::json::quote(got.chunks[k]).c_str() : "-");
    }
    for (size_t k = 0; k < want_c.size(); ++k) {  // phonemes on the vendor's chunks (independent of chunking)
      n_chunks++;
      const std::string ph = fe->phonemize_chunk(want_c[k]);
      if (k < want_p.size() && ph == want_p[k]) ok_ph++;
      else if (shown < 10) {
        shown++;
        fprintf(stderr, "PHONEME MISMATCH chunk=%s\n  want=%s\n  got =%s\n", vc::json::quote(want_c[k]).c_str(),
                k < want_p.size() ? vc::json::quote(want_p[k]).c_str() : "-", vc::json::quote(ph).c_str());
      }
    }
  }
  double ms_per_text = -1;
  if (bench > 0) {
    auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int r = 0; r < bench; ++r)
      for (auto& t : texts) {
        auto c = fe->chunk_text(t);
        for (auto& ch : c.chunks) sink += fe->phonemize_chunk(ch).size();
      }
    ms_per_text = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (bench * (double)texts.size());
    if (sink == 0) fprintf(stderr, "empty\n");
  }
  const int bad = (n - ok_chunks) + (n - ok_gaps) + (n_chunks - ok_ph);
  printf("{\"kind\":\"vn_frontend_test\",\"texts\":%d,\"chunks_equal\":%d,\"gaps_equal\":%d,\"chunk_phonemes\":%d,"
         "\"phonemes_equal\":%d,\"mismatches\":%d,\"ms_per_text\":%.3f}\n", n, ok_chunks, ok_gaps, n_chunks, ok_ph, bad, ms_per_text);
  return bad ? 1 : 0;
}
