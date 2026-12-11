// vn-prompt-test: parity of the C++ prompt port (vn_prompt) against the vendor Python.
//   --pack DIR      the arm64 pack (tokenizer.json, vieneu.vcpk, voices/)
//   --fixtures DIR  prep_assets.py output: meta.json + prompt_<fid>.f32 (vendor _embed_rows incl. anchor)
//   --corpus FILE   make_prompt_corpus.py output (ids, maxf, syl per chunk)
// Checks: token ids == HF tokenizers; T and every prompt float bit-identical to numpy; max_expected_frames and
// syllable_count == vendor. Prints one JSON summary line; exit 1 on any mismatch.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"
#include "../vn_prompt.h"

using namespace vc::vieneu;

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main(int argc, char** argv) {
  std::string pack, fixtures, corpus;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--pack") pack = argv[i + 1];
    else if (a == "--fixtures") fixtures = argv[i + 1];
    else if (a == "--corpus") corpus = argv[i + 1];
  }
  PhonemeTokenizer tok;
  std::string err;
  if (!tok.load_json(slurp(pack + "/tokenizer.json"), &err)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 2; }
  int bad = 0, n_ids = 0, n_maxf = 0, n_syl = 0, n_chunks = 0, n_prompt = 0, n_nonnfc = 0;
  std::string first_bad;
  if (!corpus.empty()) {
    std::ifstream f(corpus);
    std::string line;
    while (std::getline(f, line)) {
      vc::json::Value v;
      if (!vc::json::parse(line, &v, &err)) continue;
      n_chunks++;
      const std::string ph = v.string_or("ph", "");
      if (!v.bool_or("nfc", true)) n_nonnfc++;
      std::vector<int32_t> want;
      if (auto* a = v.get("ids")) for (auto& x : a->arr) want.push_back((int32_t)x.num);
      const auto got = tok.encode(ph);
      if (got == want) n_ids++;
      else { bad++; if (first_bad.empty()) first_bad = "ids: " + ph; }
      if (max_expected_frames(ph) == (int)v.number_or("maxf", -1)) n_maxf++;
      else { bad++; if (first_bad.empty()) first_bad = "maxf: " + ph + " got " + std::to_string(max_expected_frames(ph)); }
      if (syllable_count(ph) == (int)v.number_or("syl", -1)) n_syl++;
      else { bad++; if (first_bad.empty()) first_bad = "syl: " + ph; }
    }
  }
  if (!fixtures.empty()) {
    // pack embeddings
    int fd = open((pack + "/vieneu.vcpk").c_str(), O_RDONLY);
    struct stat st;
    fstat(fd, &st);
    const char* base = (const char*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    uint64_t n;
    memcpy(&n, base + 8, 8);
    std::map<std::string, uint64_t> off;
    for (uint64_t i = 0; i < n; ++i) {
      const char* e = base + 16 + i * 120;
      uint64_t o;
      memcpy(&o, e + 104, 8);
      off[std::string(e, strnlen(e, 64))] = o;
    }
    const uint16_t* et = (const uint16_t*)(base + off.at("emb.text"));
    const uint16_t* ea = (const uint16_t*)(base + off.at("emb.audio"));
    vc::json::Value idx;
    vc::json::parse(slurp(pack + "/voices/index.json"), &idx, &err);
    const std::string vid = idx.arr.at(0).string_or("id", "");
    std::string an = slurp(pack + "/voices/" + vid + ".anchor.f32"), cs = slurp(pack + "/voices/" + vid + ".codes.i32");
    std::vector<float> anchor(768);
    memcpy(anchor.data(), an.data(), 768 * 4);
    std::vector<int32_t> codes(cs.size() / 4);
    memcpy(codes.data(), cs.data(), cs.size());
    // fixture anchor must equal the pack's default voice anchor
    std::string fa = slurp(fixtures + "/anchor.f32");
    if (fa != an) { bad++; if (first_bad.empty()) first_bad = "anchor differs from fixtures/anchor.f32"; }
    vc::json::Value meta;
    vc::json::parse(slurp(fixtures + "/meta.json"), &meta, &err);
    PromptConfig pc;
    for (auto& m : meta.arr) {
      const std::string ph = m.string_or("phonemes", ""), fid = m.string_or("fid", "");
      auto rows = build_rows(pc, tok.encode(ph), codes.data(), (int)(codes.size() / 16));
      const size_t T = rows.size() / 17;
      std::vector<float> emb(T * 768);
      embed_rows(pc, rows, et, ea, 1024, anchor.data(), emb.data());
      std::string ref = slurp(fixtures + "/prompt_" + fid + ".f32");
      const bool same = (int)T == (int)m.number_or("T", -1) && ref.size() == emb.size() * 4 &&
                        memcmp(ref.data(), emb.data(), ref.size()) == 0;
      const bool mf = std::min(300, max_expected_frames(ph)) == (int)m.number_or("maxf", -1);
      if (same && mf) n_prompt++;
      else { bad++; if (first_bad.empty()) first_bad = "prompt " + fid + (same ? " maxf" : " bytes"); }
    }
  }
  printf("{\"kind\":\"vn_prompt_test\",\"chunks\":%d,\"ids_equal\":%d,\"maxf_equal\":%d,\"syl_equal\":%d,"
         "\"prompts_bit_identical\":%d,\"non_nfc_inputs\":%d,\"mismatches\":%d,\"first_mismatch\":%s}\n",
         n_chunks, n_ids, n_maxf, n_syl, n_prompt, n_nonnfc, bad, vc::json::quote(first_bad).c_str());
  return bad ? 1 : 0;
}
