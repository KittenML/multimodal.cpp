// models/vieneu/cuda/tools/fe_cli.cc: native front end over a JSONL of {"text": ...} -> one JSON line per text
// (chunks: normalised text, phonemes, prompt ids, frame cap, pause). Parity tool against tools/fe_ref.py.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "../vn_frontend.h"

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: fe_cli <libsea_g2p_rs.so> <sea_g2p.bin> <pack.bin> <texts.jsonl>\n");
    return 1;
  }
  std::ifstream f(argv[3], std::ios::binary);
  char pre[16];
  f.read(pre, 16);
  uint64_t hl = 0;
  std::memcpy(&hl, pre + 8, 8);
  std::string hj(hl, '\0');
  f.read(&hj[0], (std::streamsize)hl);
  vc::json::Value h;
  std::string err;
  if (!vc::json::parse(hj, &h, &err)) return 2;
  const auto* cfg = h.get("config");
  vn::Frontend fe;
  err = fe.load(argv[1], argv[2], *h.get("tokenizer"), (int)cfg->get("default_style_token_id")->num,
                (int)cfg->get("text_prompt_start_token_id")->num, (int)cfg->get("text_prompt_end_token_id")->num);
  if (!err.empty()) {
    std::fprintf(stderr, "frontend: %s\n", err.c_str());
    return 3;
  }
  std::ifstream in(argv[4]);
  std::string line;
  while (std::getline(in, line)) {
    vc::json::Value v;
    if (!vc::json::parse(line, &v, &err)) continue;
    vn::FrontendResult r;
    err = fe.prepare(v.string_or("text", ""), 256, 300, &r);
    std::string o = "{\"error\":" + vc::json::quote(err) + ",\"chunks\":[";
    for (size_t i = 0; i < r.chunks.size(); ++i) {
      o += i ? "," : "";
      o += "{\"text\":" + vc::json::quote(r.texts[i]) + ",\"phonemes\":" + vc::json::quote(r.phonemes[i]) + ",\"ids\":[";
      for (size_t k = 0; k < r.chunks[i].ids.size(); ++k) o += (k ? "," : "") + std::to_string(r.chunks[i].ids[k]);
      char b[96];
      std::snprintf(b, sizeof b, "],\"cap\":%d,\"pause\":%.2f}", r.chunks[i].cap, r.chunks[i].pause_after_s);
      o += b;
    }
    std::cout << o << "]}\n";
  }
  return 0;
}
