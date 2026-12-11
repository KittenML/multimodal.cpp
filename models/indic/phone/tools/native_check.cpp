// native_check: encoder output of the native engine vs the vendor ORT encoder on the same native features.
//   native_check <assets> <fixtures.bin> <n_clips> [threads]   -> one JSON line per clip
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "native_encoder.h"
#include "mm_indic.h"

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const std::string assets = argv[1];
  const int n = std::atoi(argv[3]), th = argc > 4 ? std::atoi(argv[4]) : 4;
  std::ifstream f(argv[2], std::ios::binary);
  char magic[4]; uint32_t cnt; f.read(magic, 4); f.read((char*)&cnt, 4);
  mm_indic_config c{};
  c.assets_dir = assets.c_str(); c.language = "hi"; c.encoder_threads = th; c.small_threads = 1; c.allow_spinning = 1;
  mm_indic_engine* e = mm_indic_create(&c);
  if (!e) { std::fprintf(stderr, "%s\n", mm_indic_last_error(nullptr)); return 1; }
  indic_phone::NativeConfig nc; nc.assets = assets; nc.threads = th;
  indic_phone::NativeAsr nat(nc);
  for (uint32_t i = 0; i < cnt && (int)i < n; ++i) {
    uint32_t l, s; f.read((char*)&l, 4); std::string id(l, 0); f.read(&id[0], l);
    f.read((char*)&s, 4); std::vector<int16_t> pcm(s); f.read((char*)pcm.data(), (std::streamsize)s * 2);
    int64_t valid = 0;
    int64_t F = mm_indic_features(e, pcm.data(), pcm.size(), nullptr, 0, &valid);
    std::vector<float> feats((size_t)F * 80);
    mm_indic_features(e, pcm.data(), pcm.size(), feats.data(), F, &valid);
    std::vector<float> ref((size_t)1024 * (F / 8 + 4));
    int64_t Tr = mm_indic_encode_features(e, feats.data(), F, valid, ref.data(), ref.size());
    int64_t Tn = 0;
    auto out = nat.encode(feats.data(), F, valid, &Tn);
    double maxd = 0, maxr = 0, se = 0, sr = 0;
    for (int64_t t = 0; t < Tn && t < Tr; ++t)
      for (int k = 0; k < 1024; ++k) {
        const double a = out[(size_t)t * 1024 + k], b = ref[(size_t)k * Tr + t];
        maxd = std::max(maxd, std::fabs(a - b)); maxr = std::max(maxr, std::fabs(b));
        se += (a - b) * (a - b); sr += b * b;
      }
    std::printf("{\"id\":\"%s\",\"F\":%lld,\"T_ref\":%lld,\"T_nat\":%lld,\"max_abs_diff\":%.3e,\"max_abs_ref\":%.3e,\"rel_rms\":%.3e}\n",
                id.c_str(), (long long)F, (long long)Tr, (long long)Tn, maxd, maxr, std::sqrt(se / std::max(sr, 1e-30)));
    std::fflush(stdout);
  }
  mm_indic_destroy(e);
  return 0;
}
