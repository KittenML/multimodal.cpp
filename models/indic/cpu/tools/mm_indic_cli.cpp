// mm_indic_cli: transcribe WAV files (mono 16 kHz PCM16) listed on the command line, print
// "<file>\t<ms>\t<text>" plus per-stage times. Used for S0/S1 screens on the CPU host only.
#include "mm_indic.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<int16_t> read_wav(const char *path) {
  std::ifstream f(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (b.size() < 44 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4)) {
    std::fprintf(stderr, "not a WAV: %s\n", path);
    std::exit(2);
  }
  size_t p = 12;
  while (p + 8 <= b.size()) {
    uint32_t sz;
    std::memcpy(&sz, b.data() + p + 4, 4);
    if (!std::memcmp(b.data() + p, "data", 4)) {
      std::vector<int16_t> s(sz / 2);
      std::memcpy(s.data(), b.data() + p + 8, s.size() * 2);
      return s;
    }
    p += 8 + sz + (sz & 1);
  }
  std::fprintf(stderr, "no data chunk: %s\n", path);
  std::exit(2);
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <assets> <ctc|rnnt> <threads> [--encoder P] [--repeat N] [--nocache] wav...\n", argv[0]);
    return 2;
  }
  mm_indic_config c{};
  c.assets_dir = argv[1];
  c.language = "hi";
  c.decoding = std::strcmp(argv[2], "rnnt") == 0;
  c.encoder_threads = std::atoi(argv[3]);
  c.small_threads = 1;
  c.allow_spinning = 1;
  c.rnnt_cache = 1;
  int repeat = 1, i = 4;
  for (; i < argc && !std::strncmp(argv[i], "--", 2); ++i) {
    if (!std::strcmp(argv[i], "--encoder")) c.encoder_path = argv[++i];
    else if (!std::strcmp(argv[i], "--repeat")) repeat = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--nocache")) c.rnnt_cache = 0;
    else if (!std::strcmp(argv[i], "--nospin")) c.allow_spinning = 0;
    else if (!std::strcmp(argv[i], "--dthreads")) c.decoder_threads = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--cores")) c.thread_cores = argv[++i];
    else if (!std::strcmp(argv[i], "--ctcfast")) c.ctc_fast = 1;
    else if (!std::strcmp(argv[i], "--block")) c.joint_block = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--pool")) c.global_pool = std::atoi(argv[++i]);
  }
  mm_indic_engine *e = mm_indic_create(&c);
  if (!e) { std::fprintf(stderr, "create failed: %s\n", mm_indic_last_error(nullptr)); return 1; }
  std::vector<char> out(1 << 16);
  for (; i < argc; ++i) {
    auto pcm = read_wav(argv[i]);
    for (int r = 0; r < repeat; ++r) {
      double st[MM_INDIC_NSTATS] = {0};
      int n = mm_indic_transcribe_pcm16(e, pcm.data(), pcm.size(), out.data(), out.size(), st);
      if (n < 0) { std::fprintf(stderr, "error: %s\n", mm_indic_last_error(e)); return 1; }
      std::printf("%s\t%.2f\tfe=%.2f enc=%.2f dec=%.2f T=%.0f decruns=%.0f steps=%.0f tok=%.0f pred=%.2f joint=%.2f "
                  "head=%.2f fb=%.0f jruns=%.0f\t%s\n", argv[i], st[3], st[0], st[1], st[2], st[4], st[5], st[6], st[7],
                  st[8], st[9], st[10], st[11], st[12], out.data());
    }
  }
  mm_indic_destroy(e);
  return 0;
}
