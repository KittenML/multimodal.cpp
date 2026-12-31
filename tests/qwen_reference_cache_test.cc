// The Qwen3-TTS voice reference cache: exact clips, least recently used out, both caps, failed encodes retried.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "../models/qwen_native/reference_cache.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  int encodes = 0;
  vc::qwen_native::ReferenceCache<int> cache(2, 10);  // two clips, ten samples
  const auto get = [&](const std::vector<float>& pcm, bool fails = false) {
    return cache.get(pcm, [&] { return fails ? nullptr : std::make_shared<int>(++encodes); });
  };
  const std::vector<float> a{1, 2, 3, 4}, b{1, 2, 3, 5}, c{6, 7, 8, 9};
  CHECK(!get(a, true) && encodes == 0);                   // a failed encode is not kept
  CHECK(*get(a) == 1 && *get(a) == 1);                    // a repeat is not encoded again
  CHECK(*get(b) == 2);                                    // one sample apart is another clip
  const auto held = get(a);                               // b is now the least recently used
  CHECK(*get(c) == 3 && *get(a) == 1 && *get(b) == 4);    // two entries: c dropped b, then b dropped c
  CHECK(*get({1, 1, 1, 1, 1, 1, 1}) == 5 && *held == 1);  // 4 + 4 + 7 samples: both others dropped, a still usable
  CHECK(*get(b) == 6);
  const std::vector<float> long_clip(11, 0.5f);
  CHECK(*get(long_clip) == 7 && *get(long_clip) == 8 && *get(b) == 6);  // over the cap alone: not kept, nothing dropped

  vc::qwen_native::ReferenceCache<int> shared(16, 1000);
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t)
    threads.emplace_back([&shared, t] {
      for (int i = 0; i < 2000; ++i) {
        const int voice = (i + t) % 24;  // more voices than entries, so hits, misses and drops overlap
        const std::vector<float> pcm(8, static_cast<float>(voice));
        const auto got = shared.get(pcm, [voice] { return std::make_shared<int>(voice); });
        if (*got != voice) std::abort();
      }
    });
  for (auto& thread : threads) thread.join();
  return 0;
}
