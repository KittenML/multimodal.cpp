// The SHA-256 that `multimodal pull` checks files with: the FIPS 180 test vectors, and the CPU's SHA instructions (when
// this machine has them) against the portable code on random lengths, offsets and streaming chunks.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../models/vieneu/cpu/sha256.h"

int main() {
  std::printf("sha256: %s\n", vcvn::sha256_hw::blocks() ? "the CPU's SHA instructions and the portable code"
                                                        : "the portable code only; this CPU has no SHA instructions");
  const std::pair<std::string, const char*> vectors[] = {
      {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
      {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
       "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
      {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
  };
  for (const bool hardware : {true, false})
    for (const auto& [data, digest] : vectors) {
      vcvn::Sha256 s(hardware);
      s.update(data.data(), data.size());
      assert(s.hex() == digest);
    }

  std::mt19937 random(1);
  std::vector<uint8_t> data(1 << 20);
  for (auto& byte : data) byte = uint8_t(random());
  for (int trial = 0; trial < 3000; ++trial) {
    // Every length around the block and padding edges first, then random ones, a few up to 1 MiB.
    const size_t length = trial < 300 ? size_t(trial) : random() % (trial % 50 ? 4096 : data.size() - 64);
    const uint8_t* start = data.data() + random() % 64;  // any alignment
    vcvn::Sha256 portable(false), streamed;
    portable.update(start, length);
    for (size_t done = 0; done < length;) {
      const size_t chunk = std::min<size_t>(random() % (trial % 3 ? 200 : 20000), length - done);
      streamed.update(start + done, chunk);
      done += chunk;
    }
    assert(portable.hex() == streamed.hex());
  }
  std::puts("sha256: ok");
}
