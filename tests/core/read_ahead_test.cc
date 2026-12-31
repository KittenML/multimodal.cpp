// vc::ReadAhead: reads the parts it is given and no more, and stops when the loading is over.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>

#include "mm_test.h"
#include "vc/read_ahead.h"
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {
// How many bytes this process has read from files, or 0 where that is not known.
uint64_t bytes_read() {
#ifdef _WIN32
  if (IO_COUNTERS io{}; GetProcessIoCounters(GetCurrentProcess(), &io)) return io.ReadTransferCount;
#else
  std::ifstream io("/proc/self/io");
  uint64_t count = 0;
  for (std::string name; io >> name >> count;)
    if (name == "rchar:") return count;
#endif
  return 0;
}
}  // namespace

TEST(reads_its_parts_and_stops_with_the_loading) {
  const auto dir = fs::temp_directory_path() / "mm_read_ahead_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  constexpr uint64_t kSize = 20'000'003, kLarge = uint64_t{2} << 30;
  std::vector<vc::ReadAhead::Part> parts{{dir / "missing.gguf"}};
  for (const char* name : {"model.gguf", "voices.gguf", "decoder.gguf"}) {
    parts.push_back({dir / name});
    std::ofstream(parts.back().file, std::ios::binary).put('x');
    fs::resize_file(parts.back().file, kSize);
  }
  { vc::ReadAhead unused; }

  const bool counted = bytes_read() > 0;  // not on macOS
  const auto before = bytes_read();
  {
    vc::ReadAhead ahead;
    ahead.start(parts);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (counted && bytes_read() - before < 3 * kSize && std::chrono::steady_clock::now() < end)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(!counted || bytes_read() - before >= 3 * kSize);

  // Two parts: 1 MB inside one file, and from byte 12,000,003 to the end of another.
  const auto between = bytes_read();
  {
    vc::ReadAhead ahead;
    ahead.start({{parts[1].file, 5'000'000, 6'000'000}, {parts[2].file, 12'000'003}});
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (counted && bytes_read() - between < 9'000'000 && std::chrono::steady_clock::now() < end)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(!counted || (bytes_read() - between >= 9'000'000 && bytes_read() - between < 10'000'000));

  const auto large = dir / "large.gguf";
  std::ofstream(large, std::ios::binary).put('x');
  std::error_code error;
  fs::resize_file(large, kLarge, error);
  if (!error) {
    const auto start = bytes_read();
    { vc::ReadAhead().start({{large}}); }
    CHECK(bytes_read() - start < kLarge / 2);
  }
  fs::remove_all(dir);
}

TEST_MAIN
