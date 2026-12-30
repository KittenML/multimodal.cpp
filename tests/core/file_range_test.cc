// vc::FileRange: any part of a file comes out byte for byte, and in few reads. Microsoft's std::ifstream makes thousands.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "mm_test.h"
#include "vc/file_range.h"
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {
// How many reads this process has asked the system for, or 0 where that is not known.
uint64_t reads() {
  uint64_t count = 0;
#ifdef _WIN32
  if (IO_COUNTERS io{}; GetProcessIoCounters(GetCurrentProcess(), &io)) count = io.ReadOperationCount;
#else
  std::ifstream io("/proc/self/io");
  for (std::string name; io >> name >> count;)
    if (name == "syscr:") return count;
  count = 0;
#endif
  return count;
}
}  // namespace

TEST(parts_of_a_file_come_out_whole_and_in_few_reads) {
  const auto dir = fs::temp_directory_path() / "mm_file_range_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto path = dir / fs::path(u8"gewichte-\u00e4\u0906.bin");
  std::string data(20'000'003, '\0');
  uint32_t random = 1;
  for (auto& byte : data) byte = static_cast<char>((random = random * 1664525u + 1013904223u) >> 24);
  std::ofstream(path, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));

  vc::FileRange file(path);
  CHECK(file);
  CHECK(file.size() == data.size());
  std::string part(9'000'000, '\0');
  for (const uint64_t offset : {uint64_t{11'000'003}, uint64_t{0}, uint64_t{4095}}) {
    CHECK(file.read(offset, part.data(), part.size()) == part.size());
    CHECK(data.compare(offset, part.size(), part) == 0);
  }
  CHECK(file.read(data.size() - 5, part.data(), 10) == 5);  // the end of the file
  CHECK(data.compare(data.size() - 5, 5, part, 0, 5) == 0);
  CHECK(file.read(data.size() + 100, part.data(), 10) == 0);
  CHECK(file.read(0, part.data(), 0) == 0);

  std::vector<uint8_t> whole;
  const auto before = reads();
  CHECK(file.read_all(whole));
  const auto after = reads();
  CHECK(std::string(whole.begin(), whole.end()) == data);
  CHECK(after - before < 10);

  std::printf("20 MB: %llu reads\n", static_cast<unsigned long long>(after - before));

  vc::FileRange moved(path);
  vc::FileRange other;
  CHECK(!other);
  other = std::move(moved);
  CHECK(other.read(0, part.data(), 3) == 3);

  const vc::FileRange missing(dir / "missing.bin");
  CHECK(!missing);
  CHECK(missing.read(0, part.data(), 1) == 0);
  CHECK(!missing.read_all(part));
  file = {};
  other = {};  // Windows does not delete an open file
  fs::remove_all(dir);
}

TEST_MAIN
