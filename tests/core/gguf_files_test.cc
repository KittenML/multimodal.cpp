// vc::extract_gguf_file: the files a GGUF carries come out byte for byte, and a damaged pack is refused.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "vc/gguf_files.h"
#include "mm_test.h"

namespace fs = std::filesystem;

namespace {
std::string number(uint64_t value, int width) {
  std::string out;
  for (int i = 0; i < width; ++i) out += static_cast<char>(value >> (8 * i));
  return out;
}
std::string text(const std::string& value) { return number(value.size(), 8) + value; }

std::string pack_bytes(const std::vector<std::pair<std::string, std::string>>& files) {
  std::string names, offsets = number(0, 8), data;
  for (const auto& [name, value] : files) {
    names += text(name);
    data += value;
    offsets += number(data.size(), 8);
  }
  const auto array = [](const std::string& key, uint32_t item, uint64_t count, const std::string& body) {
    return text(key) + number(9, 4) + number(item, 4) + number(count, 8) + body;
  };
  return "GGUF" + number(3, 4) + number(0, 8) + number(4, 8) +
         text("general.architecture") + number(8, 4) + text("files") +
         array("audiocpp.embedded_files.names", 8, files.size(), names) +
         array("audiocpp.embedded_files.offsets", 10, files.size() + 1, offsets) +
         array("audiocpp.embedded_files.data", 0, data.size(), data);
}

std::string slurp(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

bool refused(const fs::path& pack, const std::string& name, const fs::path& out) {
  try {
    vc::extract_gguf_file(pack, name, out);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}
}  // namespace

TEST(carried_files_come_out_and_damaged_packs_are_refused) {
  const auto dir = fs::temp_directory_path() / "mm_gguf_files_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::string binary("\0\x01GGUF\xff", 7), large(3u << 20, 'x');  // a zero byte; more than one copy block
  const auto bytes = pack_bytes({{"a/first.json", "{}"}, {"a/second.bin", binary}, {"empty", ""}, {"large", large}});
  std::ofstream(dir / "a.gguf", std::ios::binary) << bytes;

  for (const auto& [name, value] : {std::pair<std::string, std::string>{"a/first.json", "{}"},
                                    {"a/second.bin", binary}, {"empty", ""}, {"large", large}}) {
    vc::extract_gguf_file(dir / "a.gguf", name, dir / "out");
    CHECK(slurp(dir / "out") == value);
  }
  CHECK(refused(dir / "a.gguf", "a/third", dir / "out"));
  CHECK(refused(dir / "missing.gguf", "empty", dir / "out"));
  for (const size_t keep : {size_t{3}, size_t{20}, bytes.size() / 2, bytes.size() - 1}) {
    std::ofstream(dir / "short.gguf", std::ios::binary | std::ios::trunc) << bytes.substr(0, keep);
    CHECK(refused(dir / "short.gguf", "large", dir / "out"));
  }
  std::ofstream(dir / "plain.gguf", std::ios::binary) << "GGUF" + number(3, 4) + number(0, 8) + number(0, 8);
  CHECK(refused(dir / "plain.gguf", "empty", dir / "out"));
  fs::remove_all(dir);
}

TEST_MAIN
