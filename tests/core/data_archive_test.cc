#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#include "vc/data_archive.h"
#include "mm_test.h"

namespace fs = std::filesystem;

// CHECK_EQ prints with std::to_string, which has no string overload.
#define CHECK_STR(a, b) CHECK(std::string(a) == std::string(b))

namespace {
struct Entry {
  std::string name;  // may be split into prefix + name when longer than 100 bytes
  std::string data;
  char type;
  std::string link;
  Entry(std::string n, std::string d, char t = '0', std::string l = "")
      : name(std::move(n)), data(std::move(d)), type(t), link(std::move(l)) {}
};

void octal(char* field, size_t width, uint64_t value) {
  char text[32];
  std::snprintf(text, sizeof text, "%0*llo", static_cast<int>(width - 1), static_cast<unsigned long long>(value));
  std::memcpy(field, text, width - 1);
}

std::string tar_bytes(const std::vector<Entry>& entries, bool terminate = true) {
  std::string out;
  for (const auto& e : entries) {
    char h[512] = {};
    std::string name = e.name, prefix;
    if (name.size() > 100) {
      const size_t cut = name.rfind('/', 100 + 0);
      prefix = name.substr(0, cut);
      name = name.substr(cut + 1);
    }
    std::memcpy(h, name.data(), name.size());
    octal(h + 100, 8, 0644);
    octal(h + 108, 8, 0);
    octal(h + 116, 8, 0);
    octal(h + 124, 12, e.type == '0' ? e.data.size() : 0);
    octal(h + 136, 12, 0);
    std::memset(h + 148, ' ', 8);
    h[156] = e.type;
    std::memcpy(h + 157, e.link.data(), e.link.size());
    std::memcpy(h + 257, "ustar\0" "00", 8);
    std::memcpy(h + 345, prefix.data(), prefix.size());
    unsigned sum = 0;
    for (char c : h) sum += static_cast<unsigned char>(c);
    std::snprintf(h + 148, 7, "%06o", sum);
    h[154] = '\0';
    h[155] = ' ';
    out.append(h, 512);
    if (e.type == '0') {
      out += e.data;
      out.append((512 - e.data.size() % 512) % 512, '\0');
    }
  }
  if (terminate) out.append(1024, '\0');
  return out;
}

void write(const fs::path& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string slurp(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

fs::path scratch(const char* name) {
  const auto dir = fs::temp_directory_path() / (std::string("vc-data-archive-test-") + name);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

bool rejects(const fs::path& archive, const std::vector<Entry>& entries, const char* needle) {
  write(archive, tar_bytes(entries));
  try {
    vc::resolve_data_dir(archive.string());
  } catch (const std::runtime_error& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}
}  // namespace

TEST(espeak_tar_under_a_long_model_cache_path) {
  const auto dir = scratch("espeak") / std::string(170, 'x');
  fs::create_directories(dir);
  const auto archive = dir / "espeak-ng-data.tar";
  write(archive, tar_bytes({{"espeak-ng-data/phontab", "phones"}}));
  const fs::path data = vc::resolve_espeak_data(archive.string());
  CHECK_STR(slurp(data / "phontab"), "phones");
  CHECK(data.string().size() < 160);
  CHECK_STR(vc::resolve_espeak_data(archive.string()), data.string());
  fs::remove_all(data.parent_path());
  fs::remove(data.parent_path().string() + ".lock");
  fs::remove_all(dir.parent_path());
}

TEST(extracts_nested_files) {
  const auto dir = scratch("nested");
  const std::string big(5000, 'x');
  write(dir / "a.tar", tar_bytes({{"espeak-ng-data/", "", '5'},
                                  {"espeak-ng-data/voices/!v/en", "hello", '0'},
                                  {"top.json", "{}", '0'},
                                  {"empty", "", '0'},
                                  {"big.bin", big, '0'},
                                  {"./dot/file", "d", '0'}}));
  const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
  CHECK_STR(out.string(), (dir / "a.tar.d").string());
  CHECK_STR(slurp(out / "espeak-ng-data/voices/!v/en"), std::string("hello"));
  CHECK_STR(slurp(out / "top.json"), std::string("{}"));
  CHECK(fs::exists(out / "empty") && fs::file_size(out / "empty") == 0);
  CHECK_STR(slurp(out / "big.bin"), big);
  CHECK_STR(slurp(out / "dot/file"), std::string("d"));
  CHECK(fs::exists(out / ".vc-archive"));
  CHECK_STR(vc::resolve_espeak_data((dir / "a.tar").string()), (dir / "a.tar.d").string() + "/espeak-ng-data");
  CHECK_STR(vc::resolve_espeak_data("/some/espeak-ng-data"), std::string("/some/espeak-ng-data"));
  for (const auto& item : fs::directory_iterator(dir)) CHECK(item.path().filename().string().find(".tmp-") == std::string::npos);
  fs::remove_all(dir);
}

TEST(long_names_use_prefix) {
  const auto dir = scratch("prefix");
  const std::string name = std::string(60, 'a') + "/" + std::string(60, 'b') + "/file.txt";
  write(dir / "a.tar", tar_bytes({{name, "p", '0'}}));
  CHECK_STR(slurp(fs::path(vc::resolve_data_dir((dir / "a.tar").string())) / name), std::string("p"));
  fs::remove_all(dir);
}

TEST(second_call_does_not_reextract) {
  const auto dir = scratch("marker");
  write(dir / "a.tar", tar_bytes({{"f", "one", '0'}}));
  const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
  write(out / "f", "edited");  // a re-extraction would restore "one"
  CHECK_STR(vc::resolve_data_dir((dir / "a.tar").string()), out.string());
  CHECK_STR(slurp(out / "f"), std::string("edited"));
  fs::remove_all(dir);
}

TEST(reextracts_after_archive_changes) {
  const auto dir = scratch("change");
  write(dir / "a.tar", tar_bytes({{"f", "one", '0'}, {"old", "o", '0'}}));
  const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
  CHECK(fs::exists(out / "old"));
  write(dir / "a.tar", tar_bytes({{"f", "second version", '0'}}));
  CHECK_STR(vc::resolve_data_dir((dir / "a.tar").string()), out.string());
  CHECK_STR(slurp(out / "f"), std::string("second version"));
  CHECK(!fs::exists(out / "old"));
  fs::remove_all(dir);
}

TEST(directories_and_other_names_pass_through) {
  const auto dir = scratch("pass");
  CHECK_STR(vc::resolve_data_dir(dir.string()), dir.string());
  fs::create_directories(dir / "weird.tar");  // a directory named *.tar is still a directory
  CHECK_STR(vc::resolve_data_dir((dir / "weird.tar").string()), (dir / "weird.tar").string());
  CHECK_STR(vc::resolve_data_dir((dir / "model.onnx").string()), (dir / "model.onnx").string());
  CHECK_STR(vc::resolve_data_dir(""), std::string());
  bool threw = false;
  try { vc::resolve_data_dir((dir / "missing.tar").string()); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw);
  fs::remove_all(dir);
}

TEST(rejects_unsafe_and_broken_archives) {
  const auto dir = scratch("reject");
  const auto a = dir / "a.tar";
  CHECK(rejects(a, {{"../x", "bad", '0'}}, "'..'"));
  CHECK(rejects(a, {{"ok/../../x", "bad", '0'}}, "'..'"));
  CHECK(rejects(a, {{"/abs", "bad", '0'}}, "absolute"));
  CHECK(rejects(a, {{"a\\b", "bad", '0'}}, "backslash"));
  CHECK(rejects(a, {{"C:evil", "bad", '0'}}, "':'"));
  CHECK(rejects(a, {{"link", "", '2', "/etc/passwd"}}, "unsupported entry type"));
  CHECK(rejects(a, {{"hard", "", '1', "f"}}, "unsupported entry type"));
  CHECK(rejects(a, {{"dev", "", '3'}}, "unsupported entry type"));
  CHECK(rejects(a, {{"pax", "", 'x'}}, "unsupported entry type"));
  CHECK(!fs::exists(dir / "x") && !fs::exists(fs::path("/abs")));
  CHECK(!fs::exists(dir / "a.tar.d"));
  for (const auto& item : fs::directory_iterator(dir)) CHECK(item.path().filename().string().find(".tmp-") == std::string::npos);
  // truncated: cut inside file data, and a missing end-of-archive marker
  std::string full = tar_bytes({{"f", std::string(2000, 'z'), '0'}});
  write(a, full.substr(0, 700));
  bool threw = false;
  try { vc::resolve_data_dir(a.string()); } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("truncated") != std::string::npos; }
  CHECK(threw);
  write(a, tar_bytes({{"f", "x", '0'}}, false));
  threw = false;
  try { vc::resolve_data_dir(a.string()); } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("truncated") != std::string::npos; }
  CHECK(threw);
  // corrupt header checksum
  std::string bad = tar_bytes({{"f", "x", '0'}});
  bad[0] = 'g';
  write(a, bad);
  threw = false;
  try { vc::resolve_data_dir(a.string()); } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("checksum") != std::string::npos; }
  CHECK(threw);
  fs::remove_all(dir);
}

#if !defined(_WIN32)
TEST(unwritable_directory_falls_back_to_temp) {
  const auto dir = scratch("readonly");
  write(dir / "a.tar", tar_bytes({{"f", "ro", '0'}}));
  fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec);
  std::error_code ec;
  const bool writable = std::ofstream(dir / "probe").good();  // true when running as root
  if (writable) {
    std::printf("  (directory is writable here, e.g. root: fallback not exercised)\n");
  } else {
    const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
    CHECK(fs::equivalent(out.parent_path(), fs::temp_directory_path()));  // macOS ends TMPDIR with a slash
    CHECK(out.filename().string().rfind("vc-archive-", 0) == 0);
    CHECK_STR(slurp(out / "f"), std::string("ro"));
    CHECK_STR(vc::resolve_data_dir((dir / "a.tar").string()), out.string());
    fs::remove_all(out, ec);
  }
  fs::permissions(dir, fs::perms::owner_all);
  fs::remove_all(dir);
}
#endif

TEST(concurrent_loaders_never_lose_a_published_extraction) {
  const auto dir = scratch("concurrent");
  const std::string body(200000, 'k');
  write(dir / "a.tar", tar_bytes({{"g2p/data.bin", body, '0'}, {"g2p/small", "s", '0'}}));
  std::vector<std::thread> loaders;
  std::vector<int> bad(8, 0);
  for (int t = 0; t < 8; ++t) {
    loaders.emplace_back([&, t] {
      for (int round = 0; round < 20; ++round) {
        try {
          const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
          if (slurp(out / "g2p/data.bin") != body || slurp(out / "g2p/small") != "s") ++bad[t];
        } catch (const std::exception&) {
          ++bad[t];
        }
      }
    });
  }
  for (auto& loader : loaders) loader.join();
  for (int count : bad) CHECK_EQ(count, 0);
  for (const auto& item : fs::directory_iterator(dir)) CHECK(item.path().filename().string().find(".tmp-") == std::string::npos);
  fs::remove_all(dir);
}

TEST(subsecond_rewrite_with_same_size_reextracts) {
  const auto dir = scratch("subsecond");
  write(dir / "a.tar", tar_bytes({{"f", "aaaa", '0'}}));
  // Two stamps 1 ms apart just below a whole second: the same second whether the filesystem clock is negative
  // (libstdc++ epoch is in 2174) or positive, and whether seconds are truncated or floored.
  const auto now = fs::last_write_time(dir / "a.tar").time_since_epoch();
  const fs::file_time_type base(std::chrono::duration_cast<fs::file_time_type::duration>(
      std::chrono::duration_cast<std::chrono::seconds>(now)));
  fs::last_write_time(dir / "a.tar", base - std::chrono::milliseconds(2));
  const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
  CHECK_STR(slurp(out / "f"), std::string("aaaa"));
  write(dir / "a.tar", tar_bytes({{"f", "bbbb", '0'}}));  // same size
  fs::last_write_time(dir / "a.tar", base - std::chrono::milliseconds(1));
  CHECK_STR(vc::resolve_data_dir((dir / "a.tar").string()), out.string());
  CHECK_STR(slurp(out / "f"), std::string("bbbb"));
  fs::remove_all(dir);
}

#if !defined(_WIN32)
TEST(extraction_is_private_and_links_are_not_trusted) {
  const auto dir = scratch("private");
  write(dir / "a.tar", tar_bytes({{"f", "real", '0'}}));
  // A planted link at the extraction path, pointing at a forged extraction with a matching marker, is replaced.
  const auto forged = dir / "forged";
  fs::create_directories(forged);
  write(forged / "f", "forged");
  const auto size = fs::file_size(dir / "a.tar");
  const auto mtime = vc::data_archive_detail::mtime_ticks(dir / "a.tar");
  write(forged / ".vc-archive", vc::data_archive_detail::marker_text(size, mtime) + "\n");
  fs::create_directory_symlink(forged, dir / "a.tar.d");
  const auto out = fs::path(vc::resolve_data_dir((dir / "a.tar").string()));
  CHECK_STR(out.string(), (dir / "a.tar.d").string());
  CHECK(!fs::is_symlink(fs::symlink_status(out)));
  CHECK_STR(slurp(out / "f"), std::string("real"));
  CHECK_STR(slurp(forged / "f"), std::string("forged"));
  // Staging is created exclusively with mode 0700, so the published directory is private to the user.
  const auto perms = fs::status(out).permissions();
  CHECK((perms & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
  fs::remove_all(dir);
}
#endif

TEST_MAIN

TEST(espeak_without_an_option_is_the_packs_then_the_packages_then_the_systems) {
#ifdef _WIN32
  auto env = [](const char* k, const char* v) { _putenv_s(k, v); };
#else
  auto env = [](const char* k, const char* v) { setenv(k, v, 1); };
#endif
  const auto dir = scratch("espeak");
  const std::string pack = (dir / "libespeak-ng.so").string();
  env("AUDIOCPP_ESPEAK_LIBRARY", "");
  env("AUDIOCPP_ESPEAK_DATA", "");
  std::string data = "pack-data";
  CHECK_STR(vc::default_espeak_library(pack, data), std::string());
  env("AUDIOCPP_ESPEAK_LIBRARY", "package-library");
  env("AUDIOCPP_ESPEAK_DATA", "package-data");
  write(pack, "x");
  CHECK_STR(vc::default_espeak_library(pack, data), pack);
  CHECK_STR(data, std::string("pack-data"));
  fs::remove(pack);
  CHECK_STR(vc::default_espeak_library(pack, data), std::string("package-library"));
  CHECK_STR(data, std::string("package-data"));
  fs::remove_all(dir);
}
