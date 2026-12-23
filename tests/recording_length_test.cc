// ffmpeg_decode() with a stand-in for ffmpeg that writes a recording of a given length, or up to -t as ffmpeg does.
#include "util.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) ++failures;
  std::cout << (ok ? "ok    " : "FAIL  ") << what << "\n";
}

}  // namespace

#if defined(_WIN32)
// The program is its own stand-in for ffmpeg: the first attempt fails, and the second leaves a file under TMP and one in
// its current folder, where FFmpeg builds put their cache, and then hangs until it is stopped.
int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  if (argc > 1) {
    for (int i = 1; i < argc; ++i) {
      if (std::string_view(argv[i]) != "cache:pipe:0") continue;
      std::ofstream(fs::path(_wgetenv(L"TMP")) / "cache-in-tmp") << "x";
      std::ofstream("cache-in-folder") << "x";
      Sleep(60000);
    }
    return 1;
  }
  const auto temp = fs::temp_directory_path() / ("mm-stand-in-" + std::to_string(GetCurrentProcessId()));
  fs::create_directories(temp);
  SetEnvironmentVariableW(L"TMP", temp.c_str());
  fs::current_path(temp);
  const auto self = vc::win::executable_path().u8string();
  std::vector<float> pcm;
  std::string error;
  const bool ok = vc::ffmpeg_decode(std::string(self.begin(), self.end()), "x", 1, &pcm, &error, 5000);
  check(!ok && error == "audio decoding timed out", "a stuck second attempt is stopped: " + error);
  check(fs::is_empty(temp), "and leaves no file behind");
  fs::current_path(temp.parent_path());
  fs::remove_all(temp);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
#else
int main() {
  const auto script = std::filesystem::temp_directory_path() / ("mm-stand-in-" + std::to_string(getpid()));
  // At one sample a second, an hour is 14,400 bytes. The input is the length in seconds, or "slow" or "stuck".
  std::ofstream(script) << R"(#!/bin/sh
read -r length
for argument; do [ "$last" = -t ] && [ "$length" -gt "$argument" ] && length=$argument; last=$argument; done
case $length in
  slow) for i in 1 2 3 4; do sleep .2; printf 1234; done; exit ;;
  stuck) exec sleep 20 ;;
  seek) case "$*" in *"-protocol_whitelist cache,pipe -read_ahead_limit -1 -i cache:pipe:0"*) printf 12345678 ;; esac; exit ;;  # as an MP4 with its index at the end
esac
head -c $((length * 4)) /dev/zero
)";
  std::filesystem::permissions(script, std::filesystem::perms::owner_all);
  const auto decode = [&](const std::string& input, size_t samples, const std::string& expected, int timeout_ms = 30000) {
    std::vector<float> pcm;
    std::string error;
    const bool ok = vc::ffmpeg_decode(script.string(), input + "\n", 1, &pcm, &error, timeout_ms);
    check(ok == expected.empty() && pcm.size() == samples && error.find(expected) != std::string::npos,
          input + ": " + std::to_string(pcm.size()) + " seconds " + error);
  };
  decode("90", 90, "");
  decode("4500", 4500, "");
  decode("14400", 14400, "");
  decode("14401", 0, "longer than 4 hours");
  decode("30000", 0, "longer than 4 hours");
  decode("0", 0, "could not be decoded");
  decode("seek", 2, "");
  decode("slow", 4, "", 500);  // 0.8 s in all, and never 0.5 s without a sample
  decode("stuck", 0, "timed out", 300);
  std::filesystem::remove(script);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
#endif
