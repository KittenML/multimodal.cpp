// The PATH folders of a runner in an unpacked Windows archive. The function reads only text files, so this runs everywhere.
#include "bundled_dlls.h"

#include <chrono>
#include <cstdlib>
#include <iostream>

int main() {
  namespace fs = std::filesystem;
  const auto stage = fs::temp_directory_path() / ("mm-bundled-dlls-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto root = stage / "libexec/multimodal";
  const auto runtime = root / "runtime";
  const auto write = [](const fs::path& file, const char* text) { fs::create_directories(file.parent_path()); std::ofstream(file) << text; };
  int failures = 0;
  const auto check = [&](const char* runner, const std::vector<fs::path>& expected, const char* what) {
    const bool ok = mm::bundled_dll_folders(root / runner) == expected;
    if (!ok) ++failures;
    std::cout << (ok ? "ok    " : "FAIL  ") << what << "\n";
  };
  fs::create_directories(root / "kitten-asr");
  check("kitten-asr", {}, "a CPU package whose runner shares nothing needs no folder");
  write(runtime / "ggml/cpu/runners.txt", "gguf-asr\nkitten2\n");
  check("kitten2", {runtime / "ggml/cpu", runtime}, "the ggml that several runners share");
  check("kitten-asr", {}, "and no other runner gets it");
  write(root / "video/shared-dlls.txt", "2/avcodec-63.dll\n1/z.dll\n0/a.dll\n../b.dll\nc.dll\n");
  check("video", {runtime / "dlls/2", runtime / "dlls/1", runtime}, "shared DLLs, without the entries that are not numbered");
  write(root / "video/shared-dlls.txt", "2/avcodec-63.dll\nbin/libmp3lame.DLL\nbin/other.dll\n");
  write(runtime / "ggml/cuda/runners.txt", "video\n");
  check("video", {runtime / "dlls/2", runtime / "ggml/cuda", runtime, stage / "bin"}, "bin DLLs follow the selected runtime paths");
  write(root / "video-cpu/shared-dlls.txt", "bin/avcodec-63.dll\n");
  check("video-cpu", {stage / "bin"}, "a video runner may need only bin");
  write(root / "unrelated/shared-dlls.txt", "bin/../bad.dll\nbin/dir\\bad.dll\nbin/.bad.dll\nbin/a.exe\n");
  check("unrelated", {}, "malformed bin entries do not add bin to PATH");
  write(runtime / "cuda-runners.txt", "kitten-asr\n");
  check("kitten-asr", {runtime}, "an NVIDIA package: the CUDA libraries, though the runner shares nothing");
  fs::remove_all(stage);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
