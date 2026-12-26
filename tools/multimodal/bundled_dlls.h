#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace mm {

// The folders where a Windows runner finds the DLLs of an archive that was only unpacked, in PATH order.
// install.ps1 puts those DLLs beside the runner instead.
inline std::vector<std::filesystem::path> bundled_dll_folders(const std::filesystem::path& runner) {
    const auto runtime = runner.parent_path() / "runtime";
    std::vector<std::filesystem::path> folders;
    std::ifstream shared(runner / "shared-dlls.txt");
    for (std::string entry; std::getline(shared, entry);) {
        const auto slash = entry.find('/');
        if (slash == std::string::npos || slash == 0 || entry[0] == '0' ||
            entry.substr(0, slash).find_first_not_of("0123456789") != std::string::npos) continue;
        folders.push_back(runtime / "dlls" / entry.substr(0, slash));
    }
    for (const auto backend : {"cpu", "cuda"}) {
        const auto libraries = runtime / "ggml" / backend;
        std::ifstream readers(libraries / "runners.txt");
        for (std::string name; std::getline(readers, name);) {
            if (runner.filename() != name) continue;
            folders.push_back(libraries);
            break;
        }
    }
    // The CUDA libraries are in `runtime` itself, also for a runner that shares no DLL.
    std::error_code error;
    if (!folders.empty() || std::filesystem::is_regular_file(runtime / "cuda-runners.txt", error)) folders.push_back(runtime);
    return folders;
}

}  // namespace mm
