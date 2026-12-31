#pragma once

#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace mm {

// The folders where a Windows runner finds the DLLs of an archive that was only unpacked, in PATH order.
// install.ps1 puts those DLLs beside the runner instead.
inline std::vector<std::filesystem::path> bundled_dll_folders(const std::filesystem::path& runner) {
    const auto runtime = runner.parent_path() / "runtime";
    std::vector<std::filesystem::path> folders;
    bool uses_bin_dlls = false;
    std::ifstream shared(runner / "shared-dlls.txt");
    for (std::string entry; std::getline(shared, entry);) {
        if (entry.starts_with("bin/")) {
            constexpr std::string_view first = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
            constexpr std::string_view allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.+-";
            const auto name = std::string_view(entry).substr(4);
            if (name.size() > 4 && first.find(name.front()) != std::string_view::npos &&
                name.find_first_not_of(allowed) == std::string_view::npos) {
                const auto suffix = name.substr(name.size() - 4);
                if (suffix[0] == '.' && std::tolower(static_cast<unsigned char>(suffix[1])) == 'd' &&
                    std::tolower(static_cast<unsigned char>(suffix[2])) == 'l' &&
                    std::tolower(static_cast<unsigned char>(suffix[3])) == 'l') uses_bin_dlls = true;
            }
            continue;
        }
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
    if (uses_bin_dlls) folders.push_back(runner.parent_path().parent_path().parent_path() / "bin");
    return folders;
}

}  // namespace mm
