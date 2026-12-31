#include "serve.h"

#include "cli_options.h"
#include "runner.h"

#ifdef MM_TEST_QUEUE_LIMIT
#include "download.h"
#include <fstream>
#endif

#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#elif !defined(__ANDROID__)
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;
#endif

namespace mm {

bool desktop_session() {
  for (const auto* key : {"SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "CI", "MULTIMODAL_MCP_CALL"})
    if (std::getenv(key)) return false;
#ifdef MM_TEST_QUEUE_LIMIT
  if (std::getenv("MULTIMODAL_TEST_PLAYGROUND_PORT")) return true;  // The test records the URL instead of opening a tab.
#endif
#if defined(_WIN32)
  return GetShellWindow() != nullptr;
#elif defined(__APPLE__)
  struct stat console{};
  return stat("/dev/console", &console) == 0 && console.st_uid != 0 && console.st_uid == geteuid();
#elif defined(__linux__) && !defined(__ANDROID__)
  const auto* x = std::getenv("DISPLAY");
  const auto* wayland = std::getenv("WAYLAND_DISPLAY");
  return ((x && *x) || (wayland && *wayland)) && !in_a_container();
#else
  return false;
#endif
}

#if !defined(_WIN32) && !defined(__ANDROID__)
// Neither the helper nor the browser can keep a command's terminal or pipes open.
static bool launch(std::string program, std::string argument) {
  posix_spawn_file_actions_t files;
  if (posix_spawn_file_actions_init(&files)) return false;
  posix_spawnattr_t attributes;
  if (posix_spawnattr_init(&attributes)) {
    posix_spawn_file_actions_destroy(&files);
    return false;
  }
  char* argv[]{program.data(), argument.data(), nullptr};
  pid_t child;
#ifdef POSIX_SPAWN_SETSID
  short flags = POSIX_SPAWN_SETSID;
#else
  short flags = POSIX_SPAWN_SETPGROUP;
#endif
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
  flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
  const bool started =
      !posix_spawn_file_actions_addopen(&files, STDIN_FILENO, "/dev/null", O_RDWR, 0) &&
      !posix_spawn_file_actions_adddup2(&files, STDIN_FILENO, STDOUT_FILENO) &&
      !posix_spawn_file_actions_adddup2(&files, STDIN_FILENO, STDERR_FILENO) &&
      !posix_spawnattr_setflags(&attributes, flags) &&
#ifndef POSIX_SPAWN_SETSID
      !posix_spawnattr_setpgroup(&attributes, 0) &&
#endif
      !posix_spawnp(&child, program.c_str(), &files, &attributes, argv, environ);
  posix_spawnattr_destroy(&attributes);
  posix_spawn_file_actions_destroy(&files);
  if (started) std::thread([child] {
    while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
  }).detach();
  return started;
}
#endif

// Starting a page is best effort and can never change the inference result or exit status.
void start_playground() noexcept try {
#ifdef _WIN32
  const auto program = frontend_binary();
  wchar_t command[] = L"multimodal --run-playground";
  STARTUPINFOW start{};
  start.cb = sizeof(start);
  PROCESS_INFORMATION process{};
  // A console without a window: model runners share it. Without any console, each of them would open a window.
  if (CreateProcessW(program.c_str(), command, nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
                     nullptr, nullptr, &start, &process)) {
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
  }
#elif !defined(__ANDROID__)
  launch(frontend_binary().string(), "--run-playground");
#endif
} catch (...) {
}

bool open_playground(int port) noexcept try {
  if (!desktop_session()) return false;
  const std::string url = "http://127.0.0.1:" + std::to_string(port) + "/";
#ifdef MM_TEST_QUEUE_LIMIT
  if (std::getenv("MULTIMODAL_TEST_PLAYGROUND_PORT")) {
    std::ofstream log(multimodal_home() / "browser.log", std::ios::app);
    return bool(log << url << '\n');
  }
#endif
#ifdef _WIN32
  return reinterpret_cast<INT_PTR>(ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL)) > 32;
#elif defined(__APPLE__)
  return launch("/usr/bin/open", url);
#elif defined(__linux__) && !defined(__ANDROID__)
  return launch("xdg-open", url);
#else
  return false;
#endif
} catch (...) {
  return false;
}

}  // namespace mm
