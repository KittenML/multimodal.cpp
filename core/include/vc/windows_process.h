// Windows child process with overlapped parent pipes and an explicit inherited handle list.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vc::win {

inline std::filesystem::path executable_path() {
  std::wstring path(32768, L'\0');
  const DWORD size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  if (size == 0 || size >= path.size()) return {};
  path.resize(size);
  return path;
}

class Handle {
 public:
  explicit Handle(HANDLE value = nullptr) : value_(value == INVALID_HANDLE_VALUE ? nullptr : value) {}
  ~Handle() { reset(); }
  Handle(Handle&& other) noexcept : value_(other.release()) {}
  Handle& operator=(Handle&& other) noexcept {
    reset(other.release());
    return *this;
  }
  HANDLE get() const { return value_; }
  explicit operator bool() const { return value_ != nullptr; }
  HANDLE release() { return std::exchange(value_, nullptr); }
  void reset(HANDLE value = nullptr) {
    if (value_) CloseHandle(value_);
    value_ = value == INVALID_HANDLE_VALUE ? nullptr : value;
  }

 private:
  HANDLE value_;
};

struct Child {
  Handle process;
  Handle input;
  Handle output;
};

inline std::wstring quote_argument(const std::string& arg) {
  const auto wide = std::filesystem::u8path(arg).wstring();
  std::wstring escaped = L"\"";
  size_t backslashes = 0;
  for (wchar_t c : wide) {
    if (c == L'\\') {
      ++backslashes;
      continue;
    }
    escaped.append(backslashes * (c == L'"' ? 2 : 1) + (c == L'"'), L'\\');
    escaped.push_back(c);
    backslashes = 0;
  }
  escaped.append(backslashes * 2, L'\\');
  escaped.push_back(L'"');
  return escaped;
}

inline bool make_pipe(bool parent_writes, Handle* parent, Handle* child) {
  static std::atomic_uint64_t sequence{0};
  // The EXE and every DLL that includes this header have their own copy of `sequence`; its address keeps their names apart.
  const auto name = std::wstring(L"\\\\.\\pipe\\multimodal-cpp-") + std::to_wstring(GetCurrentProcessId()) + L"-" +
                    std::to_wstring(reinterpret_cast<std::uintptr_t>(&sequence)) + L"-" +
                    std::to_wstring(sequence.fetch_add(1, std::memory_order_relaxed));
  const DWORD access = parent_writes ? PIPE_ACCESS_OUTBOUND : PIPE_ACCESS_INBOUND;
  parent->reset(CreateNamedPipeW(name.c_str(), access | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_REJECT_REMOTE_CLIENTS,
                                1, 65536, 65536, 0, nullptr));
  if (!*parent) return false;
  SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
  child->reset(CreateFileW(name.c_str(), parent_writes ? GENERIC_READ : GENERIC_WRITE, 0, &inherit, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr));
  // The child end is connected by CreateFileW before I/O starts.
  return bool(*child);
}

inline std::wstring environment(const std::vector<std::string>& overrides) {
  if (overrides.empty()) return {};
  const auto less = [](const std::wstring& a, const std::wstring& b) { return _wcsicmp(a.c_str(), b.c_str()) < 0; };
  std::map<std::wstring, std::wstring, decltype(less)> values(less);
  auto add = [&](const std::wstring& line) {
    const size_t split = line.find(L'=', 1);  // preserve Windows' special "=C:" keys
    if (split != std::wstring::npos) values[line.substr(0, split)] = line;
  };
  if (wchar_t* inherited = GetEnvironmentStringsW()) {
    for (const wchar_t* item = inherited; *item; item += wcslen(item) + 1) add(item);
    FreeEnvironmentStringsW(inherited);
  }
  for (const auto& item : overrides) add(std::filesystem::u8path(item).wstring());
  std::wstring block;
  for (const auto& [key, value] : values) {
    block += value;
    block.push_back(L'\0');
  }
  block.push_back(L'\0');
  return block;
}

inline bool spawn(const std::vector<std::string>& args, Child* child, std::string* error,
                  const std::vector<std::string>& overrides = {}, const std::filesystem::path& directory = {},
                  HANDLE job = nullptr) {
  Handle child_in, child_out;
  if (!make_pipe(true, &child->input, &child_in) || !make_pipe(false, &child->output, &child_out)) {
    *error = "cannot create child pipes (" + std::to_string(GetLastError()) + ")";
    return false;
  }
  SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
  Handle sink(CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
  if (!sink) {
    *error = "cannot open NUL for child stderr (" + std::to_string(GetLastError()) + ")";
    return false;
  }
  std::wstring command;
  for (const auto& arg : args) {
    if (!command.empty()) command += L" ";
    command += quote_argument(arg);
  }
  SIZE_T size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
  std::vector<std::byte> buffer(size);
  auto* attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
  if (!InitializeProcThreadAttributeList(attributes, 1, 0, &size)) {
    *error = "cannot initialize child handles (" + std::to_string(GetLastError()) + ")";
    return false;
  }
  HANDLE inherited[] = {child_in.get(), child_out.get(), sink.get()};
  const BOOL listed = UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                                sizeof(inherited), nullptr, nullptr);
  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = child_in.get();
  startup.StartupInfo.hStdOutput = child_out.get();
  startup.StartupInfo.hStdError = sink.get();
  startup.lpAttributeList = attributes;
  PROCESS_INFORMATION process{};
  auto env = environment(overrides);
  const BOOL started = listed && CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                                 EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW |
                                                     CREATE_UNICODE_ENVIRONMENT | (job ? CREATE_SUSPENDED : 0),
                                                 env.empty() ? nullptr : env.data(),
                                                 directory.empty() ? nullptr : directory.c_str(),
                                                 &startup.StartupInfo, &process);
  const DWORD result = started ? ERROR_SUCCESS : GetLastError();
  DeleteProcThreadAttributeList(attributes);
  if (!started) {
    *error = "cannot start " + args.front() + " (" + std::to_string(result) + ")";
    return false;
  }
  if (job) {  // put in the job before it runs, so that what it starts is in it too
    AssignProcessToJobObject(job, process.hProcess);
    ResumeThread(process.hThread);
  }
  CloseHandle(process.hThread);
  child->process.reset(process.hProcess);
  return true;
}

inline DWORD transfer(HANDLE pipe, void* data, DWORD bytes, bool write, DWORD timeout, DWORD* count) {
  OVERLAPPED operation{};
  Handle event(CreateEventW(nullptr, TRUE, FALSE, nullptr));
  if (!event) return GetLastError();
  operation.hEvent = event.get();
  auto* buffer = static_cast<char*>(data);
  const BOOL complete = write ? WriteFile(pipe, buffer, bytes, count, &operation)
                              : ReadFile(pipe, buffer, bytes, count, &operation);
  if (complete) return ERROR_SUCCESS;
  const DWORD result = GetLastError();
  if (result != ERROR_IO_PENDING) return result;
  const DWORD ready = WaitForSingleObject(event.get(), timeout);
  if (ready != WAIT_OBJECT_0) {
    CancelIoEx(pipe, &operation);
    GetOverlappedResult(pipe, &operation, count, TRUE);
    return ready == WAIT_TIMEOUT ? ERROR_TIMEOUT : ERROR_GEN_FAILURE;
  }
  return GetOverlappedResult(pipe, &operation, count, FALSE) ? ERROR_SUCCESS : GetLastError();
}

}  // namespace vc::win
