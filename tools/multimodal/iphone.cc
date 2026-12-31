// --device iphone: run a model on a USB-connected iPhone from the desktop CLI.
//
// The phone runs one app, the Multimodal runner (packaging/ios/runner), that embeds every iPhone runner as a framework.
// This file installs and signs that app with the user's Apple ID (plumesign), copies weights into its Documents folder,
// writes a job, launches the app and forwards a loopback port to the runner server inside it over usbmuxd. The HTTP
// client and serve router then use that port exactly as they use a desktop runner.
//
// Helpers (shipped beside the CLI in libexec/multimodal/tools, or named by MULTIMODAL_GO_IOS / MULTIMODAL_PLUMESIGN):
//   go-ios (`ios`, MIT)          device list, installed apps, files (AFC), Developer Mode, developer disk image, launch
//   plumesign (Impactor, MIT)    Apple ID sign-in, signing and installation with a free or paid Apple ID
// On macOS with Xcode, `xcrun devicectl` launches the app and copies files instead (MULTIMODAL_IPHONE_TOOLS=go-ios
// keeps go-ios).
#include "iphone.h"

#include "download.h"
#include "httplib.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#include <conio.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <termios.h>
#include <unistd.h>
#endif

#ifndef MM_INSTALL_LIBEXEC_DIR
#define MM_INSTALL_LIBEXEC_DIR "libexec"
#endif

namespace mm::iphone {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr std::string_view app_executable = "MultimodalRunner";
constexpr std::string_view app_bundle_prefix = "ai.kittenml.multimodal.runner";
// Each launch uses its own port on the phone, so a handle to a replaced runner sees a closed port instead of
// reaching the next model's server.
int next_device_port() {
  static std::atomic<int> sequence{static_cast<int>(
      std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count() % 500)};
  return 18200 + sequence.fetch_add(1) % 500;
}
constexpr std::string_view docs_token = "@MM_DOCS@";

std::string env(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

std::string path_text(const fs::path& path) {
  const auto bytes = path.u8string();
  return {bytes.begin(), bytes.end()};
}

fs::path text_path(const std::string& value) { return fs::path(std::u8string(value.begin(), value.end())); }

std::string trim(std::string value) {
  while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.pop_back();
  std::size_t start = 0;
  while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start]))) ++start;
  return value.substr(start);
}

std::string last_lines(const std::string& text, std::size_t count = 6) {
  std::vector<std::string> lines;
  std::istringstream input(text);
  for (std::string line; std::getline(input, line);)
    if (!trim(line).empty()) lines.push_back(trim(line));
  std::string result;
  for (std::size_t i = lines.size() > count ? lines.size() - count : 0; i < lines.size(); ++i)
    result += (result.empty() ? "" : " | ") + lines[i];
  return result;
}

void say(const std::string& line) { std::cerr << "iphone   " << line << '\n'; }

// ---------------------------------------------------------------------------------------------------------------
// A minimal XML property list reader, enough for usbmuxd replies.
struct PlistReader {
  std::string_view text;
  std::size_t at = 0;

  std::string tag() {
    const auto open = text.find('<', at);
    if (open == std::string_view::npos) throw std::runtime_error("truncated property list");
    const auto close = text.find('>', open);
    if (close == std::string_view::npos) throw std::runtime_error("truncated property list");
    at = close + 1;
    return std::string(text.substr(open + 1, close - open - 1));
  }

  std::string body(const std::string& name) {
    const auto end = text.find("</" + name + ">", at);
    if (end == std::string_view::npos) throw std::runtime_error("unterminated <" + name + ">");
    std::string value(text.substr(at, end - at));
    at = end + name.size() + 3;
    for (const auto& [entity, plain] : {std::pair<std::string, std::string>{"&lt;", "<"}, {"&gt;", ">"},
                                        {"&quot;", "\""}, {"&apos;", "'"}, {"&amp;", "&"}}) {
      for (auto pos = value.find(entity); pos != std::string::npos; pos = value.find(entity, pos + plain.size()))
        value.replace(pos, entity.size(), plain);
    }
    return value;
  }

  json value() {
    for (;;) {
      auto name = tag();
      if (name.starts_with('?') || name.starts_with('!') || name.starts_with("plist")) continue;
      if (name == "dict") {
        json result = json::object();
        for (;;) {
          auto next = tag();
          if (next == "/dict") return result;
          if (next != "key") throw std::runtime_error("property list dict without key");
          auto key = body("key");
          result[key] = value();
        }
      }
      if (name == "dict/") return json::object();
      if (name == "array") {
        json result = json::array();
        for (;;) {
          const auto mark = at;
          if (tag() == "/array") return result;
          at = mark;
          result.push_back(value());
        }
      }
      if (name == "array/") return json::array();
      if (name == "true/") return true;
      if (name == "false/") return false;
      if (name == "integer") return std::stoll(body("integer"));
      if (name == "real") return std::stod(body("real"));
      if (name == "string" || name == "data" || name == "date") return body(name);
      if (name == "string/") return "";
      throw std::runtime_error("unsupported property list element <" + name + ">");
    }
  }
};

// ---------------------------------------------------------------------------------------------------------------
// usbmuxd: the Apple Mobile Device service (macOS, Windows with Apple Devices or iTunes) or the usbmuxd daemon (Linux).
#if defined(_WIN32)
using sock_t = SOCKET;
constexpr sock_t bad_socket = INVALID_SOCKET;
void close_socket(sock_t s) { closesocket(s); }
#else
using sock_t = int;
constexpr sock_t bad_socket = -1;
void close_socket(sock_t s) { ::close(s); }
#endif

bool send_all(sock_t s, const char* data, std::size_t size) {
  while (size > 0) {
    const auto sent = ::send(s, data, static_cast<int>(std::min<std::size_t>(size, 1 << 20)), 0);
    if (sent <= 0) return false;
    data += sent;
    size -= static_cast<std::size_t>(sent);
  }
  return true;
}

bool recv_all(sock_t s, char* data, std::size_t size) {
  while (size > 0) {
    const auto got = ::recv(s, data, static_cast<int>(size), 0);
    if (got <= 0) return false;
    data += got;
    size -= static_cast<std::size_t>(got);
  }
  return true;
}

sock_t usbmuxd_connect() {
  auto address = env("USBMUXD_SOCKET_ADDRESS");
#if defined(_WIN32)
  if (address.empty()) address = "tcp:127.0.0.1:27015";
#else
  if (address.empty()) address = "unix:/var/run/usbmuxd";
#endif
  for (const auto* scheme : {"unix://", "tcp://"})
    if (address.starts_with(scheme)) address = std::string(scheme, std::strlen(scheme) - 2) + address.substr(std::strlen(scheme));
  if (address.starts_with("tcp:")) {
    const auto rest = address.substr(4);
    const auto colon = rest.rfind(':');
    sockaddr_in target{};
    target.sin_family = AF_INET;
    target.sin_port = htons(static_cast<unsigned short>(std::stoi(rest.substr(colon + 1))));
    inet_pton(AF_INET, rest.substr(0, colon).c_str(), &target.sin_addr);
    const sock_t s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == bad_socket) return bad_socket;
    if (::connect(s, reinterpret_cast<sockaddr*>(&target), sizeof(target)) != 0) {
      close_socket(s);
      return bad_socket;
    }
    return s;
  }
#if defined(_WIN32)
  return bad_socket;
#else
  const auto path = address.starts_with("unix:") ? address.substr(5) : address;
  sockaddr_un target{};
  target.sun_family = AF_UNIX;
  std::snprintf(target.sun_path, sizeof(target.sun_path), "%s", path.c_str());
  const sock_t s = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (s == bad_socket) return bad_socket;
  if (::connect(s, reinterpret_cast<sockaddr*>(&target), sizeof(target)) != 0) {
    close_socket(s);
    return bad_socket;
  }
  return s;
#endif
}

std::string usbmuxd_hint() {
#if defined(_WIN32)
  return "install Apple Devices from the Microsoft Store (or iTunes), connect the iPhone with a cable and tap Trust";
#elif defined(__APPLE__)
  return "connect the iPhone with a cable, unlock it and tap Trust";
#else
  return "install and start usbmuxd (sudo apt install usbmuxd), connect the iPhone with a cable, unlock it and tap Trust";
#endif
}

json usbmuxd_request(sock_t s, const std::string& type, const std::string& extra = {}) {
  const std::string payload =
      "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
      "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict>"
      "<key>MessageType</key><string>" + type + "</string>"
      "<key>ClientVersionString</key><string>multimodal</string><key>ProgName</key><string>multimodal</string>" +
      extra + "</dict></plist>\n";
  const auto put = [](std::uint32_t value, char* out) {
    for (int i = 0; i < 4; ++i) out[i] = static_cast<char>((value >> (8 * i)) & 0xff);
  };
  char header[16];
  put(static_cast<std::uint32_t>(payload.size() + 16), header);
  put(1, header + 4);   // version 1: property lists
  put(8, header + 8);   // plist message
  put(1, header + 12);  // tag
  if (!send_all(s, header, 16) || !send_all(s, payload.data(), payload.size()))
    throw RunnerError("usbmuxd closed the connection", {}, usbmuxd_hint());
  if (!recv_all(s, header, 16)) throw RunnerError("usbmuxd closed the connection", {}, usbmuxd_hint());
  std::uint32_t length = 0;
  for (int i = 0; i < 4; ++i) length |= static_cast<std::uint32_t>(static_cast<unsigned char>(header[i])) << (8 * i);
  if (length < 16 || length > (64u << 20)) throw RunnerError("usbmuxd sent an invalid reply");
  std::string reply(length - 16, '\0');
  if (!recv_all(s, reply.data(), reply.size())) throw RunnerError("usbmuxd closed the connection");
  return PlistReader{reply}.value();
}

struct MuxDevice {
  long long id = 0;
  std::string udid, connection;
};

std::vector<MuxDevice> usbmuxd_devices() {
  const sock_t s = usbmuxd_connect();
  if (s == bad_socket) throw RunnerError("cannot reach the Apple device service (usbmuxd)", {}, usbmuxd_hint());
  json reply;
  try {
    reply = usbmuxd_request(s, "ListDevices");
  } catch (...) {
    close_socket(s);
    throw;
  }
  close_socket(s);
  std::vector<MuxDevice> devices;
  for (const auto& item : reply.value("DeviceList", json::array())) {
    const auto properties = item.value("Properties", json::object());
    devices.push_back({item.value("DeviceID", 0LL), properties.value("SerialNumber", ""),
                       properties.value("ConnectionType", "")});
  }
  return devices;
}

// A raw byte stream to `port` on the device.
sock_t usbmuxd_tunnel(long long device, int port) {
  const sock_t s = usbmuxd_connect();
  if (s == bad_socket) return bad_socket;
  const int swapped = ((port & 0xff) << 8) | ((port >> 8) & 0xff);
  try {
    const auto reply = usbmuxd_request(s, "Connect", "<key>DeviceID</key><integer>" + std::to_string(device) +
                                                         "</integer><key>PortNumber</key><integer>" +
                                                         std::to_string(swapped) + "</integer>");
    if (reply.value("Number", -1) == 0) return s;
  } catch (...) {
  }
  close_socket(s);
  return bad_socket;
}

// Loopback listener whose connections are bridged to the runner port on the phone. Only this machine can connect.
class Forwarder {
 public:
  Forwarder(long long device, int remote) : device_(device), remote_(remote) {
    listener_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(address);
    if (listener_ == bad_socket || ::bind(listener_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(listener_, 64) != 0 || ::getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
      throw RunnerError("cannot open a local port for the iPhone runner");
    }
    port_ = ntohs(address.sin_port);
    acceptor_ = std::thread([this] { accept_loop(); });
  }

  ~Forwarder() {
    // The acceptor waits in select() with a timeout, so it sees stopping_ on every platform; closing a socket that
    // another thread is blocked in accept() on does not wake that thread on Linux.
    stopping_ = true;
    if (acceptor_.joinable()) acceptor_.join();
    close_socket(listener_);
    std::unique_lock lock(mutex_);
    for (auto s : open_) {
#if defined(_WIN32)
      shutdown(s, SD_BOTH);
#else
      shutdown(s, SHUT_RDWR);
#endif
    }
    done_.wait_for(lock, 3s, [this] { return active_ == 0; });
  }

  int port() const { return port_; }

 private:
  void accept_loop() {
    while (!stopping_) {
      fd_set pending;
      FD_ZERO(&pending);
      FD_SET(listener_, &pending);
      timeval wait{0, 200000};
      if (::select(static_cast<int>(listener_) + 1, &pending, nullptr, nullptr, &wait) <= 0) continue;
      const sock_t client = ::accept(listener_, nullptr, nullptr);
      if (client == bad_socket) {
        if (stopping_) return;
        std::this_thread::sleep_for(10ms);
        continue;
      }
      const sock_t phone = usbmuxd_tunnel(device_, remote_);
      if (phone == bad_socket) {
        close_socket(client);
        continue;
      }
      {
        std::lock_guard lock(mutex_);
        ++active_;
        open_.push_back(client);
        open_.push_back(phone);
      }
      std::thread([this, client, phone] {
        pump(client, phone);
        std::lock_guard lock(mutex_);
        std::erase(open_, client);
        std::erase(open_, phone);
        close_socket(client);
        close_socket(phone);
        --active_;
        done_.notify_all();
      }).detach();
    }
  }

  static void pump(sock_t a, sock_t b) {
    std::vector<char> buffer(1 << 16);
    for (;;) {
      fd_set read;
      FD_ZERO(&read);
      FD_SET(a, &read);
      FD_SET(b, &read);
      const int ready = ::select(static_cast<int>(std::max(a, b)) + 1, &read, nullptr, nullptr, nullptr);
      if (ready <= 0) return;
      for (auto [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
        if (!FD_ISSET(from, &read)) continue;
        const auto got = ::recv(from, buffer.data(), static_cast<int>(buffer.size()), 0);
        if (got <= 0 || !send_all(to, buffer.data(), static_cast<std::size_t>(got))) return;
      }
    }
  }

  long long device_;
  int remote_;
  sock_t listener_ = bad_socket;
  int port_ = 0;
  std::atomic<bool> stopping_{false};
  std::thread acceptor_;
  std::mutex mutex_;
  std::condition_variable done_;
  std::vector<sock_t> open_;
  int active_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
fs::path tool_path(const char* variable, const std::string& name) {
  if (const auto value = env(variable); !value.empty()) return text_path(value);
#if defined(_WIN32)
  const std::string binary = name + ".exe";
#else
  const std::string& binary = name;
#endif
  return frontend_prefix() / MM_INSTALL_LIBEXEC_DIR / "multimodal" / "tools" / binary;
}

struct Tools {
  fs::path go_ios, plumesign;
  bool devicectl = false;
};

// plumesign (Impactor) is fetched from its upstream release on first use rather than shipped: one of its dependencies
// carries no licence, so it cannot be redistributed. The download is pinned by SHA-256.
struct Pinned {
  const char* url;
  const char* sha256;
};
constexpr std::string_view plumesign_version = "2.7.3";
std::optional<Pinned> plumesign_release() {
#define MM_PLUMESIGN "https://github.com/claration/impactor/releases/download/v2.7.3/plumesign-"
#if defined(_WIN32) && defined(_M_ARM64)
  return Pinned{MM_PLUMESIGN "windows-arm64.exe", "cb137127c3c4f1f5b43340bdf3976b5f5d581017152d7c218953e0575f2ec0c0"};
#elif defined(_WIN32)
  return Pinned{MM_PLUMESIGN "windows-x86_64.exe", "94664749fbbceb9a16bf89583f473dafb9b35c8d058a9d8665dc963b3453c6fc"};
#elif defined(__APPLE__)
  return Pinned{MM_PLUMESIGN "macos-universal", "24bdc78f334f7db324d0d3ae35b1fc67d69f3f8f4a354d10b9967bc3fc261a08"};
#elif defined(__linux__) && defined(__x86_64__)
  return Pinned{MM_PLUMESIGN "linux-x86_64", "d7d631d04fd80bf134fef9a7c71f704e9ae92f3d8f7e4895f10de4236acdc177"};
#elif defined(__linux__) && defined(__aarch64__)
  return Pinned{MM_PLUMESIGN "linux-aarch64", "62e62ea95f336d145a960a6616256cf34c7e80f8fcb91751a05dff53e2485d88"};
#else
  return std::nullopt;
#endif
#undef MM_PLUMESIGN
}

fs::path ensure_plumesign(const fs::path& configured, const fs::path& home) {
  if (fs::is_regular_file(configured)) return configured;
  if (!env("MULTIMODAL_PLUMESIGN").empty()) {
    throw RunnerError("MULTIMODAL_PLUMESIGN points to a missing file: " + path_text(configured));
  }
  const auto release = plumesign_release();
  if (!release) throw RunnerError("no plumesign build exists for this computer", {}, "set MULTIMODAL_PLUMESIGN");
#if defined(_WIN32)
  const auto target = home / "tools" / ("plumesign-" + std::string(plumesign_version) + ".exe");
#else
  const auto target = home / "tools" / ("plumesign-" + std::string(plumesign_version));
#endif
  if (fs::is_regular_file(target)) return target;
  say("downloading plumesign " + std::string(plumesign_version) + " (MIT, github.com/claration/impactor) to sign the app");
  DownloadOptions options;
  options.progress = true;
  try {
    download_url(release->url, target, release->sha256, options);
  } catch (const DownloadError& error) {
    throw RunnerError(error.what(), {}, error.hint);
  }
#if !defined(_WIN32)
  fs::permissions(target, fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec, fs::perm_options::add);
#endif
  return target;
}

Tools tools() {
  Tools result{tool_path("MULTIMODAL_GO_IOS", "ios"), tool_path("MULTIMODAL_PLUMESIGN", "plumesign")};
  if (!fs::is_regular_file(result.go_ios)) {
    throw RunnerError("go-ios was not found at " + path_text(result.go_ios), {},
                      "install the full multimodal package (the Kitten one has no iPhone tool) or set "
                      "MULTIMODAL_GO_IOS to the go-ios `ios` executable");
  }
#if defined(__APPLE__)
  if (env("MULTIMODAL_IPHONE_TOOLS") != "go-ios")
    result.devicectl = run_tool({"/usr/bin/xcrun", "--find", "devicectl"}, 20s).code == 0;
#endif
  return result;
}

struct Phone {
  std::string udid, name, version, product;
  long long mux_id = 0;
  std::string bundle_id, app_version;
  fs::path state_path;
};

int ios_major(const std::string& version) {
  try {
    return std::stoi(version);
  } catch (...) {
    return 0;
  }
}

struct Session {
  Tools tools;
  Phone phone;
  fs::path home;

  std::map<std::string, std::string> go_ios_environment() const {
    // iOS 17+ launches apps through a userspace tunnel agent that go-ios starts on demand (no administrator rights).
    std::map<std::string, std::string> result{{"GO_IOS_UDID", phone.udid}};
    if (ios_major(phone.version) >= 17) result["ENABLE_GO_IOS_AGENT"] = "user";
    return result;
  }

  ToolResult go_ios(std::vector<std::string> args, std::chrono::seconds timeout = 120s) const {
    args.insert(args.begin(), path_text(tools.go_ios));
    args.push_back("--udid=" + phone.udid);
    return run_tool(args, timeout, go_ios_environment());
  }

  ToolResult devicectl(std::vector<std::string> args, std::chrono::seconds timeout = 120s) const {
    std::vector<std::string> command{"/usr/bin/xcrun", "devicectl", "device"};
    command.insert(command.end(), args.begin(), args.begin() + 2);
    command.insert(command.end(), {"--device", phone.udid});
    command.insert(command.end(), args.begin() + 2, args.end());
    return run_tool(command, timeout);
  }

  std::vector<std::string> container() const {
    return {"--domain-type", "appDataContainer", "--domain-identifier", phone.bundle_id};
  }

  // Copies one file into the app container (remote is relative to the container, e.g. Documents/job/job.json).
  void push(const fs::path& local, const std::string& remote) const {
    ToolResult result;
    if (tools.devicectl) {
      auto args = std::vector<std::string>{"copy", "to"};
      const auto where = container();
      args.insert(args.end(), where.begin(), where.end());
      args.insert(args.end(), {"--source", path_text(local), "--destination", remote});
      result = devicectl(args, 4h);
    } else {
      std::string parent;
      for (std::size_t at = remote.find('/'); at != std::string::npos; at = remote.find('/', at + 1)) {
        parent = remote.substr(0, at);
        go_ios({"fsync", "--app=" + phone.bundle_id, "mkdir", "--path=" + parent}, 60s);
      }
      result = go_ios({"fsync", "--app=" + phone.bundle_id, "push", "--srcPath=" + path_text(local), "--dstPath=" + remote}, 4h);
    }
    if (result.code != 0) {
      throw RunnerError("could not copy " + path_text(local.filename()) + " to the iPhone: " + last_lines(result.output),
                        {}, "keep the iPhone unlocked and connected, and check its free storage");
    }
  }

  // Copies one file from the app container; false when it does not exist.
  bool pull(const std::string& remote, const fs::path& local) const {
    std::error_code ignored;
    fs::remove(local, ignored);
    if (tools.devicectl) {
      auto args = std::vector<std::string>{"copy", "from"};
      const auto where = container();
      args.insert(args.end(), where.begin(), where.end());
      args.insert(args.end(), {"--source", remote, "--destination", path_text(local)});
      return devicectl(args, 300s).code == 0 && fs::is_regular_file(local);
    }
    const auto staging = local.parent_path() / (local.filename().string() + ".pull");
    fs::remove_all(staging, ignored);
    fs::create_directories(staging);
    const auto result = go_ios({"fsync", "--app=" + phone.bundle_id, "pull", "--srcPath=" + remote,
                                "--dstPath=" + path_text(staging)}, 300s);
    const auto pulled = staging / text_path(remote).filename();
    const bool ok = result.code == 0 && fs::is_regular_file(pulled);
    if (ok) fs::rename(pulled, local, ignored);
    fs::remove_all(staging, ignored);
    return ok && fs::is_regular_file(local);
  }

  void remove(const std::string& remote) const {
    if (tools.devicectl) {
      // devicectl has no delete; the app removes files listed in Documents/job/remove.json at its next start.
      return;
    }
    go_ios({"fsync", "--app=" + phone.bundle_id, "rm", "--path=" + remote}, 120s);
  }
};

std::string state_dir_name(const std::string& udid) {
  std::string name;
  for (char c : udid) name += std::isalnum(static_cast<unsigned char>(c)) || c == '-' ? c : '_';
  return name;
}

json read_json(const fs::path& path) {
  std::ifstream file(path);
  if (!file) return json::object();
  try {
    return json::parse(file);
  } catch (...) {
    return json::object();
  }
}

void write_json(const fs::path& path, const json& value) {
  fs::create_directories(path.parent_path());
  std::ofstream file(path);
  file << value.dump(1) << '\n';
}

Phone find_phone(const std::string& device, const Tools& tools) {
  const auto colon = device.find(':');
  const std::string wanted = colon == std::string::npos ? "" : device.substr(colon + 1);
  auto devices = usbmuxd_devices();
  // A phone paired over Wi-Fi is listed twice when it is also on the cable; keep the cable entry.
  std::stable_sort(devices.begin(), devices.end(),
                   [](const MuxDevice& a, const MuxDevice& b) { return (a.connection == "USB") > (b.connection == "USB"); });
  std::vector<MuxDevice> unique;
  for (const auto& d : devices)
    if (std::none_of(unique.begin(), unique.end(), [&](const MuxDevice& u) { return u.udid == d.udid; })) unique.push_back(d);
  devices = std::move(unique);
  if (!wanted.empty()) std::erase_if(devices, [&](const MuxDevice& d) { return d.udid != wanted; });
  if (devices.empty()) {
    throw RunnerError(wanted.empty() ? "no iPhone is connected" : "iPhone " + wanted + " is not connected", {},
                      usbmuxd_hint());
  }
  if (devices.size() > 1 && wanted.empty()) {
    std::string ids;
    for (const auto& d : devices) ids += (ids.empty() ? "" : ", ") + d.udid;
    throw RunnerError("several iPhones are connected (" + ids + ")", {}, "choose one with --device iphone:UDID");
  }
  Phone phone;
  phone.udid = devices.front().udid;
  phone.mux_id = devices.front().id;
  const auto listed = run_tool({path_text(tools.go_ios), "list", "--details"}, 60s);
  try {
    const auto start = listed.output.find("{\"deviceList\"");
    if (start != std::string::npos) {
      const auto list = json::parse(listed.output.substr(start, listed.output.find('\n', start) - start));
      for (const auto& item : list.value("deviceList", json::array())) {
        if (item.value("Udid", "") != phone.udid) continue;
        phone.name = "the iPhone (" + item.value("ProductType", std::string("unknown")) + ")";
        phone.version = item.value("ProductVersion", "");
        phone.product = item.value("ProductType", "");
      }
    }
  } catch (...) {
  }
  if (phone.version.empty()) {
    throw RunnerError("could not read the iPhone's details: " + last_lines(listed.output), {},
                      "unlock the iPhone, tap Trust when it asks, and try again");
  }
  return phone;
}

// The release carries MultimodalRunner.json. Older releases and local builds may also carry the IPA.
fs::path bundled_app() {
  if (const auto value = env("MULTIMODAL_IPHONE_APP"); !value.empty()) return text_path(value);
  return frontend_prefix() / "share" / "multimodal" / "ios" / "MultimodalRunner.ipa";
}

json bundled_app_info(const fs::path& ipa) {
  auto info = read_json(ipa.parent_path() / (ipa.stem().string() + ".json"));
  if (!info.is_object() || !info.contains("version"))
    throw RunnerError("the iPhone runner app description is missing next to " + path_text(ipa), {},
                      "reinstall the multimodal package");
  return info;
}

fs::path runner_app_for_install(const fs::path& ipa, const json& info, const fs::path& home) {
  if (fs::is_regular_file(ipa)) return ipa;
  if (env("MULTIMODAL_IPHONE_APP").empty() && info.contains("download") && info["download"].is_object()) {
    const auto url = info["download"].value("url", std::string());
    const auto hash = info["download"].value("sha256", std::string());
    if (url.starts_with("https://github.com/KittenML/multimodal.cpp/releases/download/") &&
        hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == std::string::npos) {
      const auto cached = home / "iphone" / "apps" / hash / ipa.filename();
      DownloadOptions options;
      options.progress = true;
      try {
        download_url(url, cached, hash, options);
        return cached;
      } catch (const DownloadError& error) {
        throw RunnerError(error.what(), {}, error.hint);
      }
    }
  }
  throw RunnerError("the iPhone runner app was not found at " + path_text(ipa), {},
                    "reinstall the multimodal package or set MULTIMODAL_IPHONE_APP");
}

void find_installed_app(Session& session) {
  const auto listed = session.go_ios({"apps"}, 60s);
  session.phone.bundle_id.clear();
  for (std::size_t at = listed.output.find('['); at != std::string::npos; at = listed.output.find('[', at + 1)) {
    try {
      const auto end = listed.output.find('\n', at);
      const auto apps = json::parse(listed.output.substr(at, end == std::string::npos ? std::string::npos : end - at));
      if (!apps.is_array()) continue;
      for (const auto& app : apps) {
        const auto id = app.value("CFBundleIdentifier", "");
        if (app.value("CFBundleExecutable", "") == app_executable && id.starts_with(app_bundle_prefix)) {
          session.phone.bundle_id = id;
          session.phone.app_version = app.value("CFBundleVersion", "");
        }
      }
      return;
    } catch (...) {
    }
  }
}

std::string read_secret(const std::string& prompt) {
  std::cerr << prompt << std::flush;
  std::string value;
#if defined(_WIN32)
  for (int c = _getch(); c != '\r' && c != '\n' && c != EOF; c = _getch()) {
    if (c == '\b') {
      if (!value.empty()) value.pop_back();
    } else {
      value += static_cast<char>(c);
    }
  }
#else
  termios saved{};
  const bool tty = tcgetattr(STDIN_FILENO, &saved) == 0;
  if (tty) {
    termios quiet = saved;
    quiet.c_lflag &= ~static_cast<tcflag_t>(ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &quiet);
  }
  std::getline(std::cin, value);
  if (tty) tcsetattr(STDIN_FILENO, TCSANOW, &saved);
#endif
  std::cerr << '\n';
  return value;
}

fs::path plumesign_accounts() {
#if defined(_WIN32)
  return text_path(env("APPDATA")) / "PlumeImpactor" / "accounts.json";
#else
  if (const auto xdg = env("XDG_CONFIG_HOME"); !xdg.empty()) return text_path(xdg) / "PlumeImpactor" / "accounts.json";
  return text_path(env("HOME")) / ".config" / "PlumeImpactor" / "accounts.json";
#endif
}

void sign_in(const Session& session) {
  const auto accounts = read_json(plumesign_accounts());
  if (accounts.is_object() && !accounts.empty()) return;
  if (env("MULTIMODAL_IPHONE_SIGN") == "never") {
    throw RunnerError("the runner app needs signing and MULTIMODAL_IPHONE_SIGN=never is set");
  }
  std::cerr << "To install the runner app, sign in with your Apple ID once. A free Apple ID works; its apps run for 7 days\n"
               "and multimodal signs the app again when that ends. Your password goes to Apple only.\n";
  std::string email = env("MULTIMODAL_APPLE_ID");
  if (email.empty()) {
    std::cerr << "Apple ID (email): " << std::flush;
    std::getline(std::cin, email);
    email = trim(email);
  }
  if (email.empty() || email.find_first_of(" \t\"'") != std::string::npos) throw RunnerError("no Apple ID was given");
  const auto password = read_secret("Password: ");
  std::cerr << "Enter the 6-digit code from your Apple device when asked.\n";
  const int code = run_tool_interactive({path_text(session.tools.plumesign), "account", "login", "-u", email},
                                        password + "\n", {{"RUST_LOG", "info"}});
  if (code != 0 || read_json(plumesign_accounts()).empty()) {
    throw RunnerError("Apple ID sign-in failed", {}, "check the Apple ID, password and code, then run the command again");
  }
}

void install_app(Session& session, const fs::path& ipa, const json& info) {
  if (env("MULTIMODAL_IPHONE_SIGN") == "never") {
    throw RunnerError("the runner app " + info.value("version", std::string()) + " is not installed on the iPhone and "
                      "MULTIMODAL_IPHONE_SIGN=never is set");
  }
  const auto app = runner_app_for_install(ipa, info, session.home);
  session.tools.plumesign = ensure_plumesign(session.tools.plumesign, session.home);
  sign_in(session);
  say("signing and installing the runner app on " + session.phone.name + " (once every 7 days)");
  const auto started = Clock::now();
  // --udid takes usbmuxd's device number, not the UDID.
  const int code = run_tool_interactive({path_text(session.tools.plumesign), "sign", "-p", path_text(app), "--apple-id",
                                         "--register-and-install", "--udid", std::to_string(session.phone.mux_id)},
                                        "", {{"RUST_LOG", "info"}});
  if (code != 0) {
    throw RunnerError("signing or installing the runner app failed (plumesign exit " + std::to_string(code) + ")", {},
                      "keep the iPhone unlocked; a free Apple ID allows 3 sideloaded apps per phone and 10 app IDs "
                      "per week; see the iPhone setup in the docs");
  }
  find_installed_app(session);
  if (session.phone.bundle_id.empty()) throw RunnerError("the runner app was not found on the iPhone after installation");
  write_json(session.phone.state_path, {{"bundle_id", session.phone.bundle_id},
                                        {"version", info.value("version", std::string())},
                                        {"signed_at", std::chrono::duration<double>(
                                            std::chrono::system_clock::now().time_since_epoch()).count()}});
  say("installed in " + std::to_string(static_cast<int>(std::chrono::duration<double>(Clock::now() - started).count())) +
      " s. On the iPhone open Settings > General > VPN & Device Management, tap your Apple ID and tap Trust.");
}

Session open_session(const std::string& device, const fs::path& home, bool ensure_app) {
  Session session{tools(), {}, home};
  session.phone = find_phone(device, session.tools);
  session.phone.state_path = home / "iphone" / (state_dir_name(session.phone.udid) + ".json");
  if (ios_major(session.phone.version) < 17) {
    throw RunnerError("iOS " + session.phone.version + " is too old for the runner app", {}, "update the iPhone to iOS 17 or later");
  }
  find_installed_app(session);
  if (!ensure_app) {
    if (session.phone.bundle_id.empty()) throw RunnerError("the runner app is not installed on the iPhone", {},
                                                           "run a model on the iPhone once to install it");
    return session;
  }
  const auto ipa = bundled_app();
  const auto info = bundled_app_info(ipa);
  const auto state = read_json(session.phone.state_path);
  const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  const double signed_at = state.value("signed_at", 0.0);
  // Free Apple ID profiles last 7 days; sign again after 6 so a run never starts on an expiring app. An app signed
  // elsewhere (another computer, a paid profile) is kept while its version matches.
  const bool expired = signed_at > 0 && now - signed_at > 6 * 86400 && env("MULTIMODAL_IPHONE_SIGN") != "never";
  if (session.phone.bundle_id.empty() || session.phone.app_version != info.value("version", std::string()) || expired) {
    install_app(session, ipa, info);
  }
  return session;
}

// Returns the mount error, if any. It is reported only when the launch then fails: an image that Xcode or an
// earlier run already mounted is enough, and go-ios's image catalogue can lag behind the newest iPhones.
std::string prepare_developer_services(const Session& session) {
  if (session.tools.devicectl) return {};  // Xcode prepares the phone itself
  const auto mode = session.go_ios({"devmode", "get"}, 60s);
  if (mode.output.find("\"DeveloperModeEnabled\":false") != std::string::npos) {
    session.go_ios({"devmode", "enable"}, 90s);
    throw RunnerError("Developer Mode is off on the iPhone", {},
                      "the iPhone restarts; after it starts, tap Turn On and enter the passcode, then run the command again");
  }
  const auto images = session.home / "iphone" / "devimages";
  fs::create_directories(images);
  const auto mounted = session.go_ios({"image", "auto", "--basedir=" + path_text(images)}, 300s);
  return mounted.code == 0 ? std::string() : last_lines(mounted.output);
}

std::string launch_hint(const std::string& output) {
  if (output.find("trust") != std::string::npos || output.find("Trust") != std::string::npos ||
      output.find("profile") != std::string::npos) {
    return "on the iPhone open Settings > General > VPN & Device Management, tap your Apple ID, tap Trust, then try again";
  }
  if (output.find("17.4") != std::string::npos)
    return "update the iPhone to iOS 17.4 or later (older iOS 17 releases need an administrator tunnel)";
  return "unlock the iPhone and keep the runner app on screen";
}

// Phone-side copy of the weights: Documents/models plus a manifest of what was copied (name -> size and source time).
constexpr std::string_view manifest_remote = "Documents/models/manifest.json";

json phone_manifest(const Session& session, const fs::path& scratch) {
  const auto local = scratch / "phone-manifest.json";
  if (!session.pull(std::string(manifest_remote), local)) return json::object();
  auto manifest = read_json(local);
  return manifest.is_object() ? manifest : json::object();
}

std::uintmax_t sync_files(const Session& session, const fs::path& files_dir, const std::vector<std::string>& files,
                          const fs::path& scratch) {
  auto manifest = phone_manifest(session, scratch);
  struct Pending {
    std::string name;
    fs::path local;
    std::uintmax_t size;
    long long stamp;
  };
  std::vector<Pending> pending;
  std::uintmax_t total = 0;
  for (const auto& name : files) {
    const auto local = files_dir / text_path(name);
    std::error_code error;
    const auto size = fs::file_size(local, error);
    if (error) throw RunnerError(name + " is not in the local cache", {}, "run multimodal pull first");
    const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
                           fs::last_write_time(local, error).time_since_epoch()).count();
    const auto entry = manifest.value(name, json::object());
    if (entry.value("size", std::uintmax_t{0}) == size && entry.value("mtime", 0LL) == stamp) continue;
    pending.push_back({name, local, size, stamp});
    total += size;
  }
  if (session.tools.devicectl) {
    // devicectl cannot delete, so `rm` queued these names for the app to delete at its next start; a file copied again
    // now must leave that list, or the app would delete the fresh copy before loading it.
    const auto queued_path = scratch / "remove.json";
    auto queued = fs::exists(queued_path) ? read_json(queued_path) : json::array();
    if (queued.is_array() && !queued.empty()) {
      json kept = json::array();
      for (const auto& name : queued)
        if (std::find(files.begin(), files.end(), name.get<std::string>()) == files.end()) kept.push_back(name);
      if (kept.size() != queued.size()) {
        write_json(queued_path, kept);
        session.push(queued_path, "Documents/job/remove.json");
      }
    }
  }
  if (pending.empty()) return 0;
  std::ostringstream line;
  line << "copying " << pending.size() << (pending.size() == 1 ? " file" : " files") << " (" << std::fixed
       << std::setprecision(1) << total / 1e6 << " MB) to " << session.phone.name << "; later runs reuse them";
  say(line.str());
  const auto save = [&] {
    write_json(scratch / "manifest.json", manifest);
    session.push(scratch / "manifest.json", std::string(manifest_remote));
  };
  const auto started = Clock::now();
  std::uintmax_t copied = 0;
  try {
    for (const auto& file : pending) {
      session.push(file.local, "Documents/models/" + file.name);
      copied += file.size;
      manifest[file.name] = {{"size", file.size}, {"mtime", file.stamp}};
      if (file.size >= (256u << 20)) save();  // a large file survives an interrupted copy
    }
  } catch (...) {
    try {
      save();
    } catch (...) {
    }
    throw;
  }
  save();
  const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
  std::ostringstream done;
  done << "copied in " << std::fixed << std::setprecision(1) << seconds << " s (" << std::setprecision(0)
       << copied / 1e6 / std::max(seconds, 1e-3) << " MB/s)";
  say(done.str());
  return copied;
}

// Rewrites a desktop runner config for the phone: weight paths under files_dir become @MM_DOCS@/models/... .
void rewrite_paths(json& value, const std::string& root_native, const std::string& root_generic) {
  if (value.is_object() || value.is_array()) {
    for (auto& item : value) rewrite_paths(item, root_native, root_generic);
    return;
  }
  if (!value.is_string()) return;
  auto text = value.get<std::string>();
  // iOS loads code only from the signed app: the app carries its own eSpeak NG library for runners that load it.
  for (const auto* library : {"libespeak-ng.so", "libespeak-ng.dylib", "libespeak-ng.dll", "espeak-ng.dll"}) {
    if (text.ends_with(library)) {
      value = "@MM_APP@/Frameworks/libespeak-ng.dylib";
      return;
    }
  }
  for (const auto& root : {root_native, root_generic}) {
    if (root.empty() || !text.starts_with(root)) continue;
    auto rest = text.substr(root.size());
    std::replace(rest.begin(), rest.end(), '\\', '/');
    while (rest.starts_with('/')) rest.erase(0, 1);
    value = std::string(docs_token) + "/models/" + rest;
    return;
  }
}

class PhoneRunner final : public RemoteRunner {
 public:
  PhoneRunner(Session session, fs::path scratch, int port)
      : session_(std::move(session)), scratch_(std::move(scratch)),
        forward_(std::make_unique<Forwarder>(session_.phone.mux_id, port)) {}

  int local_port() const { return forward_->port(); }

  // The app is gone without a final status: iOS stopped it (at its memory limit, or after a crash).
  void mark_stopped_silently() { stopped_silently_ = true; }

  json status() {
    const auto local = scratch_ / "status.json";
    return session_.pull("Documents/logs/status.json", local) ? read_json(local) : json::object();
  }

  bool alive() override {
    if (stopped_) return false;
    httplib::Client client("127.0.0.1", forward_->port());
    client.set_connection_timeout(2s);
    client.set_read_timeout(5s);
    const auto result = client.Get("/health");
    return result && result->status == 200;
  }

  std::string collect_log(const fs::path& log) noexcept override {
    try {
      const auto copy = scratch_ / "runner.log";
      if (session_.pull("Documents/logs/runner.log", copy)) {
        std::ifstream source(copy, std::ios::binary);
        std::ofstream target(log, std::ios::binary | std::ios::trunc);
        target << source.rdbuf();
      }
      const auto state = status();
      std::string detail;
      if (state.contains("exit_code")) detail = " (exit " + std::to_string(state.value("exit_code", 0)) + ")";
      if (state.value("state", "") == "failed" && state.contains("error")) {
        std::ofstream target(log, std::ios::app);
        target << "{\"level\":\"error\",\"error\":" << json(state["error"]).dump() << "}\n";
      }
      if (const double peak = state.value("footprint_peak_mib", 0.0); peak > 0) {
        std::ofstream target(log, std::ios::app);
        // iOS stops an app at its memory limit without a message: a failure with the peak at the limit is that.
        if (const double limit = state.value("memory_limit_mib", 0.0); limit > 0 && peak >= 0.95 * limit)
          target << "{\"level\":\"error\",\"error\":\"iOS stopped the runner app at its memory limit (out of memory)\"}\n";
        // The status is written once a second, so it can miss the allocation that crossed the limit.
        else if (stopped_silently_)
          target << "{\"level\":\"error\",\"error\":\"iOS stopped the runner app while it was loading "
                    "(out of memory or a crash)\"}\n";
        target << "{\"event\":\"iphone_memory\",\"footprint_peak_mib\":" << peak;
        if (const double limit = state.value("memory_limit_mib", 0.0); limit > 0) target << ",\"memory_limit_mib\":" << limit;
        target << "}\n";
      }
      return detail;
    } catch (...) {
      return {};
    }
  }

  void stop() noexcept override {
    if (stopped_) return;
    stopped_ = true;
    try {
      forward_.reset();
      if (session_.tools.devicectl) {
        const auto state = status();
        if (const int pid = state.value("pid", 0); pid > 0)
          session_.devicectl({"process", "terminate", "--pid", std::to_string(pid)}, 60s);
      } else {
        session_.go_ios({"kill", session_.phone.bundle_id}, 60s);
      }
    } catch (...) {
    }
  }

  ~PhoneRunner() override { stop(); }

 private:
  Session session_;
  fs::path scratch_;
  std::unique_ptr<Forwarder> forward_;
  bool stopped_ = false;
  bool stopped_silently_ = false;
};

std::mutex active_mutex;

}  // namespace

bool requested(std::string_view device) { return device == "iphone" || device.starts_with("iphone:"); }

RunnerHandle start_runner(const std::string& runner, const fs::path& config, const RunOptions& options) {
  // One runner app per phone: a second model replaces the first (serve unloads it and starts the next).
  const std::lock_guard lock(active_mutex);
  const auto cancelled = [&] { return options.cancelled && options.cancelled(); };
  const auto home = options.home.empty() ? multimodal_home() : options.home;
  auto session = open_session(options.phone, home, true);
  const auto info = bundled_app_info(bundled_app());
  const auto runners = info.value("runners", json::array());
  if (std::find(runners.begin(), runners.end(), runner) == runners.end()) {
    throw RunnerError(options.model + " does not run on iPhone yet (no " + runner + " runner in the app)", {},
                      "run it on this computer, without --device iphone");
  }
  const auto scratch = home / "iphone" / state_dir_name(session.phone.udid);
  fs::create_directories(scratch);
  if (cancelled()) throw RunnerError("interrupted");
  sync_files(session, options.files_dir, options.files, scratch);
  if (cancelled()) throw RunnerError("interrupted");

  auto runner_config = read_json(config);
  const auto root = fs::absolute(options.files_dir).lexically_normal();
  rewrite_paths(runner_config, path_text(root), root.generic_string());
  write_json(scratch / "config.json", runner_config);
  json env = json::object();
  for (const auto& [key, value] : options.environment) {
    json item = value;
    rewrite_paths(item, path_text(root), root.generic_string());
    env[key] = item;
  }
  const int device_port = next_device_port();
  const std::string job_id = runner + "-" + std::to_string(Clock::now().time_since_epoch().count());
  std::vector<std::string> args{"--config", std::string(docs_token) + "/job/config.json", "--host", "127.0.0.1",
                                "--port", std::to_string(device_port), "--allow-no-auth", "--lanes-json",
                                "@MM_APP@/lanes.json", "--drain-timeout-s", "2", "--request-timeout-s",
                                std::to_string(request_timeout().count()), "--max-speech-body-mb", "9", "--max-body-mb",
                                std::to_string(max_body_mb)};
  if (options.threads > 0) args.insert(args.end(), {"--threads", std::to_string(options.threads)});
  write_json(scratch / "job.json", {{"job_id", job_id}, {"runners", json::array({{{"runner", runner}, {"args", args},
                                                                                     {"env", env}}})}});
  session.push(scratch / "config.json", "Documents/job/config.json");
  session.push(scratch / "job.json", "Documents/job/job.json");
  const auto mount_error = prepare_developer_services(session);

  const auto log_dir = home / "logs";
  fs::create_directories(log_dir);
  const auto log = log_dir / ("iphone-" + runner + "-" + std::to_string(Clock::now().time_since_epoch().count()) + ".log");
  ToolResult launched;
  if (session.tools.devicectl) {
    launched = session.devicectl({"process", "launch", "--terminate-existing", session.phone.bundle_id}, 120s);
  } else {
    launched = session.go_ios({"launch", session.phone.bundle_id, "--kill-existing"}, 120s);
  }
  if (launched.code != 0 && !mount_error.empty()) {
    throw RunnerError("could not mount the developer disk image: " + mount_error, {},
                      mount_error.find("findIdentity") != std::string::npos
                          ? "go-ios has no developer disk image for this iPhone model yet; on a Mac with Xcode the "
                            "CLI uses devicectl instead"
                          : "check the internet connection and keep the iPhone unlocked");
  }
  if (launched.code != 0) {
    throw RunnerError("could not start the runner app on the iPhone: " + last_lines(launched.output), {},
                      launch_hint(launched.output));
  }
  if (session.tools.devicectl) {
    std::error_code ignored;  // the app consumed the queued deletions when it started
    fs::remove(scratch / "remove.json", ignored);
  }
  auto remote = std::make_unique<PhoneRunner>(std::move(session), scratch, device_port);
  const int port = remote->local_port();
  if (options.verbose) say("runner app started; forwarding 127.0.0.1:" + std::to_string(port) + " to the iPhone");
  const auto deadline = Clock::now() + options.load_timeout;
  auto next_status = Clock::now() + 3s;
  // The app rewrites its status every second with a new "beat". A beat that stops changing, or a new process for the
  // same job, means iOS stopped the app without a message; apps without a beat are waited for until the timeout.
  std::string beat;
  auto beat_changed = Clock::now();
  int app_pid = 0;
  httplib::Client health("127.0.0.1", port);
  health.set_connection_timeout(1s);
  health.set_read_timeout(2s);
  while (Clock::now() < deadline) {
    if (cancelled()) {
      remote->stop();
      throw RunnerError("interrupted");
    }
    if (const auto result = health.Get("/health"); result && result->status == 200) {
      return remote_runner(port, log, std::move(remote));
    }
    if (Clock::now() >= next_status) {
      next_status = Clock::now() + 3s;
      const auto state = remote->status();
      if (state.value("job_id", "") == job_id && (state.value("state", "") == "failed" || state.value("state", "") == "exited")) {
        const auto detail = remote->collect_log(log);
        remote->stop();
        throw runner_failure(log, options.model.empty() ? runner : options.model, true, detail);
      }
      if (state.value("job_id", "") == job_id && state.contains("beat")) {
        const int pid = state.value("pid", 0);
        if (state["beat"].dump() != beat || state.value("background", false)) {
          beat = state["beat"].dump();
          beat_changed = Clock::now();
        }
        if ((app_pid != 0 && pid != app_pid) || Clock::now() - beat_changed > 15s) {
          remote->mark_stopped_silently();
          const auto detail = remote->collect_log(log);
          remote->stop();
          throw runner_failure(log, options.model.empty() ? runner : options.model, true, detail);
        }
        if (app_pid == 0) app_pid = pid;
      }
    }
    std::this_thread::sleep_for(200ms);
  }
  const auto detail = remote->collect_log(log);
  remote->stop();
  auto error = runner_failure(log, options.model.empty() ? runner : options.model, true, detail);
  if (std::string_view(error.what()).empty())
    throw RunnerError("the iPhone runner did not become healthy within " + std::to_string(options.load_timeout.count()) +
                      " s", log, "keep the runner app open on the iPhone");
  throw error;
}

std::vector<std::string> phone_files(const std::string& device, const fs::path& home) {
  auto session = open_session(device, home, false);
  const auto scratch = home / "iphone" / state_dir_name(session.phone.udid);
  fs::create_directories(scratch);
  std::vector<std::string> names;
  const auto manifest = phone_manifest(session, scratch);
  for (const auto& [name, entry] : manifest.items()) names.push_back(name);
  return names;
}

std::uintmax_t push_files(const std::string& device, const fs::path& home, const fs::path& files_dir,
                          const std::vector<std::string>& files) {
  auto session = open_session(device, home, true);
  const auto scratch = home / "iphone" / state_dir_name(session.phone.udid);
  fs::create_directories(scratch);
  return sync_files(session, files_dir, files, scratch);
}

std::size_t remove_files(const std::string& device, const fs::path& home, const std::vector<std::string>& files) {
  auto session = open_session(device, home, false);
  const auto scratch = home / "iphone" / state_dir_name(session.phone.udid);
  fs::create_directories(scratch);
  auto manifest = phone_manifest(session, scratch);
  std::size_t removed = 0;
  json pending = json::array();
  for (const auto& name : files) {
    if (!manifest.contains(name)) continue;
    session.remove("Documents/models/" + name);
    pending.push_back(name);
    manifest.erase(name);
    ++removed;
  }
  if (removed == 0) return 0;
  if (session.tools.devicectl) {
    // devicectl cannot delete: the runner app deletes these at its next start (added to any list still queued).
    const auto queued_path = scratch / "remove.json";
    auto queued = fs::exists(queued_path) ? read_json(queued_path) : json::array();
    if (!queued.is_array()) queued = json::array();
    for (const auto& name : pending)
      if (std::find(queued.begin(), queued.end(), name) == queued.end()) queued.push_back(name);
    write_json(queued_path, queued);
    session.push(queued_path, "Documents/job/remove.json");
  }
  write_json(scratch / "manifest.json", manifest);
  session.push(scratch / "manifest.json", std::string(manifest_remote));
  return removed;
}

}  // namespace mm::iphone
