#include "../models/kitten_tts/legacy_espeak_helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace std::chrono_literals;
using mm_kitten::LegacyEspeakHelper;

void expect(bool condition, const char* message) {
  if (!condition) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

bool read_frame(std::string* value) {
  unsigned char header[4];
  if (std::fread(header, 1, 4, stdin) != 4) return false;
  const uint32_t size = uint32_t(header[0]) | uint32_t(header[1]) << 8 | uint32_t(header[2]) << 16 | uint32_t(header[3]) << 24;
  value->assign(size, '\0');
  return std::fread(value->data(), 1, size, stdin) == size;
}
void write_frame(const std::string& value) {
  uint32_t size = static_cast<uint32_t>(value.size());
  unsigned char header[4] = {static_cast<unsigned char>(size), static_cast<unsigned char>(size >> 8),
      static_cast<unsigned char>(size >> 16), static_cast<unsigned char>(size >> 24)};
  std::fwrite(header, 1, 4, stdout);
  std::fwrite(value.data(), 1, value.size(), stdout);
  std::fflush(stdout);
}

int child(const std::string& behavior) {
#if defined(_WIN32)
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  if (behavior == "no-ready") { std::this_thread::sleep_for(4s); return 0; }
  const std::string version = behavior == "bad-version" ? "0.0" : "1.52.0";
  write_frame("{\"ready\":true,\"mode\":\"legacy-kitten-tts08\",\"version\":" + vc::json::quote(version) + "}");
  if (behavior == "exit") return 0;
  if (behavior == "block-write") { std::this_thread::sleep_for(4s); return 0; }
  std::string frame;
  while (read_frame(&frame)) {
    vc::json::Value request;
    std::string error;
    expect(vc::json::parse(frame, &request, &error), "test helper malformed input");
    const auto text = request.string_or("text", "");
    const auto id = static_cast<uint32_t>(request.number_or("id", 0));
    if (text == "slow") std::this_thread::sleep_for(4s);
    if (text == "eof") return 0;
    if (text == "oversize") {
      const unsigned char oversize[4] = {255, 255, 255, 255};
      std::fwrite(oversize, 1, 4, stdout); std::fflush(stdout);
      continue;
    }
    if (text == "invalid") { write_frame("{" ); continue; }
    const auto reply_id = text == "bad-id" ? id+1 : id;
    write_frame("{\"id\":" + std::to_string(reply_id) + ",\"lines\":[" + vc::json::quote(text) + "],\"error\":null}");
  }
  return 0;
}

template <class Operation>
void throws(Operation operation, const char* message) {
  bool failed = false;
  try { operation(); } catch (const std::exception&) { failed = true; }
  expect(failed, message);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--data") return child(argv[2]);
#if defined(__ANDROID__) && __ANDROID_API__ < 28
  return 0;  // optional helper is unsupported on this existing platform
#else
  const auto program = std::filesystem::absolute(argv[0]).string();
  const auto never = [] { return false; };
  const auto always = [] { return true; };
  LegacyEspeakHelper helper(program, "normal");
  expect(helper.phonemize("héllo, cat!", never) == "héllo, cat!", "UTF-8 response lost");
  expect(helper.phonemize("again", never) == "again", "persistent helper failed");
  expect(!helper.phonemize("unstarted", always), "pre-call cancel ignored");
  expect(helper.phonemize("still ready", never) == "still ready", "pre-call cancel lost helper");
  auto begin = std::chrono::steady_clock::now();
  expect(!helper.phonemize("slow", [&] { return std::chrono::steady_clock::now()-begin > 30ms; }), "response cancel ignored");
  expect(std::chrono::steady_clock::now()-begin < 1s, "response cancel too slow");
  expect(helper.phonemize("new process", never) == "new process", "cancelled frame leaked into next request");
  for (const char* text : {"bad-id", "oversize", "invalid", "eof", "slow"}) {
    throws([&] { helper.phonemize(text, never); }, "broken/timeout response accepted");
    expect(helper.phonemize("recovered", never) == "recovered", "broken frame leaked into next request");
  }
  throws([&] { LegacyEspeakHelper wrong(program, "bad-version"); }, "startup version mismatch accepted");
  throws([&] { LegacyEspeakHelper stuck(program, "no-ready"); }, "startup timeout accepted");
  LegacyEspeakHelper exited(program, "exit");
  throws([&] { exited.phonemize("closed child", never); }, "closed child accepted");
  LegacyEspeakHelper blocked(program, "block-write");
  begin = std::chrono::steady_clock::now();
  expect(!blocked.phonemize(std::string(1024*1024, 'x'), [&] { return std::chrono::steady_clock::now()-begin > 30ms; }), "blocked write cancel ignored");
  expect(std::chrono::steady_clock::now()-begin < 1s, "blocked write cancel too slow");
  return 0;
#endif
}
